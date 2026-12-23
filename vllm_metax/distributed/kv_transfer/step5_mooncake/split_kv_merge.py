# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restore token-major split-KV pages after reading multiple producer heads."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


# A CTA must retain the complete page before writing any part of it back.
# Bound the register footprint instead of silently spilling arbitrarily large
# pages. This covers a 128-token, two-head, D=192 BF16 K or V page (96 KiB).
MAX_MERGE_PAGE_BYTES = 128 * 1024


@triton.jit
def _merge_split_kv_pages_kernel(
    cache_words,
    block_ids,
    NUM_PAGES: tl.constexpr,
    TOKENS: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    REMOTE_HEADS: tl.constexpr,
    HEAD_WORDS: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
    PAGE_STRIDE_WORDS: tl.constexpr,
):
    page = tl.load(block_ids + tl.program_id(0)).to(tl.int64)
    page_valid = (page > 0) & (page < NUM_PAGES)
    offset = tl.arange(0, BLOCK_WORDS)
    page_words: tl.constexpr = TOKENS * LOCAL_HEADS * HEAD_WORDS

    # The wire image consists of consecutive complete producer pages:
    # [piece, token, remote_head, word]. Attention consumes
    # [token, local_head, word], where local_head = piece * RH + remote_head.
    word = offset % HEAD_WORDS
    head = (offset // HEAD_WORDS) % LOCAL_HEADS
    token = offset // (HEAD_WORDS * LOCAL_HEADS)
    piece = head // REMOTE_HEADS
    source_offset = (
        piece * (TOKENS * REMOTE_HEADS * HEAD_WORDS)
        + token * (REMOTE_HEADS * HEAD_WORDS)
        + (head % REMOTE_HEADS) * HEAD_WORDS
        + word
    )
    valid = page_valid & (offset < page_words)
    base = cache_words + page * PAGE_STRIDE_WORDS
    values = tl.load(base + source_offset, mask=valid, other=0, volatile=True)

    # A single CTA owns the entire page. Other warps must finish their loads
    # before any warp overwrites bytes that they still need to read.
    tl.debug_barrier()
    tl.store(base + offset, values, mask=valid)


def merge_split_kv_pages(
    cache: torch.Tensor,
    block_ids: torch.Tensor,
    pieces: int,
) -> None:
    """Convert received K or V pages in place, without allocating KV staging.

    ``cache`` is a contiguous ``[blocks, tokens, local_heads, dim]`` view.
    Each selected page initially contains ``pieces`` consecutive producer
    pages, each with ``local_heads // pieces`` token-major heads. Integer
    reinterpretation preserves every bit of FP8, BF16 and FP16 payloads.

    The caller must supply unique, nonzero, in-range physical ``block_ids``
    and finish *all* producer READs before calling this function. The launch
    uses the current compute stream; the caller owns stream ordering and
    must not expose the pages to attention before the conversion completes.
    No device-to-host reads or stream synchronization are performed here.
    """
    if not isinstance(pieces, int) or isinstance(pieces, bool) or pieces <= 0:
        raise ValueError("Split-KV merge pieces must be a positive integer")
    if (
        cache.ndim != 4
        or cache.device.type != "cuda"
        or any(size <= 0 for size in cache.shape)
    ):
        raise ValueError(
            "Split-KV merge requires contiguous GPU [blocks, tokens, heads, dim]"
        )
    if (
        block_ids.ndim != 1
        or block_ids.dtype != torch.int64
        or not block_ids.is_contiguous()
        or block_ids.device != cache.device
    ):
        raise ValueError(
            "Split-KV merge requires contiguous int64 block IDs on the GPU"
        )

    num_pages, tokens, local_heads, head_dim = cache.shape
    if (
        not cache[0].is_contiguous()
        or cache.stride(0) < tokens * local_heads * head_dim
    ):
        raise ValueError("Split-KV merge requires a dense payload within each page")
    if local_heads % pieces:
        raise ValueError("Split-KV merge pieces must divide the local KV head count")
    head_bytes = head_dim * cache.element_size()
    page_stride_bytes = cache.stride(0) * cache.element_size()
    if head_bytes % 4 or cache.data_ptr() % 4 or page_stride_bytes % 4:
        raise ValueError("Split-KV merge requires 4-byte aligned heads and storage")
    if pieces == 1 or block_ids.numel() == 0:
        return

    page_bytes = tokens * local_heads * head_bytes
    head_words = head_bytes // 4
    if page_bytes > MAX_MERGE_PAGE_BYTES:
        # A packed K+V page can exceed the single-CTA register budget.
        # Gather only the requested layer's pages, then scatter their reordered
        # words into the same strided view. Bound both temporary tensors.
        words = cache.view(torch.int32)
        batch_size = max(1, (4 * 1024 * 1024) // page_bytes)
        for batch in block_ids.split(batch_size):
            wire = words.index_select(0, batch)
            ordered = (
                wire.reshape(-1, pieces, tokens, local_heads // pieces, head_words)
                .transpose(1, 2)
                .reshape_as(wire)
            )
            words.index_copy_(0, batch, ordered)
        return
    block_words = triton.next_power_of_2(page_bytes // 4)
    _merge_split_kv_pages_kernel[(block_ids.numel(),)](
        cache.view(torch.int32),
        block_ids,
        NUM_PAGES=num_pages,
        TOKENS=tokens,
        LOCAL_HEADS=local_heads,
        REMOTE_HEADS=local_heads // pieces,
        HEAD_WORDS=head_words,
        BLOCK_WORDS=block_words,
        PAGE_STRIDE_WORDS=page_stride_bytes // 4,
        num_warps=4 if block_words <= 16 * 1024 else 8,
        num_stages=1,
    )
