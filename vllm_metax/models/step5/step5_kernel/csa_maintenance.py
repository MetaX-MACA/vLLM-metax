# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Small CSA maintenance kernels; no changes to cache layout or ownership rules."""

import math

import torch
from vllm.triton_utils import tl, triton


def try_batch_mean_reset(runner, layers, ids: torch.Tensor) -> bool:
    """Reset compatible Step5 mean pages without touching per-page padding."""
    if (
        triton is None
        or len(layers) < 2
        or not ids.is_cuda
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or not ids.numel()
    ):
        return False

    from ..sparse_summary_cache import Step5SparseSummaryCacheLayer

    addresses: list[int] = []
    geometry = None
    for layer in layers:
        # A derived layer may own extra state in its zero hook.
        if type(layer) is not Step5SparseSummaryCacheLayer:
            return False
        cache = layer._budget_only_cache
        if cache is None:
            return False
        mean = cache.mean_cache
        payload = math.prod(mean.shape[1:])
        stride = mean.stride(0)
        if (
            mean.device != ids.device
            or mean.dtype != torch.uint8
            or not mean.shape[0]
            or not payload
            or not mean[0].is_contiguous()
            or mean.shape[-1] % 4
            or stride < payload
            or stride % 4
            or mean.data_ptr() % 4
        ):
            return False
        ratio = max(1, int(cache.blocks_per_scheduler_block))
        layout = (mean.shape[0], ratio, payload // 4, stride // 4)
        if geometry is not None and layout != geometry:
            return False
        geometry = layout
        addresses.append(mean.data_ptr())

    if geometry is None or len(set(addresses)) != len(addresses):
        return False
    # Validate the current bindings on every update. A rebind can replace
    # storage even when the owner object and its shape are unchanged.
    key = (ids.device, tuple(addresses))
    cached = getattr(runner, "_step5_mean_reset_addresses", None)
    if cached is None or cached[0] != key:
        pointers = torch.tensor(addresses, device=ids.device, dtype=torch.uint64)
        runner._step5_mean_reset_addresses = (key, pointers)
    else:
        pointers = cached[1]

    pages, ratio, words, page_words = geometry
    grid = (ids.numel() * ratio, triton.cdiv(words, 128), len(addresses))
    reset_mean_pages_kernel[grid](
        pointers,
        ids,
        pages,
        ratio,
        words,
        128,
        PAGE_WORDS=page_words,
        BATCHED=True,
        num_warps=4,
    )
    return True


if triton is not None:

    @triton.jit
    def reset_mean_pages_kernel(
        mean,
        ids,
        N_PAGES: tl.constexpr,
        RATIO: tl.constexpr,
        WORDS: tl.constexpr,
        B: tl.constexpr,
        PAGE_WORDS: tl.constexpr,
        BATCHED: tl.constexpr = False,
    ):
        # Word stores avoid the uint8/vector configuration that trapped on MACA.
        i = tl.program_id(0)
        block = tl.load(ids + i // RATIO)
        page = block.to(tl.int64) * RATIO + i % RATIO
        if (block >= 0) & (page >= 0) & (page < N_PAGES):
            if BATCHED:
                addr = tl.load(mean + tl.program_id(2))
                page_base = tl.cast(addr, tl.pointer_type(tl.int32))
            else:
                page_base = mean
            col = tl.program_id(1) * B + tl.arange(0, B)
            tl.store(page_base + page * PAGE_WORDS + col, 0, col < WORDS)
