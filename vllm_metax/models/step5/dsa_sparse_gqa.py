# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 DSA sparse-GQA: the decode and prefill paths.

The two ways a Step5 DSA step scores regions and hands them to FlashAttention.
``sparse_attention.py`` owns what vLLM sees -- the attention impl, its backend
and the CSA summary cache lifecycle; this module owns the arithmetic:

* **decode** -- ``build_decode_meta`` turns the indexer's top-k into the FA
  table, cu_seqlens and per-row bounds; the three ``score_decode_*`` helpers run
  the scorer for one token (``q1``), four tokens (``q4``, packed) or grouped
  heads; ``flatten_decode_q_le4_metadata`` and ``arm_flattened_decode_indexer``
  handle the step that flattens every decode token to one row.
* **prefill** -- ``forward_prefill_tiles`` walks the prefill grid one tile at a
  time, ``prefill_tile_multi_group`` scores a single tile, and
  ``prepare_prefill_step_metadata`` / ``prefill_kernel_block_table`` /
  ``prefill_per_request_plan`` build the per-tile metadata and the host plan.

Every function takes a ``buffers`` provider (``at_least(name, shape, device=,
dtype=)``) and otherwise reads only its arguments, so the whole module is
callable without an attention impl.

The seven Triton kernels below are private to these paths.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch
from vllm.triton_utils import tl, triton

import vllm_metax.models.step5.envs as step5_envs
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionMetadata,
)

from .step5_kernel.prepare_fa_meta import (
    NormalizedDecodeFAMeta,
    NormalizedGroupedDecodeFAMeta,
    decode_fa_meta_workspace,
)
from .step5_kernel.decode_sparse_meta import (
    build_decode_paged_summary_block_table_and_valid_step3p5,
)
from .step5_kernel.topk import (
    _cu_seqlens_from_request_indices,
    candidate_capacity as prefill_topk_candidate_capacity,
    decode_sparse_meta,
    region_topk_pack,
)
from .step5_kernel.sparse_attn import prefill_from_history

from .step5_kernel import (
    PAGE_SIZE,
    decode_paged_logits_q1,
    decode_paged_logits_q4,
    prefill_paged_logits_per_request,
    prefill_sparse_meta,
    prefill_sparse_meta_all_regions,
    sparse_attention_prefill,
)
from .sparse_summary_cache import Step5SparseSummaryCache

if TYPE_CHECKING:  # the metadata dataclass lives with the impl; no runtime use
    from .metax.sparse_attention import Step5DSAStepMetadata


# Triton treats runtime-value specialization and pointer-alignment
# specialization independently.  Keep both lists explicit: the scalar list
# prevents shape-dependent variants, while the pointer list is required for
# slices whose base address is not 16-byte aligned.
_EXPAND_BLOCK_TABLE_DYNAMIC_ARGS = (
    "rows",
    "cols",
    "pages_per_block",
    "out_cols",
    "kv_num_pages",
    "block_table_stride_row",
    "block_table_stride_col",
    "out_stride_row",
    "out_stride_col",
)

_EXPAND_BLOCK_TABLE_ALIGNMENT_DYNAMIC_ARGS = (
    "block_table",
    "out",
    "page_counts",
)

SPARSE_GQA_MAX_DECODE_QUERY_LEN = 4

_BATCH_DECODE_Q_HEADS_PER_KV = 4

# Prefill Q scratch is bound to the scheduler step
# (max_num_batched_tokens, 4-aligned). Growing either logits layout
# after CUDA graph capture is forbidden.
_PREFILL_TILE_REQUEST_META_DYNAMIC_ARGS = (
    "num_reqs",
    "request_offset",
    "query_base",
    "tile_start",
    "tile_rows",
    "max_regions",
)

_PREFILL_TILE_REQUEST_META_ALIGNMENT_DYNAMIC_ARGS = (
    "query_start_loc",
    "seq_lens",
    "tile_query_start_loc",
    "tile_seq_lens",
    "row_owners",
    "history_lengths",
    "q_positions",
)

_PREFILL_BATCHED_LOGITS_CU_DYNAMIC_ARGS = (
    "num_reqs",
    "region_block_size",
    "block_q",
    "max_regions",
)

_PREFILL_BATCHED_LOGITS_CU_ALIGNMENT_DYNAMIC_ARGS = (
    "tile_query_start_loc",
    "tile_seq_lens",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "k_lens",
)

_PREFILL_BATCHED_LOGITS_PACK_DYNAMIC_ARGS = (
    "num_reqs",
    "tile_rows",
    "max_regions",
    "row_bound",
    "index_q_s0",
    "index_q_s2",
    "index_q_s3",
    "q_work_s0",
    "q_work_s2",
    "q_work_s3",
    "weights_s0",
    "weights_s2",
    "weights_work_s0",
    "weights_work_s2",
)

_FLATTEN_DECODE_Q_LE4_DYNAMIC_ARGS = (
    "num_pages",
    "block_table_stride0",
    "block_table_stride1",
    "flat_block_table_stride0",
    "flat_block_table_stride1",
)

_FLATTEN_DECODE_Q_LE4_ALIGNMENT_DYNAMIC_ARGS = (
    "query_start_loc",
    "seq_lens",
    "block_table",
    "token_seq_lens",
    "token_request_indices",
    "flat_block_table",
    "token_page_counts",
)

_DECODE_ROW_RANGES_DYNAMIC_ARGS = ("num_reqs", "num_regions")

_DECODE_ROW_RANGES_ALIGNMENT_DYNAMIC_ARGS = (
    "seq_lens",
    "live_token_slots",
    "row_starts",
    "row_ends",
    "sanitized_seq_lens",
)


def _step5_sparse_gqa_region_capacity(
    num_regions: int,
    sparse_topk: int,
) -> int:
    num_regions = int(num_regions)
    if num_regions <= 0:
        return 0
    sparse_topk = int(sparse_topk)
    if sparse_topk <= 0:
        raise ValueError(f"Step5 DSA sparse_topk must be positive, got {sparse_topk}")
    chunk = ((max(4096, sparse_topk * 8) + 255) // 256) * 256
    return ((max(num_regions, chunk) + chunk - 1) // chunk) * chunk


@triton.jit(
    do_not_specialize=_EXPAND_BLOCK_TABLE_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _EXPAND_BLOCK_TABLE_DYNAMIC_ARGS + _EXPAND_BLOCK_TABLE_ALIGNMENT_DYNAMIC_ARGS
    ),
)
def _step5_expand_block_table_kernel(
    block_table,
    out,
    page_counts,
    rows,
    cols,
    pages_per_block,
    out_cols,
    kv_num_pages,
    block_table_stride_row,
    block_table_stride_col,
    out_stride_row,
    out_stride_col,
    VALIDATE_PHYSICAL_PAGE: tl.constexpr,
    HAS_PAGE_COUNTS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < rows * out_cols
    row = offsets // out_cols
    out_col = offsets % out_cols
    source_col = out_col // pages_per_block
    sub_page = out_col - source_col * pages_per_block
    safe_source_col = tl.minimum(source_col, cols - 1)
    source_mask = mask & (source_col < cols)
    if HAS_PAGE_COUNTS:
        source_mask &= source_col < tl.load(page_counts + row, mask=mask, other=0)
    source_page = tl.load(
        block_table
        + row * block_table_stride_row
        + safe_source_col * block_table_stride_col,
        mask=source_mask,
        other=-1,
    )
    expanded_page = source_page * pages_per_block + sub_page
    if VALIDATE_PHYSICAL_PAGE:
        valid = source_mask & (source_page >= 0) & (source_page < kv_num_pages)
        expanded_page = tl.where(valid, expanded_page, -1)
    tl.store(
        out + row * out_stride_row + out_col * out_stride_col,
        expanded_page,
        mask=mask,
    )


@triton.jit(
    do_not_specialize=_PREFILL_TILE_REQUEST_META_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _PREFILL_TILE_REQUEST_META_DYNAMIC_ARGS
        + _PREFILL_TILE_REQUEST_META_ALIGNMENT_DYNAMIC_ARGS
    ),
)
def _step5_prefill_tile_request_meta_kernel(
    query_start_loc,
    seq_lens,
    tile_query_start_loc,
    tile_seq_lens,
    row_owners,
    history_lengths,
    q_positions,
    num_reqs,
    request_offset,
    query_base,
    tile_start,
    tile_rows,
    max_regions,
    REGION_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    request = tl.program_id(0)
    request_mask = request < num_reqs
    source_request = request + request_offset
    source_start = (
        tl.load(
            query_start_loc + source_request,
            mask=request_mask,
            other=query_base,
        )
        - query_base
    )
    source_end = (
        tl.load(
            query_start_loc + source_request + 1,
            mask=request_mask,
            other=query_base,
        )
        - query_base
    )
    tile_end = tile_start + tile_rows
    clipped_start = tl.maximum(tl.minimum(source_start, tile_end), tile_start)
    clipped_end = tl.maximum(tl.minimum(source_end, tile_end), tile_start)
    tile_request_start = clipped_start - tile_start
    tile_request_end = clipped_end - tile_start
    full_query_len = tl.maximum(source_end - source_start, 0)
    request_tile_rows = tl.maximum(tile_request_end - tile_request_start, 0)
    request_tile_offset = tl.maximum(tile_start - source_start, 0)
    seq_len = tl.load(
        seq_lens + source_request,
        mask=request_mask,
        other=0,
    )
    context_len = tl.maximum(seq_len - full_query_len, 0)
    tile_seq_len = context_len + request_tile_offset + request_tile_rows
    tl.store(
        tile_query_start_loc + request,
        tile_request_start,
        mask=request_mask,
    )
    tl.store(tile_seq_lens + request, tile_seq_len, mask=request_mask)
    row_offset = 0
    while row_offset < request_tile_rows:
        local_rows = row_offset + tl.arange(0, BLOCK)
        row_mask = request_mask & (local_rows < request_tile_rows)
        row = tile_request_start + local_rows
        query_position = context_len + request_tile_offset + local_rows
        current_region = query_position // REGION_BLOCK_SIZE
        tl.store(row_owners + row, request, mask=row_mask)
        tl.store(q_positions + row, query_position, mask=row_mask)
        tl.store(
            history_lengths + row,
            tl.minimum(current_region, max_regions),
            mask=row_mask,
        )
        row_offset += BLOCK

    write_end = request == 0
    tl.store(tile_query_start_loc + num_reqs, tile_rows, mask=write_end)


@triton.jit(
    do_not_specialize=_PREFILL_BATCHED_LOGITS_CU_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _PREFILL_BATCHED_LOGITS_CU_DYNAMIC_ARGS
        + _PREFILL_BATCHED_LOGITS_CU_ALIGNMENT_DYNAMIC_ARGS
    ),
)
def _step5_prefill_batched_logits_cu_kernel(
    tile_query_start_loc,
    tile_seq_lens,
    cu_seqlens_q,
    cu_seqlens_k,
    k_lens,
    num_reqs,
    region_block_size,
    block_q,
    max_regions,
) -> None:
    running_q = tl.full((), 0, tl.int32)
    running_k = tl.full((), 0, tl.int32)
    request = 0
    while request < num_reqs:
        q_start = tl.load(tile_query_start_loc + request)
        q_end = tl.load(tile_query_start_loc + request + 1)
        q_len = tl.maximum(q_end - q_start, 0)
        q_padded = ((q_len + block_q - 1) // block_q) * block_q
        seq_len = tl.load(tile_seq_lens + request)
        k_len = (seq_len + region_block_size - 1) // region_block_size
        tl.store(cu_seqlens_q + request, running_q)
        tl.store(cu_seqlens_k + request, running_k)
        # Gather bound consumed by prefill_paged_logits_per_request. Must match
        # that function's host `needs`: max(min(q_len, max_regions),
        # min(k_len, max_regions)). The host still passes the max of `needs`
        # as region_bound, which only shrinks the gather grid.
        tl.store(
            k_lens + request,
            tl.maximum(
                tl.minimum(q_len, max_regions),
                tl.minimum(k_len, max_regions),
            ),
        )
        running_q += q_padded
        running_k += k_len
        request += 1
    tl.store(cu_seqlens_q + num_reqs, running_q)
    tl.store(cu_seqlens_k + num_reqs, running_k)


# One program per (request, head, row) with BLOCK_D lanes used to mean one output
# element per lane, i.e. 1-byte FP8 stores: at the production grid
# [1, 4, 8192] that is 32768 programs of 256 threads on a 28-SM part.  The
# kernel below instead folds the head axis into the inner tile and blocks
# BLOCK_R rows of one request per program, which is what turns the copy into
# 128-bit vector loads/stores.  Alignment specialization is deliberately left
# on: the pointers reach it through a whole head span, so they are 16-byte
# aligned (a misaligned one only costs Triton a second, unaligned variant).
@triton.jit(
    do_not_specialize=_PREFILL_BATCHED_LOGITS_PACK_DYNAMIC_ARGS,
)
def _step5_prefill_batched_logits_pack_kernel(
    index_q,
    weights,
    tile_query_start_loc,
    cu_seqlens_q,
    cu_seqlens_k,
    q_work,
    weights_work,
    ks,
    ke,
    num_reqs,
    tile_rows,
    max_regions,
    row_bound,
    index_q_s0,
    index_q_s2,
    index_q_s3,
    q_work_s0,
    q_work_s2,
    q_work_s3,
    weights_s0,
    weights_s2,
    weights_work_s0,
    weights_work_s2,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HP: tl.constexpr,
    FUSE_HEADS: tl.constexpr,
    D_EXT: tl.constexpr,
    D_MASK: tl.constexpr,
) -> None:
    request = tl.program_id(1)
    if request >= num_reqs:
        return
    row_block = tl.program_id(0)

    q_start = tl.load(tile_query_start_loc + request)
    q_end = tl.load(tile_query_start_loc + request + 1)
    q_dst = tl.load(cu_seqlens_q + request)
    q_dst_end = tl.load(cu_seqlens_q + request + 1)
    q_len = tl.maximum(q_end - q_start, 0)
    q_padded = tl.maximum(q_dst_end - q_dst, 0)

    rows = row_block * BLOCK_R + tl.arange(0, BLOCK_R)
    first_row = row_block * BLOCK_R
    # Past this request's packed rows, or past the row capacity the launcher
    # derived from the old grid axis, nothing may be written.
    if (first_row >= q_padded) | (first_row >= row_bound):
        return
    row_pad = (rows < q_padded) & (rows < row_bound)
    row_valid = row_pad & (rows < q_len) & (q_start + rows < tile_rows)
    src_row = q_start + rows
    dst_row = q_dst + rows

    heads = tl.arange(0, HP)
    head_mask = heads < Q_HEADS
    w_ptr = weights + src_row[:, None] * weights_s0 + heads[None, :] * weights_s2
    ww_ptr = (
        weights_work
        + dst_row[:, None] * weights_work_s0
        + heads[None, :] * weights_work_s2
    )
    w = tl.load(w_ptr, mask=row_valid[:, None] & head_mask[None, :], other=0.0)
    tl.store(ww_ptr, w.to(tl.float32), mask=row_pad[:, None] & head_mask[None, :])

    # The old kernel let every ``head == 0`` program write these, so they are
    # row-level state: writing them once per row block is the same result.
    k_start = tl.load(cu_seqlens_k + request)
    k_end = tl.load(cu_seqlens_k + request + 1)
    row_k = tl.minimum(tl.maximum(k_end - k_start, 0), max_regions)
    window_start = request * max_regions
    tl.store(ks + dst_row, window_start, mask=row_pad)
    tl.store(ke + dst_row, window_start + row_k, mask=row_pad)

    # ``FUSE_HEADS`` heads per inner tile: when the launcher proved the head
    # span is contiguous (head stride == HEAD_DIM, dim stride == 1) one
    # ``arange(0, D_EXT)`` covers whole heads and the row is a single run;
    # otherwise FUSE_HEADS == 1 and the baseline strides apply verbatim.
    d = tl.arange(0, D_EXT)
    for head_base in tl.static_range(0, Q_HEADS, FUSE_HEADS):
        q_ptr = (
            index_q
            + src_row[:, None] * index_q_s0
            + head_base * index_q_s2
            + d[None, :] * index_q_s3
        )
        qw_ptr = (
            q_work
            + dst_row[:, None] * q_work_s0
            + head_base * q_work_s2
            + d[None, :] * q_work_s3
        )
        if D_MASK:
            d_mask = (d % BLOCK_D) < HEAD_DIM
            q = tl.load(
                q_ptr,
                mask=row_valid[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.float8e4nv)
            tl.store(qw_ptr, q, mask=row_pad[:, None] & d_mask[None, :])
        else:
            q = tl.load(q_ptr, mask=row_valid[:, None], other=0).to(tl.float8e4nv)
            tl.store(qw_ptr, q, mask=row_pad[:, None])


# Elements per program the pack kernel aims for: the copy is bandwidth bound,
# so what matters is contiguous bytes per lane (~16 FP8 outputs).
_PREFILL_PACK_ELEMS = 1024
# Widest inner tile (FUSE_HEADS * BLOCK_D) kept in registers.
_PREFILL_PACK_MAX_INNER = 1024


def _prefill_pack_row_block(inner: int) -> int:
    """Rows per program: enough to reach ``_PREFILL_PACK_ELEMS`` per block."""
    return max(1, min(8, _PREFILL_PACK_ELEMS // max(inner, 1)))


def _prefill_pack_inner_tile(
    index_q: torch.Tensor,
    q_work: torch.Tensor,
    *,
    q_heads: int,
    head_dim: int,
    block_d: int,
) -> tuple[int, bool]:
    """Heads fused per inner tile, and whether a ``d % BLOCK_D`` mask is needed.

    Fusing needs a contiguous head span in both the source and the packed
    buffer, which is how ``index_q[:, group:group + 1]`` is laid out at every
    call site; anything else falls back to one head per tile with the baseline
    strides.
    """
    contiguous = (
        int(index_q.stride(3)) == 1
        and int(q_work.stride(3)) == 1
        and int(index_q.stride(2)) == head_dim
        and int(q_work.stride(2)) == head_dim
        and block_d == head_dim
    )
    if not contiguous:
        return 1, block_d != head_dim
    fuse = 1
    while (
        fuse * 2 <= q_heads
        and q_heads % (fuse * 2) == 0
        and (fuse * 2) * block_d <= _PREFILL_PACK_MAX_INNER
    ):
        fuse *= 2
    return fuse, False


def _launch_prefill_batched_logits_pack(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    tile_query_start_loc: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q_work: torch.Tensor,
    weights_work: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    num_reqs: int,
    tile_rows: int,
    max_regions: int,
    row_bound: int,
) -> None:
    """Launch the pack kernel for one tile and one group.

    ``row_bound`` is the per-request row capacity the old grid carried as its
    third axis (``round_up(tile_rows, block_q)``); ``q_work`` rows past it are
    never written.  Rows per program and the fused head span are derived from
    the tensors, so call sites do not carry the launch geometry.
    """
    num_reqs = int(num_reqs)
    row_bound = int(row_bound)
    if num_reqs <= 0 or row_bound <= 0:
        return
    q_heads = int(index_q.shape[2])
    head_dim = int(q_work.shape[-1])
    fuse_heads, d_mask = _prefill_pack_inner_tile(
        index_q,
        q_work,
        q_heads=q_heads,
        head_dim=head_dim,
        block_d=head_dim,
    )
    inner = fuse_heads * head_dim
    block_r = _prefill_pack_row_block(inner)
    _step5_prefill_batched_logits_pack_kernel[(-(-row_bound // block_r), num_reqs)](
        index_q,
        weights,
        tile_query_start_loc,
        cu_seqlens_q,
        cu_seqlens_k,
        q_work,
        weights_work,
        ks,
        ke,
        num_reqs,
        int(tile_rows),
        int(max_regions),
        row_bound,
        int(index_q.stride(0)),
        int(index_q.stride(2)),
        int(index_q.stride(3)),
        int(q_work.stride(0)),
        int(q_work.stride(2)),
        int(q_work.stride(3)),
        int(weights.stride(0)),
        int(weights.stride(2)),
        int(weights_work.stride(0)),
        int(weights_work.stride(2)),
        Q_HEADS=q_heads,
        HEAD_DIM=head_dim,
        BLOCK_D=head_dim,
        BLOCK_R=block_r,
        HP=1 << (q_heads - 1).bit_length(),
        FUSE_HEADS=fuse_heads,
        D_EXT=inner,
        D_MASK=d_mask,
        num_warps=1,
    )


@triton.jit(
    do_not_specialize=_FLATTEN_DECODE_Q_LE4_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _FLATTEN_DECODE_Q_LE4_DYNAMIC_ARGS
        + _FLATTEN_DECODE_Q_LE4_ALIGNMENT_DYNAMIC_ARGS
    ),
)
def _step5_flatten_decode_q_le4_metadata_kernel(
    query_start_loc,
    seq_lens,
    block_table,
    token_seq_lens,
    token_request_indices,
    flat_block_table,
    token_page_counts,
    num_pages,
    block_table_stride0,
    block_table_stride1,
    flat_block_table_stride0,
    flat_block_table_stride1,
    BLOCK_PAGES: tl.constexpr,
    MAX_QUERY_LEN: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
):
    # The caller only enters this path for max_query_len <= 4. The query is
    # already packed in request order, so expand each request's metadata to
    # its at-most-four token rows directly. There is no token->request inverse
    # lookup to perform here.
    request = tl.program_id(0)
    page_tile = tl.program_id(1)
    request_start = tl.load(query_start_loc + request)
    request_end = tl.load(query_start_loc + request + 1)
    request_q_len = request_end - request_start
    request_seq_len = tl.load(seq_lens + request)
    active_pages = tl.minimum(
        num_pages, tl.cdiv(tl.maximum(request_seq_len, 0), KV_BLOCK_SIZE)
    )
    token_offsets = tl.arange(0, MAX_QUERY_LEN)
    tokens = request_start + token_offsets
    token_mask = token_offsets < request_q_len
    if page_tile == 0:
        tl.store(
            token_seq_lens + tokens,
            request_seq_len - request_q_len + token_offsets + 1,
            mask=token_mask,
        )
        tl.store(token_request_indices + tokens, request, mask=token_mask)
        # Q4 uses the first token's table for the whole request. All its
        # token rows need the full request's page bound, even across a page.
        tl.store(token_page_counts + tokens, active_pages, mask=token_mask)

    # Replay retains the captured grid and buffer shape. The device lengths
    # bound the actual copy, and consumers mask columns beyond page_counts.
    tile_start = page_tile * BLOCK_PAGES
    if (request_q_len > 0) & (tile_start < active_pages):
        page_id = tile_start + tl.arange(0, BLOCK_PAGES)
        page_mask = page_id < active_pages
        source = (
            block_table + request * block_table_stride0 + page_id * block_table_stride1
        )
        target = (
            flat_block_table
            + tokens[:, None] * flat_block_table_stride0
            + page_id[None, :] * flat_block_table_stride1
        )
        values = tl.load(source, mask=page_mask, other=-1)
        tl.store(
            target,
            values[None, :],
            mask=token_mask[:, None] & page_mask[None, :],
        )


@triton.jit(
    do_not_specialize=_DECODE_ROW_RANGES_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _DECODE_ROW_RANGES_DYNAMIC_ARGS + _DECODE_ROW_RANGES_ALIGNMENT_DYNAMIC_ARGS
    ),
)
def _step5_decode_row_ranges_kernel(
    seq_lens,
    live_token_slots,
    row_starts,
    row_ends,
    sanitized_seq_lens,
    num_reqs,
    num_regions,
    REGION_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < num_reqs
    seq_len = tl.load(seq_lens + row, mask=mask, other=0)
    live_slot = tl.load(live_token_slots + row, mask=mask, other=-1)
    valid_seq_len = tl.where(live_slot >= 0, seq_len, 0)
    history_end = tl.minimum(
        tl.maximum(valid_seq_len - 1, 0) // REGION_BLOCK_SIZE,
        num_regions,
    )
    tl.store(row_starts + row, 0, mask=mask)
    tl.store(row_ends + row, history_end, mask=mask)
    tl.store(sanitized_seq_lens + row, valid_seq_len, mask=mask)


@triton.jit(
    do_not_specialize=("rows",),
    do_not_specialize_on_alignment=(
        "row_starts_in",
        "row_ends_in",
        "row_starts_out",
        "row_ends_out",
        "valid_rows_ptr",
        "rows",
    ),
)
def _step5_decode_mask_invalid_rows_kernel(
    row_starts_in,
    row_ends_in,
    row_starts_out,
    row_ends_out,
    valid_rows_ptr,
    rows,
):
    row = tl.program_id(0)
    valid = row < rows
    valid = valid & (row < tl.load(valid_rows_ptr).to(tl.int32))
    start = tl.load(row_starts_in + row, mask=valid, other=0).to(tl.int32)
    end = tl.load(row_ends_in + row, mask=valid, other=0).to(tl.int32)
    tl.store(row_starts_out + row, start, mask=row < rows)
    tl.store(row_ends_out + row, end, mask=row < rows)


def round_up(value: int, alignment: int) -> int:
    return (int(value) + int(alignment) - 1) // int(alignment) * int(alignment)


def prefill_paged_logits_q_capacity(
    *,
    tile_rows: int,
    num_prefill_reqs: int,
    block_q: int,
) -> int:
    # Pack pads each request to block_q independently. A full step with
    # two requests and block_q=32 needs Q + 31*2 rows, not round_up(Q, 32).
    # CAPFIX: scratch is locked at first bind, but block_q (=128//q_heads_per_kv)
    # varies per batch geometry (indexer 4 vs attention 16 heads/group -> 32 vs 8).
    # Size for the WIDEST geometry so a later, wider batch cannot exceed it.
    pad = max(int(block_q), 32)
    return round_up(
        int(tile_rows) + int(num_prefill_reqs) * (pad - 1),
        pad,
    )


def prefill_per_request_plan(
    attn_metadata: FlashAttentionMetadata,
    *,
    num_decode_reqs: int,
    num_decode_tokens: int,
    num_prefill_reqs: int,
    tile_start: int,
    tile_rows: int,
    region_block_size: int,
    block_q: int,
    max_regions: int,
) -> Optional[list[tuple[int, int, int, int, int]]]:
    """Host plan for per-request prefill logits: ``(packed_row, tile_row,
    kv_base, q_len, k_len)`` per request.

    Re-derives on the host what ``_step5_prefill_tile_request_meta_kernel``
    writes to ``tile_query_start_loc``/``tile_seq_lens`` (tile clipping plus
    the causal region count) and what ``_step5_prefill_batched_logits_cu_kernel``
    accumulates into ``cu_seqlens_q`` (per-request ``block_q`` padding). Both
    read the same ``query_start_loc``/``seq_lens`` the CPU mirror below is
    filled from, so the two derivations agree by construction. The cu
    kernel also stores each request's gather bound
    ``max(min(q_len, max_regions), min(k_len, max_regions))`` into
    ``k_lens``.

    Returns ``None`` when the CPU mirror is absent or malformed; the
    caller fails closed instead of guessing.
    """
    query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
    required = num_decode_reqs + num_prefill_reqs + 1
    # seq_lens_cpu holds one entry per request, unlike query_start_loc_cpu.
    required_seq_lens = required - 1
    if (
        not isinstance(seq_lens_cpu, torch.Tensor)
        or seq_lens_cpu.device.type != "cpu"
        or seq_lens_cpu.ndim != 1
        or int(seq_lens_cpu.numel()) < required_seq_lens
    ):
        # async scheduling + speculative decode nulls the exact mirror. This
        # plan only walks prefill rows, whose computed-token count is owned by
        # the scheduler rather than derived from draft acceptance, so the
        # upper bound is their exact length.
        seq_lens_cpu = getattr(attn_metadata, "seq_lens_cpu_upper_bound", None)
    if (
        not isinstance(query_start_loc_cpu, torch.Tensor)
        or query_start_loc_cpu.device.type != "cpu"
        or query_start_loc_cpu.ndim != 1
        or int(query_start_loc_cpu.numel()) < required
        or not isinstance(seq_lens_cpu, torch.Tensor)
        or seq_lens_cpu.device.type != "cpu"
        or seq_lens_cpu.ndim != 1
        or int(seq_lens_cpu.numel()) < required_seq_lens
    ):
        return None

    tile_end = tile_start + tile_rows
    plan: list[tuple[int, int, int, int, int]] = []
    packed_row = 0
    for request in range(num_prefill_reqs):
        source = num_decode_reqs + request
        start = int(query_start_loc_cpu[source]) - num_decode_tokens
        end = int(query_start_loc_cpu[source + 1]) - num_decode_tokens
        clipped_start = max(min(start, tile_end), tile_start)
        clipped_end = max(min(end, tile_end), tile_start)
        tile_row = clipped_start - tile_start
        q_len = max(clipped_end - clipped_start, 0)
        # ``history`` excludes the query's own region, so a request's live KV
        # is everything up to the last tile row it owns in this tile.
        context_len = max(int(seq_lens_cpu[source]) - max(end - start, 0), 0)
        tile_seq_len = context_len + max(tile_start - start, 0) + q_len
        k_len = min(
            (tile_seq_len + region_block_size - 1) // region_block_size,
            max_regions,
        )
        plan.append((packed_row, tile_row, request * max_regions, q_len, k_len))
        packed_row += (q_len + block_q - 1) // block_q * block_q
    return plan


def region_bucket(num_regions: int, sparse_topk: int) -> int:
    """Decode selector region capacity (a count, not bytes).

    Distinct from prefill ``candidate_capacity`` in ``step5_kernel/topk.py``.
    """
    return _step5_sparse_gqa_region_capacity(
        num_regions,
        sparse_topk,
    )


def topk_capacity(sparse_topk: int) -> int:
    """Validated decode top-k width. Prefill uses ``candidate_capacity``."""
    topk = int(sparse_topk)
    if topk <= 0:
        raise ValueError(f"Step5 DSA sparse_topk must be positive, got {topk}")
    return topk


def prefill_group_request_rows(
    kernel_block_table: torch.Tensor,
    row_owners: torch.Tensor,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-major ``(request, block table)`` rows for a multi-group tile.

    Row ``g * tile_rows + t`` scores group ``g`` of token row ``t``, so it reads
    request ``g * requests + owner[t]`` of a block table that is the per-request
    table repeated once per group.
    """
    requests = int(kernel_block_table.shape[0])
    group_ids = torch.arange(
        int(groups), device=kernel_block_table.device, dtype=torch.int32
    )
    owners = row_owners.to(dtype=torch.int32)
    request_rows = (group_ids[:, None] * requests + owners[None, :]).reshape(-1)
    return request_rows, kernel_block_table.repeat(int(groups), 1)


def prefill_kernel_block_table(
    buffers,
    *,
    block_table: torch.Tensor,
    kv_cache: torch.Tensor,
    padded_regions: int,
    device: torch.device,
    scratch_name: str = "kernel_block_table",
    sparse_region_block_size,
    page_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    kernel_page_size = PAGE_SIZE
    vllm_block_size = int(kv_cache.shape[2])
    if vllm_block_size <= 0 or vllm_block_size % kernel_page_size != 0:
        raise RuntimeError(
            "Step5 DSA sparse_gqa requires KV block size to be a "
            f"positive multiple of {kernel_page_size}, got "
            f"{vllm_block_size}."
        )
    kernel_pages_per_vllm_block = vllm_block_size // kernel_page_size
    region_block_size = max(int(sparse_region_block_size), 1)
    regions_per_page = max(kernel_page_size // region_block_size, 1)
    pages_needed = (int(padded_regions) + regions_per_page - 1) // regions_per_page
    kernel_block_table = buffers.at_least(
        scratch_name,
        (int(block_table.shape[0]), int(pages_needed)),
        device=device,
        dtype=torch.int32,
    )
    total = int(kernel_block_table.numel())
    _kv_shape = kv_cache.shape
    # Packed-content caches are blocks-first; K/V-first caches keep blocks in
    # dim 1. Derive the physical block count from whichever layout we got.
    num_cache_blocks = int(
        _kv_shape[1] if len(_kv_shape) >= 2 and _kv_shape[0] == 2 else _kv_shape[0]
    )
    _step5_expand_block_table_kernel[(triton.cdiv(total, 1024),)](
        block_table,
        kernel_block_table,
        page_counts,
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        int(kernel_pages_per_vllm_block),
        int(pages_needed),
        num_cache_blocks,
        int(block_table.stride(0)),
        int(block_table.stride(1)),
        int(kernel_block_table.stride(0)),
        int(kernel_block_table.stride(1)),
        VALIDATE_PHYSICAL_PAGE=True,
        HAS_PAGE_COUNTS=page_counts is not None,
        BLOCK=1024,
    )
    return kernel_block_table


def arm_flattened_decode_indexer(
    step_metadata: Step5DSAStepMetadata,
    *,
    max_query_len: int,
    query_start_loc: torch.Tensor,
    valid_requests: torch.Tensor | None,
) -> None:
    """Choose the indexer for a step that flattens every decode token.

    Flattening still runs for both choices. Topk and sparse attention
    read one row per token. ``max_query_len > 1`` keeps the pre-flatten
    request spans and selects ``q_len=4``. A one-token step clears those
    spans so replay cannot reuse a verify boundary, and selects ``q_len=1``.
    """
    if max_query_len > 1:
        step_metadata.decode_group_query_start = query_start_loc
        step_metadata.decode_group_valid_requests = valid_requests
    else:
        step_metadata.decode_group_query_start = None
        step_metadata.decode_group_valid_requests = None


def score_decode_q4(
    buffers,
    *,
    index_q: torch.Tensor,
    proxy_weights: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    paged_summary_block_table: torch.Tensor,
    table_indices: torch.Tensor,
    logits_starts: torch.Tensor,
    logits_ends: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    step_metadata: Step5DSAStepMetadata,
    region_scores_out: torch.Tensor,
    num_regions: int,
) -> torch.Tensor:
    """``q_len=4`` bands, one ``fp8_paged_region_indexer_logits`` call.

    Pack and scatter keep the group axis. The indexer scores every group
    in that call, and one packed token's window is shared. ``groups == 1``
    still writes the flat ``[rows, regions]`` buffer. ``groups > 1``
    writes ``[rows, groups, regions]`` and returns rows ordered
    ``token * groups + group``.
    """
    boundaries = step_metadata.decode_group_query_start
    if boundaries is None:
        raise RuntimeError("q_len=4 decode scoring requires request boundaries")
    group_requests = int(boundaries.shape[0]) - 1
    if group_requests <= 0:
        return region_scores_out
    groups = int(index_q.shape[1])
    token_rows = int(region_scores_out.shape[0])
    q = index_q[:token_rows]
    weights = proxy_weights[:token_rows]
    if groups == 1:
        dest = region_scores_out
    else:
        dest = buffers.at_least(
            "sparse_logits_workspace_groups",
            (token_rows, groups, int(num_regions)),
            device=index_q.device,
            dtype=torch.float32,
        )
    group_rows = 4 * group_requests
    grouped_workspace = (
        buffers.at_least(
            "q4_query",
            (group_rows, groups, 4, 256),
            device=index_q.device,
            dtype=torch.float8_e4m3fn,
        ),
        buffers.at_least(
            "q4_weights",
            (group_rows, groups, 4),
            device=index_q.device,
            dtype=torch.float32,
        ),
        buffers.at_least(
            "q4_table",
            (group_requests,),
            device=index_q.device,
            dtype=torch.int32,
        ),
        buffers.at_least(
            "q4_starts",
            (group_rows,),
            device=index_q.device,
            dtype=torch.int32,
        ),
        buffers.at_least(
            "q4_ends",
            (group_rows,),
            device=index_q.device,
            dtype=torch.int32,
        ),
        buffers.at_least(
            "q4_scores",
            (group_rows, groups, int(num_regions)),
            device=index_q.device,
            dtype=torch.float32,
        ),
    )
    with torch.profiler.record_function("step5_dsa.decode_meta.q4"):
        decode_paged_logits_q4(
            q,
            weights,
            summary_cache.mean_cache,
            paged_summary_block_table,
            table_indices,
            boundaries,
            logits_starts,
            logits_ends,
            valid_tokens,
            step_metadata.decode_group_valid_requests,
            dest,
            grouped_workspace,
        )
    if groups == 1:
        return dest
    return dest.reshape(token_rows * groups, int(num_regions))


def score_decode_q1(
    buffers,
    *,
    index_q: torch.Tensor,
    proxy_weights: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    paged_summary_block_table: torch.Tensor,
    request_indices: torch.Tensor,
    table_indices: torch.Tensor,
    row_starts: torch.Tensor,
    sanitized_seq_lens: torch.Tensor,
    valid_requests: torch.Tensor | None,
    valid_tokens: torch.Tensor | None,
    logits_ks: torch.Tensor,
    logits_ke: torch.Tensor,
    logits_starts: torch.Tensor,
    logits_ends: torch.Tensor,
    logits_req: torch.Tensor,
    logits_k_fp8: torch.Tensor,
    region_scores_out: torch.Tensor,
    step_metadata: Step5DSAStepMetadata,
    num_reqs: int,
    region_block_size: int,
) -> torch.Tensor:
    """``decode_paged_logits_q1``: one row per flattened token."""
    if step_metadata.decode_batch_row_ends is None:
        batch_row_ends = buffers.at_least(
            "decode_batch_row_ends",
            (num_reqs,),
            device=index_q.device,
            dtype=torch.int32,
        )
        torch.add(sanitized_seq_lens, region_block_size - 1, out=batch_row_ends)
        torch.div(
            batch_row_ends,
            region_block_size,
            rounding_mode="floor",
            out=batch_row_ends,
        )
        step_metadata.decode_batch_row_ends = batch_row_ends
    else:
        batch_row_ends = step_metadata.decode_batch_row_ends
    with torch.profiler.record_function("step5_dsa.decode_meta.q1"):
        return decode_paged_logits_q1(
            index_q.unsqueeze(1),
            proxy_weights.unsqueeze(1),
            summary_cache.mean_cache,
            paged_summary_block_table,
            request_indices,
            row_starts,
            batch_row_ends.unsqueeze(-1),
            row_table_idx=table_indices,
            out=region_scores_out.unsqueeze(1),
            valid_requests=valid_requests,
            valid_tokens=valid_tokens,
            ks=logits_ks,
            ke=logits_ke,
            starts=logits_starts,
            ends=logits_ends,
            req=logits_req,
            k_fp8=logits_k_fp8,
            window_q_len=1,
            windows_ready=True,
        )


def score_decode_kv_groups(
    buffers,
    *,
    index_q: torch.Tensor,
    proxy_weights: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    paged_summary_block_table: torch.Tensor,
    request_indices: torch.Tensor,
    table_indices: torch.Tensor,
    row_starts: torch.Tensor,
    sanitized_seq_lens: torch.Tensor,
    valid_requests: torch.Tensor | None,
    valid_tokens: torch.Tensor | None,
    logits_ks: torch.Tensor,
    logits_ke: torch.Tensor,
    logits_starts: torch.Tensor,
    logits_ends: torch.Tensor,
    logits_req: torch.Tensor,
    logits_k_fp8: torch.Tensor,
    step_metadata: Step5DSAStepMetadata,
    region_scores_out: torch.Tensor,
    num_reqs: int,
    num_regions: int,
    region_block_size: int,
) -> torch.Tensor:
    """One ``decode_paged_logits_q1`` over ``[tokens, groups, 4, 256]``.

    Each group keeps its own 4 indexer Q heads and reads the same summary
    head. Windows stay one row per token; the kernel shares them across
    groups. ``q_len`` stays 1. The returned rows are ordered
    ``token * groups + group``.
    """
    del region_scores_out
    groups = int(index_q.shape[1])
    grouped = buffers.at_least(
        "sparse_logits_workspace_groups",
        (int(num_reqs), groups, int(num_regions)),
        device=index_q.device,
        dtype=torch.float32,
    )
    if step_metadata.decode_batch_row_ends is None:
        batch_row_ends = buffers.at_least(
            "decode_batch_row_ends",
            (num_reqs,),
            device=index_q.device,
            dtype=torch.int32,
        )
        torch.add(sanitized_seq_lens, region_block_size - 1, out=batch_row_ends)
        torch.div(
            batch_row_ends,
            region_block_size,
            rounding_mode="floor",
            out=batch_row_ends,
        )
        step_metadata.decode_batch_row_ends = batch_row_ends
    else:
        batch_row_ends = step_metadata.decode_batch_row_ends
    with torch.profiler.record_function("step5_dsa.decode_meta.q1_groups"):
        decode_paged_logits_q1(
            index_q[:num_reqs].unsqueeze(1),
            proxy_weights[:num_reqs].unsqueeze(1),
            summary_cache.mean_cache,
            paged_summary_block_table,
            request_indices,
            row_starts,
            batch_row_ends.unsqueeze(-1),
            row_table_idx=table_indices,
            out=grouped,
            valid_requests=valid_requests,
            valid_tokens=valid_tokens,
            ks=logits_ks[:num_reqs],
            ke=logits_ke[:num_reqs],
            starts=logits_starts[:num_reqs],
            ends=logits_ends[:num_reqs],
            req=logits_req[:num_reqs],
            k_fp8=logits_k_fp8,
            window_q_len=1,
            windows_ready=True,
        )
    return grouped.reshape(int(num_reqs) * groups, int(num_regions))


def build_decode_meta(
    buffers,
    *,
    query: torch.Tensor,
    proxy_query: torch.Tensor,
    proxy_weights: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_table: torch.Tensor,
    kv_cache: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    summary_num_regions: int,
    live_token_slots: torch.Tensor,
    step_metadata: Step5DSAStepMetadata,
    valid_requests: torch.Tensor | None = None,
    valid_tokens: torch.Tensor | None = None,
    region_pages: int | None = None,
    fa_virtual_page_groups: int = 1,
    stable_topk: bool | None = None,
    sparse_region_block_size,
    sparse_topk,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
]:
    num_reqs = int(query.shape[0])
    region_block_size = int(sparse_region_block_size)
    index_q = proxy_query
    num_regions = int(summary_num_regions)
    # Keep selector/sort topology structural. Short contexts constrain the
    # live candidate interval through row_starts/row_ends; changing topk
    # here would change the packed metadata width mid-step.
    topk = topk_capacity(sparse_topk)
    seq_lens_i32 = seq_lens
    query_start_loc_i32 = query_start_loc[: num_reqs + 1]
    q_heads_per_kv = int(index_q.shape[2])
    if q_heads_per_kv != _BATCH_DECODE_Q_HEADS_PER_KV:
        raise ValueError(
            "Step5 decode indexer requires 4 query heads per KV head, "
            f"got {q_heads_per_kv}."
        )
    if step_metadata.decode_row_ranges is None:
        step_metadata.decode_row_ranges = buffers.at_least(
            "decode_meta_row_ranges",
            (3, round_up(int(num_reqs), 4)),
            device=query.device,
            dtype=torch.int32,
        )
    row_ranges = step_metadata.decode_row_ranges
    if step_metadata.decode_logits_windows is None:
        # These metadata values depend only on this step's seq_lens,
        # live_token_slots, block_table and request indices; every DSA
        # layer in the step reads identical content, so build them once.
        block = 256
        _step5_decode_row_ranges_kernel[(triton.cdiv(num_reqs, block),)](
            seq_lens_i32,
            live_token_slots,
            row_ranges[0, :num_reqs],
            row_ranges[1, :num_reqs],
            row_ranges[2, :num_reqs],
            num_reqs,
            num_regions,
            REGION_BLOCK_SIZE=region_block_size,
            BLOCK=block,
            num_warps=4,
        )
    row_starts = row_ranges[0, :num_reqs]
    row_ends = row_ranges[1, :num_reqs]
    sanitized_seq_lens = row_ranges[2, :num_reqs]
    topk_row_starts = row_starts
    topk_row_ends = row_ends
    if valid_tokens is not None:
        if step_metadata.decode_topk_row_starts is None:
            topk_row_starts = buffers.at_least(
                "decode_meta_topk_row_starts",
                (num_reqs,),
                device=query.device,
                dtype=torch.int32,
            )
            topk_row_ends = buffers.at_least(
                "decode_meta_topk_row_ends",
                (num_reqs,),
                device=query.device,
                dtype=torch.int32,
            )
            _step5_decode_mask_invalid_rows_kernel[(num_reqs,)](
                row_starts,
                row_ends,
                topk_row_starts,
                topk_row_ends,
                valid_tokens,
                num_reqs,
            )
            step_metadata.decode_topk_row_starts = topk_row_starts
            step_metadata.decode_topk_row_ends = topk_row_ends
        else:
            topk_row_starts = step_metadata.decode_topk_row_starts
            topk_row_ends = step_metadata.decode_topk_row_ends
    if step_metadata.decode_request_indices is None:
        request_indices = buffers.at_least(
            "decode_meta_request_indices",
            (num_reqs,),
            device=query.device,
            dtype=torch.int32,
        )
        torch.arange(int(num_reqs), out=request_indices)
        step_metadata.decode_request_indices = request_indices
    request_indices = step_metadata.decode_request_indices
    table_indices = step_metadata.decode_table_indices
    if table_indices is None:
        table_indices = request_indices
        step_metadata.decode_table_indices = table_indices
    flattened = step_metadata.decode_flattened
    page_counts = flattened.page_counts if flattened is not None else None
    with torch.profiler.record_function("step5_dsa.decode_meta.paged_summary"):
        if step_metadata.decode_paged_summary is None:
            step_metadata.decode_paged_summary = (
                build_decode_paged_summary_block_table_and_valid_step3p5(
                    summary_cache=summary_cache,
                    block_table=block_table,
                    seq_lens=seq_lens_i32,
                    live_token_slots=live_token_slots,
                    page_counts=page_counts,
                    num_regions=int(num_regions),
                    device=query.device,
                )
            )
    paged_summary_block_table, decode_summary_valid = step_metadata.decode_paged_summary
    with torch.profiler.record_function("step5_dsa.decode_meta.weighted_logits"):
        region_scores_out = buffers.at_least(
            "sparse_logits_workspace",
            (int(num_reqs), int(num_regions)),
            device=query.device,
            dtype=torch.float32,
        )
        # The logits window metadata is step-invariant too (dedicated
        # names: prefill aliases ks/ke/k_len/req later in a mixed step).
        logits_k_fp8 = buffers.at_least(
            "prefill_paged_logits_k_fp8",
            (num_reqs * num_regions, 256),
            device=query.device,
            dtype=torch.float8_e4m3fn,
        )
        # One window per flattened token. q_len=4 packs those rows
        # after this; the window count stays equal to the token count.
        if step_metadata.decode_logits_windows is None:
            from vllm_metax.models.step5.step5_kernel.logits import (
                _decode_kv_windows_fused,
            )

            n_rows = int(num_reqs)
            lks = buffers.at_least(
                "decode_paged_logits_ks",
                (n_rows,),
                device=query.device,
                dtype=torch.int32,
            )
            local_key = buffers.at_least(
                "decode_paged_logits_ke",
                (n_rows,),
                device=query.device,
                dtype=torch.int32,
            )
            lstarts = buffers.at_least(
                "decode_paged_logits_starts",
                (n_rows,),
                device=query.device,
                dtype=torch.int32,
            )
            lends = buffers.at_least(
                "decode_paged_logits_ends",
                (n_rows,),
                device=query.device,
                dtype=torch.int32,
            )
            lreq = buffers.at_least(
                "decode_paged_logits_req",
                (n_rows,),
                device=query.device,
                dtype=torch.int32,
            )
            windows = _decode_kv_windows_fused(
                batch_size=int(num_reqs),
                q_len=1,
                max_regions=int(num_regions),
                row_req_idx=request_indices,
                row_table_idx=table_indices,
                valid_requests=(
                    valid_requests
                    if valid_requests is not None
                    else torch.full(
                        (1,),
                        int(num_reqs),
                        dtype=torch.int32,
                        device=query.device,
                    )
                ),
                valid_tokens=valid_tokens,
                table_rows=int(paged_summary_block_table.shape[0]),
                device=query.device,
                row_starts=row_starts,
                row_ends=row_ends,
                ks=lks,
                ke=local_key,
                starts=lstarts,
                ends=lends,
                req=lreq,
            )
            step_metadata.decode_logits_windows = windows
        logits_ks, logits_ke, logits_starts, logits_ends, logits_req = (
            step_metadata.decode_logits_windows
        )
        groups = int(index_q.shape[1])
        if step_metadata.decode_group_query_start is not None:
            region_scores = score_decode_q4(
                buffers=buffers,
                index_q=index_q,
                proxy_weights=proxy_weights,
                summary_cache=summary_cache,
                paged_summary_block_table=paged_summary_block_table,
                table_indices=table_indices,
                logits_starts=logits_starts,
                logits_ends=logits_ends,
                valid_tokens=valid_tokens,
                step_metadata=step_metadata,
                region_scores_out=region_scores_out,
                num_regions=num_regions,
            )
            if groups == 1:
                region_scores = region_scores.view(num_reqs, num_regions)
        elif groups > 1:
            region_scores = score_decode_kv_groups(
                buffers=buffers,
                index_q=index_q,
                proxy_weights=proxy_weights,
                summary_cache=summary_cache,
                paged_summary_block_table=paged_summary_block_table,
                request_indices=request_indices,
                table_indices=table_indices,
                row_starts=row_starts,
                sanitized_seq_lens=sanitized_seq_lens,
                valid_requests=valid_requests,
                valid_tokens=valid_tokens,
                logits_ks=logits_ks,
                logits_ke=logits_ke,
                logits_starts=logits_starts,
                logits_ends=logits_ends,
                logits_req=logits_req,
                logits_k_fp8=logits_k_fp8,
                step_metadata=step_metadata,
                region_scores_out=region_scores_out,
                num_reqs=num_reqs,
                num_regions=num_regions,
                region_block_size=region_block_size,
            )
        else:
            region_scores = score_decode_q1(
                buffers=buffers,
                index_q=index_q,
                proxy_weights=proxy_weights,
                summary_cache=summary_cache,
                paged_summary_block_table=paged_summary_block_table,
                request_indices=request_indices,
                table_indices=table_indices,
                row_starts=row_starts,
                sanitized_seq_lens=sanitized_seq_lens,
                valid_requests=valid_requests,
                valid_tokens=valid_tokens,
                logits_ks=logits_ks,
                logits_ke=logits_ke,
                logits_starts=logits_starts,
                logits_ends=logits_ends,
                logits_req=logits_req,
                logits_k_fp8=logits_k_fp8,
                region_scores_out=region_scores_out,
                step_metadata=step_metadata,
                num_reqs=num_reqs,
                region_block_size=region_block_size,
            )
            region_scores = region_scores.view(num_reqs, num_regions)

    padded_regions = region_bucket(num_regions, sparse_topk)
    groups = int(index_q.shape[1])
    meta_rows = int(num_reqs) * groups
    if groups > 1:
        # One topk row per (token, group). Each virtual row is its own
        # q_len=1 request so query_pos stays ``seq_len - 1``.
        #
        # Every input here is step-invariant: ``decode_summary_valid`` is
        # owned by ``decode_paged_summary``, the row vectors by
        # ``decode_row_ranges`` / ``decode_topk_row_starts``, and
        # ``valid_tokens`` is refilled once per step before replay. Build the
        # expansions once per step and let every DSA layer read the same
        # tensors. Per layer they were pure metadata plumbing, and
        # ``prepare_valid`` in particular re-materializes a
        # ``[num_reqs * groups, num_regions]`` bool mask that dominated the
        # decode metadata stage.
        grouped_meta = step_metadata.decode_group_meta
        if grouped_meta is None:
            grouped_meta = (
                decode_summary_valid.repeat_interleave(groups, dim=0),
                row_starts.repeat_interleave(groups),
                row_ends.repeat_interleave(groups),
                sanitized_seq_lens.repeat_interleave(groups),
                topk_row_starts.repeat_interleave(groups),
                topk_row_ends.repeat_interleave(groups),
                torch.arange(meta_rows + 1, device=query.device, dtype=torch.int32),
                torch.arange(meta_rows, device=query.device, dtype=torch.int32),
                valid_tokens * groups if valid_tokens is not None else None,
            )
            step_metadata.decode_group_meta = grouped_meta
        (
            prepare_valid,
            prepare_starts,
            prepare_ends,
            meta_seq,
            meta_topk_starts,
            meta_topk_ends,
            meta_qsl,
            meta_req,
            meta_valid,
        ) = grouped_meta
    else:
        prepare_valid = decode_summary_valid
        prepare_starts = row_starts
        prepare_ends = row_ends
        meta_seq = sanitized_seq_lens
        meta_topk_starts = topk_row_starts
        meta_topk_ends = topk_row_ends
        meta_qsl = query_start_loc_i32
        meta_req = table_indices
        meta_valid = valid_tokens
    with torch.profiler.record_function("step5_dsa.decode_meta.prepare_topk"):
        prepared_region_scores = buffers.at_least(
            "decode_meta_region_scores_prepared",
            (int(meta_rows), int(padded_regions)),
            device=query.device,
            dtype=region_scores.dtype,
        )
        # Tiles fully outside [row_start, row_end) stay unwritten.
        # Decode row_start is 0, and region_topk_ids only reads [0, row_end).
        torch.ops._C.prepare_topk_scores(
            region_scores,
            prepare_valid,
            prepare_starts,
            prepare_ends,
            prepared_region_scores,
            int(num_regions),
            int(padded_regions),
            True,
        )
        region_scores = prepared_region_scores
    with torch.profiler.record_function("step5_dsa.decode_meta.kernel_block_table"):
        if step_metadata.decode_kernel_block_table is None:
            step_metadata.decode_kernel_block_table = prefill_kernel_block_table(
                buffers=buffers,
                block_table=block_table,
                kv_cache=kv_cache,
                padded_regions=padded_regions,
                device=query.device,
                scratch_name="decode_kernel_block_table",
                sparse_region_block_size=sparse_region_block_size,
                page_counts=page_counts,
            )
    kernel_block_table = step_metadata.decode_kernel_block_table
    if groups > 1:
        # Same step-invariant expansion as ``decode_group_meta``: the source
        # comes from ``decode_kernel_block_table``, so share one copy.
        if step_metadata.decode_group_kernel_block_table is None:
            step_metadata.decode_group_kernel_block_table = (
                kernel_block_table.repeat_interleave(groups, dim=0)
            )
        kernel_block_table = step_metadata.decode_group_kernel_block_table
    region_counts = buffers.at_least(
        "decode_meta_region_counts",
        (int(meta_rows),),
        device=query.device,
        dtype=torch.int32,
    )
    # The grouped consumer uses virtual page IDs and per-row seqused_k.
    # Keep the separate prep for layouts outside the fixed-page converter
    # and when its optional device-side validation is requested.
    grouped_fa_meta = (
        groups == fa_virtual_page_groups == 2
        and step5_envs.VLLM_METAX_STEP5_FUSE_GROUPED_FA_META
        and not step5_envs.VLLM_METAX_STEP5_PREP_DEVICE_ASSERT
    )
    fused_fa_meta = bool(
        region_pages is not None
        and int(topk) + 1 <= 513
        and (groups == 1 or grouped_fa_meta)
    )
    fa_workspace: (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    ) = None
    if fused_fa_meta:
        # Gather-only (table, seqlens, empty, cu_q, cu_k) workspace; the
        # converter writes the inactive rows itself, so the counts clear
        # below is not needed.
        fa_workspace = decode_fa_meta_workspace(
            query.device, int(meta_rows), int(topk) + 1
        )
    else:
        # The metadata converter intentionally leaves invalid token rows
        # untouched during Graph replay. Clear counts first so a shorter
        # replay cannot reuse a previous row's split-KV work description.
        region_counts.zero_()
    region_packed_indices = buffers.at_least(
        "decode_meta_region_packed_indices",
        (int(meta_rows), int(topk) + 1),
        device=query.device,
        dtype=torch.int64,
    )
    with torch.profiler.record_function("step5_dsa.decode_meta.topk_selector"):
        decode_sparse_meta(
            region_scores,
            meta_seq,
            kernel_block_table,
            meta_req,
            topk=int(topk),
            row_starts=meta_topk_starts,
            row_ends=meta_topk_ends,
            query_start_loc=meta_qsl,
            block_counts_out=region_counts,
            block_packed_indices_out=region_packed_indices,
            logical_num_regions=int(num_regions),
            valid_rows=meta_valid,
            active_rows=meta_rows,
            fa_table_out=fa_workspace[0] if fa_workspace else None,
            fa_seqlens_out=fa_workspace[1] if fa_workspace else None,
            fa_empty_out=fa_workspace[2] if fa_workspace else None,
            fa_cu_q_out=fa_workspace[3] if fa_workspace else None,
            fa_cu_k_out=fa_workspace[4] if fa_workspace else None,
            num_region_pages=(
                int(region_pages)
                if fa_workspace is not None and region_pages is not None
                else None
            ),
            fa_virtual_page_groups=2 if grouped_fa_meta and fused_fa_meta else 1,
            stable=stable_topk,
        )
    fa_meta: NormalizedGroupedDecodeFAMeta | NormalizedDecodeFAMeta | None = None
    if fa_workspace is not None:
        table, lengths, empty, cu_q, cu_k = fa_workspace
        if grouped_fa_meta:
            fa_meta = NormalizedGroupedDecodeFAMeta((table, cu_q, lengths, empty))
        else:
            fa_meta = NormalizedDecodeFAMeta((table, cu_q, cu_k, empty))
    return (
        region_counts,
        region_packed_indices,
        sanitized_seq_lens,
        fa_meta,
    )


class FlattenedDecodeMetadata(NamedTuple):
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    request_indices: torch.Tensor
    page_counts: torch.Tensor


def flatten_decode_q_le4_metadata(
    buffers,
    *,
    step_metadata: Step5DSAStepMetadata,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    num_tokens: int,
    max_seq_len: int,
    kv_block_size: int,
) -> FlattenedDecodeMetadata:
    """Expand request metadata once per forward, including each graph replay."""
    if step_metadata.decode_flattened is not None:
        return step_metadata.decode_flattened
    num_reqs = int(block_table.shape[0])
    num_pages = min(int(block_table.shape[1]), triton.cdiv(max_seq_len, kv_block_size))
    flat_query_start_loc = buffers.at_least(
        "decode_q_le4_query_start_loc",
        (int(num_tokens) + 1,),
        device=query_start_loc.device,
        dtype=torch.int32,
    )
    torch.arange(
        int(num_tokens) + 1,
        out=flat_query_start_loc,
    )
    flat_seq_lens = buffers.at_least(
        "decode_q_le4_seq_lens",
        (int(num_tokens),),
        device=query_start_loc.device,
        dtype=torch.int32,
    )
    flat_request_indices = buffers.at_least(
        "decode_q_le4_request_indices",
        (int(num_tokens),),
        device=query_start_loc.device,
        dtype=torch.int32,
    )
    flat_page_counts = buffers.at_least(
        "decode_q_le4_page_counts",
        (int(num_tokens),),
        device=query_start_loc.device,
        dtype=torch.int32,
    )
    flat_block_table = buffers.at_least(
        "decode_q_le4_block_table",
        (int(num_tokens), num_pages),
        device=block_table.device,
        dtype=block_table.dtype,
    )
    num_page_tiles = triton.cdiv(num_pages, 128)
    _step5_flatten_decode_q_le4_metadata_kernel[(num_reqs, num_page_tiles)](
        query_start_loc,
        seq_lens,
        block_table,
        flat_seq_lens,
        flat_request_indices,
        flat_block_table,
        flat_page_counts,
        num_pages,
        int(block_table.stride(0)),
        int(block_table.stride(1)),
        int(flat_block_table.stride(0)),
        int(flat_block_table.stride(1)),
        BLOCK_PAGES=128,
        MAX_QUERY_LEN=4,
        KV_BLOCK_SIZE=kv_block_size,
        num_warps=4,
    )
    flattened = FlattenedDecodeMetadata(
        flat_query_start_loc,
        flat_seq_lens,
        flat_block_table,
        flat_request_indices,
        flat_page_counts,
    )
    step_metadata.decode_flattened = flattened
    step_metadata.decode_request_indices = flat_request_indices
    step_metadata.decode_table_indices = flat_query_start_loc[:-1]
    return flattened


def prepare_prefill_step_metadata(
    buffers,
    *,
    kv_cache: torch.Tensor,
    attn_metadata: FlashAttentionMetadata,
    step_metadata: Step5DSAStepMetadata,
    num_decode_reqs: int,
    num_decode_tokens: int,
    num_prefill_reqs: int,
    total_prefill_tokens: int,
    max_regions: int,
    tile_capacity: int,
    sparse_region_block_size,
) -> None:
    if step_metadata.prefill_tile_query_start_loc is not None:
        return
    if total_prefill_tokens <= 0 or num_prefill_reqs <= 0:
        return

    prefill_block_table = attn_metadata.block_table[
        num_decode_reqs : num_decode_reqs + num_prefill_reqs
    ]
    if prefill_block_table.data_ptr() % 16 != 0:
        raise RuntimeError(
            "Step5 DSA mixed prefill requires 16-byte aligned block_table rows."
        )
    step_metadata.prefill_kernel_block_table = prefill_kernel_block_table(
        buffers=buffers,
        block_table=prefill_block_table,
        kv_cache=kv_cache,
        padded_regions=max_regions,
        device=attn_metadata.query_start_loc.device,
        scratch_name="prefill_kernel_block_table",
        sparse_region_block_size=sparse_region_block_size,
    )
    num_tiles = triton.cdiv(total_prefill_tokens, tile_capacity)
    tile_query_start_loc = buffers.at_least(
        "prefill_step_tile_query_start_loc",
        (num_tiles, num_prefill_reqs + 1),
        device=attn_metadata.query_start_loc.device,
        dtype=torch.int32,
    )
    tile_seq_lens = buffers.at_least(
        "prefill_step_tile_seq_lens",
        (num_tiles, num_prefill_reqs),
        device=attn_metadata.query_start_loc.device,
        dtype=torch.int32,
    )
    row_owners = buffers.at_least(
        "prefill_step_row_owners",
        (total_prefill_tokens,),
        device=attn_metadata.query_start_loc.device,
        dtype=torch.int32,
    )
    history_lengths = buffers.at_least(
        "prefill_step_history_lengths",
        (total_prefill_tokens,),
        device=attn_metadata.query_start_loc.device,
        dtype=torch.int32,
    )
    q_positions = buffers.at_least(
        "prefill_step_q_positions",
        (total_prefill_tokens,),
        device=attn_metadata.query_start_loc.device,
        dtype=torch.int32,
    )
    region_block_size = int(sparse_region_block_size)
    for tile_idx in range(num_tiles):
        tile_start = tile_idx * tile_capacity
        tile_rows = min(tile_capacity, total_prefill_tokens - tile_start)
        _step5_prefill_tile_request_meta_kernel[(num_prefill_reqs,)](
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            tile_query_start_loc[tile_idx],
            tile_seq_lens[tile_idx],
            row_owners[tile_start : tile_start + tile_rows],
            history_lengths[tile_start : tile_start + tile_rows],
            q_positions[tile_start : tile_start + tile_rows],
            num_prefill_reqs,
            num_decode_reqs,
            num_decode_tokens,
            tile_start,
            tile_rows,
            max_regions,
            REGION_BLOCK_SIZE=region_block_size,
            BLOCK=256,
            num_warps=4,
        )

    step_metadata.prefill_tile_query_start_loc = tile_query_start_loc
    step_metadata.prefill_tile_seq_lens = tile_seq_lens
    step_metadata.prefill_row_owners = row_owners
    step_metadata.prefill_history_lengths = history_lengths
    step_metadata.prefill_q_positions = q_positions
    step_metadata.prefill_tile_capacity = int(tile_capacity)
    step_metadata.prefill_num_tiles = int(num_tiles)
    step_metadata.prefill_num_reqs = int(num_prefill_reqs)
    step_metadata.prefill_total_tokens = int(total_prefill_tokens)


def prefill_tile_multi_group(
    buffers,
    *,
    index_q: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output_view: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    prefill_block_table: torch.Tensor,
    kernel_block_table: torch.Tensor,
    tile_query_start_loc_view: torch.Tensor,
    tile_seq_lens_view: torch.Tensor,
    row_owners_view: torch.Tensor,
    q_positions_view: torch.Tensor,
    attn_metadata: FlashAttentionMetadata,
    step_metadata: Step5DSAStepMetadata,
    tile_idx: int,
    tile_rows: int,
    tile_token_start: int,
    num_prefill_reqs: int,
    num_decode_reqs: int,
    num_decode_tokens: int,
    tile_start: int,
    max_regions: int,
    topk: int,
    region_block_size: int,
    actual_num_regions: int,
    max_num_seqs,
    scale,
    fp8=None,
) -> None:
    """Score, select, and attend one prefill tile with several KV groups.

    Logits are G calls of the existing prefill entry. Topk is one launch
    on group-major rows ``g * tile + t``. FA is one varlen whose segments
    are ``(group, request)``.
    """
    groups = int(index_q.shape[1])
    q_heads_per_kv = int(index_q.shape[2])
    block_q = 128 // q_heads_per_kv
    q_capacity = prefill_paged_logits_q_capacity(
        tile_rows=tile_rows,
        num_prefill_reqs=num_prefill_reqs,
        block_q=block_q,
    )
    max_request_q_capacity = round_up(tile_rows, block_q)
    q_work = buffers.at_least(
        "prefill_paged_logits_q_work",
        (q_capacity, 1, q_heads_per_kv, 256),
        device=query.device,
        dtype=torch.float8_e4m3fn,
    )
    weights_work = buffers.at_least(
        "prefill_paged_logits_weights_work",
        (q_capacity, 1, q_heads_per_kv),
        device=query.device,
        dtype=torch.float32,
    )
    ks = buffers.at_least(
        "prefill_paged_logits_ks",
        (q_capacity,),
        device=query.device,
        dtype=torch.int32,
    )
    ke = buffers.at_least(
        "prefill_paged_logits_ke",
        (q_capacity,),
        device=query.device,
        dtype=torch.int32,
    )
    k_scale = buffers.at_least(
        "prefill_paged_logits_k_scale",
        (num_prefill_reqs * max_regions,),
        device=query.device,
        dtype=torch.float32,
    )
    k_fp8 = buffers.at_least(
        "prefill_paged_logits_k_fp8",
        (num_prefill_reqs * max_regions, 256),
        device=query.device,
        dtype=torch.float8_e4m3fn,
    )
    logits = buffers.at_least(
        "sparse_logits_workspace_groups",
        (groups, tile_rows, max_regions),
        device=query.device,
        dtype=torch.float32,
    )
    batch_cu_meta = step_metadata.prefill_batch_cu_meta
    if batch_cu_meta is None:
        batch_cu_meta = step_metadata.prefill_batch_cu_meta = {}
    cu_meta = batch_cu_meta.get(tile_idx)
    if cu_meta is None:
        cu_q = torch.empty(
            (num_prefill_reqs + 1,),
            device=query.device,
            dtype=torch.int32,
        )
        cu_k = torch.empty(
            (num_prefill_reqs + 1,),
            device=query.device,
            dtype=torch.int32,
        )
        plan_k_lens = torch.zeros(
            (max(int(max_num_seqs), 1),),
            device=query.device,
            dtype=torch.int32,
        )
        _step5_prefill_batched_logits_cu_kernel[(1,)](
            tile_query_start_loc_view,
            tile_seq_lens_view,
            cu_q,
            cu_k,
            plan_k_lens,
            num_prefill_reqs,
            region_block_size,
            block_q,
            max_regions,
            num_warps=1,
        )
        batch_cu_meta[tile_idx] = (cu_q, cu_k, plan_k_lens)
    else:
        cu_q, cu_k, plan_k_lens = cu_meta
    plan = prefill_per_request_plan(
        attn_metadata,
        num_decode_reqs=num_decode_reqs,
        num_decode_tokens=num_decode_tokens,
        num_prefill_reqs=num_prefill_reqs,
        tile_start=tile_start,
        tile_rows=tile_rows,
        region_block_size=region_block_size,
        block_q=block_q,
        max_regions=max_regions,
    )
    if plan is None:
        # The flat slab scorer this branch used to fall back to went away
        # with the packed/scatter prefill path, so a missing CPU mirror is
        # now fatal rather than quietly downgraded.
        raise RuntimeError(
            "step5 prefill: no per-request plan for this tile "
            f"(tile_idx={tile_idx}, tile_rows={tile_rows}, "
            f"num_decode_reqs={num_decode_reqs}, "
            f"num_prefill_reqs={num_prefill_reqs}, "
            f"max_regions={max_regions}); the flat slab route is gone"
        )
    mean = summary_cache.mean_cache
    for group in range(groups):
        q_group = index_q[:, group : group + 1]
        w_group = weights[:, group : group + 1]
        _launch_prefill_batched_logits_pack(
            q_group,
            w_group,
            tile_query_start_loc_view,
            cu_q,
            cu_k,
            q_work,
            weights_work,
            ks,
            ke,
            num_reqs=num_prefill_reqs,
            tile_rows=tile_rows,
            max_regions=max_regions,
            row_bound=max_request_q_capacity,
        )
        prefill_paged_logits_per_request(
            q_work,
            weights_work,
            mean[:, :, :1],
            prefill_block_table,
            plan,
            out=logits[group],
            k_fp8=k_fp8,
            k_scale=k_scale,
            k_lens=plan_k_lens,
        )
    hist_cache = step_metadata.prefill_region_history_lengths
    if hist_cache is None:
        hist_cache = step_metadata.prefill_region_history_lengths = {}
    tile_hist = hist_cache.get(tile_idx)
    if tile_hist is None:
        tile_hist = torch.div(
            q_positions_view,
            region_block_size,
            rounding_mode="floor",
        )
        hist_cache[tile_idx] = tile_hist
    region_cu_cache = step_metadata.prefill_region_cu_seqlens
    if region_cu_cache is None:
        region_cu_cache = step_metadata.prefill_region_cu_seqlens = {}
    region_cu = region_cu_cache.get(tile_idx)
    if region_cu is None:
        region_cu = _cu_seqlens_from_request_indices(
            row_owners_view,
            int(kernel_block_table.shape[0]),
            tile_rows,
        )
        region_cu_cache[tile_idx] = region_cu
    g_ids = torch.arange(groups, device=query.device, dtype=torch.int32)
    # Group-major rows: request g*R+r owns the same token span as request r,
    # shifted by g * tile_rows.
    cu_rows = (g_ids[:, None] * int(tile_rows) + region_cu[None, :-1]).reshape(-1)
    cu_exp = torch.empty(
        groups * int(region_cu.shape[0] - 1) + 1,
        device=query.device,
        dtype=torch.int32,
    )
    cu_exp[:-1] = cu_rows
    # Not ``cu_exp[-1] = ...``: that is a 4-byte pageable H2D copy, and the
    # copy drains the stream (hundreds of ms of queued prefill). ``fill_``
    # passes the value as a kernel argument instead.
    cu_exp[-1:].fill_(groups * int(tile_rows))
    owners = row_owners_view[:tile_rows].to(dtype=torch.int32)
    req_exp, table_exp = prefill_group_request_rows(kernel_block_table, owners, groups)
    packed_regions, region_counts = prefill_sparse_meta(
        logits.reshape(groups * tile_rows, max_regions),
        q_positions_view.repeat(groups),
        table_exp,
        req_exp,
        topk=topk,
        region_size=region_block_size,
        regions_per_page=PAGE_SIZE // region_block_size,
        history_lengths=tile_hist.repeat(groups),
        cu_seqlens=cu_exp,
    )
    sparse_attention_prefill(
        query[tile_token_start : tile_token_start + tile_rows],
        key_cache,
        value_cache,
        packed_regions,
        region_counts,
        softmax_scale=float(scale),
        max_union_regions=actual_num_regions,
        request_start_loc=tile_query_start_loc_view,
        row_owners=row_owners_view,
        num_requests=num_prefill_reqs,
        out=output_view[tile_token_start : tile_token_start + tile_rows],
        fp8=fp8,
    )


def forward_prefill_tiles(
    buffers,
    kv_context,
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    output: torch.Tensor,
    summary_cache: Step5SparseSummaryCache,
    proxy_query: torch.Tensor,
    proxy_weights: torch.Tensor,
    attn_metadata: FlashAttentionMetadata,
    num_decode_reqs: int,
    num_decode_tokens: int,
    num_prefill_reqs: int,
    total_prefill_tokens: int,
    actual_num_regions: int,
    step_metadata: Step5DSAStepMetadata,
    layer: torch.nn.Module | None = None,
    fa_version,
    head_size,
    max_num_batched_tokens,
    max_num_seqs,
    num_heads,
    scale,
    sparse_region_block_size,
    sparse_topk,
) -> None:
    region_block_size = int(sparse_region_block_size)
    # Bind-time Q capacity is the scheduler step, not a 4K tile.
    # Runtime seq_lens/cu_seqlens still bound logits, top-k, and
    # attention payload work inside this declared chunk.
    max_regions = region_bucket(max(int(sparse_topk), actual_num_regions), sparse_topk)
    topk = topk_capacity(sparse_topk)
    # Once no request holds more regions than ``topk`` the selector keeps the
    # whole history, so scores cannot change the selection: pack the identity
    # selection instead of scoring, selecting and packing. ``actual_num_regions``
    # bounds every row's ``q_position // region_block_size``, so this gate is
    # exact for the whole step.
    skip_topk = (
        step5_envs.VLLM_METAX_STEP5_PREFILL_SKIP_TOPK and actual_num_regions <= topk
    )
    tile_capacity = min(
        total_prefill_tokens,
        int(max_num_batched_tokens),
    )
    # Keep the int32 starts/ends slice 16-byte aligned without a copy.
    tile_capacity = round_up(tile_capacity, 4)
    num_reqs = num_decode_reqs + num_prefill_reqs
    token_start = num_decode_tokens
    output_view = output.view(-1, num_heads, head_size)

    prefill_block_table = attn_metadata.block_table[num_decode_reqs:num_reqs]
    prepare_prefill_step_metadata(
        buffers=buffers,
        kv_cache=kv_cache,
        attn_metadata=attn_metadata,
        step_metadata=step_metadata,
        num_decode_reqs=num_decode_reqs,
        num_decode_tokens=num_decode_tokens,
        num_prefill_reqs=num_prefill_reqs,
        total_prefill_tokens=total_prefill_tokens,
        max_regions=max_regions,
        tile_capacity=tile_capacity,
        sparse_region_block_size=sparse_region_block_size,
    )
    kernel_block_table = step_metadata.prefill_kernel_block_table
    tile_query_start_loc = step_metadata.prefill_tile_query_start_loc
    tile_seq_lens = step_metadata.prefill_tile_seq_lens
    row_owners = step_metadata.prefill_row_owners
    history_lengths = step_metadata.prefill_history_lengths
    q_positions = step_metadata.prefill_q_positions
    assert (
        kernel_block_table is not None
        and tile_query_start_loc is not None
        and tile_seq_lens is not None
        and row_owners is not None
        and history_lengths is not None
        and q_positions is not None
    )
    for tile_idx in range(step_metadata.prefill_num_tiles):
        tile_start = tile_idx * tile_capacity
        tile_rows = min(tile_capacity, total_prefill_tokens - tile_start)
        tile_query_start_loc_view = tile_query_start_loc[tile_idx]
        tile_seq_lens_view = tile_seq_lens[tile_idx]
        row_owners_view = row_owners[tile_start : tile_start + tile_rows]
        history_lengths_view = history_lengths[tile_start : tile_start + tile_rows]
        q_positions_view = q_positions[tile_start : tile_start + tile_rows]
        # These tile buffers live in scratch shared by every DSA layer, but
        # _prepare_prefill_step_metadata only fills them on the first layer
        # of the step - the other ~91 layers just read them, so the window
        # between write and use spans the whole step.  A stray write into
        # that window used to turn tile_seq_lens into float32 bit patterns
        # (~1e9), which inflated cu_k by four orders of magnitude and sent
        # the paged-logits kernel through ~484k KV blocks, and also fed the
        # wrong query_position/history_count into the tile pack kernel (a
        # silent wrong-region bug, not just a slow one).  Recomputing from
        # the trusted sources right before use shrinks that window to zero;
        # the grid is only num_prefill_reqs so the cost is negligible.
        _step5_prefill_tile_request_meta_kernel[(num_prefill_reqs,)](
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            tile_query_start_loc_view,
            tile_seq_lens_view,
            row_owners_view,
            history_lengths_view,
            q_positions_view,
            num_prefill_reqs,
            num_decode_reqs,
            num_decode_tokens,
            tile_start,
            tile_rows,
            max_regions,
            REGION_BLOCK_SIZE=region_block_size,
            BLOCK=256,
            num_warps=4,
        )

        tile_token_start = token_start + tile_start
        tile_token_end = tile_token_start + tile_rows
        index_q = proxy_query[tile_token_start:tile_token_end]
        weights = proxy_weights[tile_token_start:tile_token_end]
        # FP8 KV cache: FA3 requires the query to share the cache dtype, so both
        # prefill routes need the layer's context. The multi-group route used to
        # go without one, leaving the query in the activation dtype and
        # tripping "query and key must have the same dtype" inside FA3.
        prefill_fp8 = kv_context(layer, num_prefill_reqs) if layer is not None else None
        if skip_topk:
            groups = int(index_q.shape[1])
            if groups > 1:
                request_rows, table_rows = prefill_group_request_rows(
                    kernel_block_table, row_owners_view, groups
                )
                q_position_rows = q_positions_view.repeat(groups)
            else:
                request_rows, table_rows = row_owners_view, kernel_block_table
                q_position_rows = q_positions_view
            packed_regions, region_counts = prefill_sparse_meta_all_regions(
                q_position_rows,
                table_rows,
                request_rows,
                topk=topk,
                region_size=region_block_size,
                regions_per_page=PAGE_SIZE // region_block_size,
            )
            sparse_attention_prefill(
                query[tile_token_start:tile_token_end],
                key_cache,
                value_cache,
                packed_regions,
                region_counts,
                softmax_scale=float(scale),
                max_union_regions=actual_num_regions,
                request_start_loc=tile_query_start_loc_view,
                row_owners=row_owners_view,
                num_requests=num_prefill_reqs,
                out=output_view[tile_token_start:tile_token_end],
                fa_version=fa_version,
                fp8=prefill_fp8,
            )
            continue
        if int(index_q.shape[1]) > 1:
            prefill_tile_multi_group(
                buffers=buffers,
                index_q=index_q,
                weights=weights,
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                output_view=output_view,
                summary_cache=summary_cache,
                prefill_block_table=prefill_block_table,
                kernel_block_table=kernel_block_table,
                tile_query_start_loc_view=tile_query_start_loc_view,
                tile_seq_lens_view=tile_seq_lens_view,
                row_owners_view=row_owners_view,
                q_positions_view=q_positions_view,
                attn_metadata=attn_metadata,
                step_metadata=step_metadata,
                tile_idx=tile_idx,
                tile_rows=tile_rows,
                tile_token_start=tile_token_start,
                num_prefill_reqs=num_prefill_reqs,
                num_decode_reqs=num_decode_reqs,
                num_decode_tokens=num_decode_tokens,
                tile_start=tile_start,
                max_regions=max_regions,
                topk=topk,
                region_block_size=region_block_size,
                actual_num_regions=actual_num_regions,
                max_num_seqs=max_num_seqs,
                scale=scale,
                fp8=prefill_fp8,
            )
            continue
        logits = buffers.at_least(
            "sparse_logits_workspace",
            (tile_rows, max_regions),
            device=query.device,
            dtype=torch.float32,
        )
        with torch.profiler.record_function("step5_dsa.prefill_mixed.mean_logits"):
            q_heads_per_kv = int(index_q.shape[2])
            block_q = 128 // q_heads_per_kv
            q_capacity = prefill_paged_logits_q_capacity(
                tile_rows=tile_rows,
                num_prefill_reqs=num_prefill_reqs,
                block_q=block_q,
            )
            max_request_q_capacity = round_up(tile_rows, block_q)
            q_work = buffers.at_least(
                "prefill_paged_logits_q_work",
                (q_capacity, 1, q_heads_per_kv, 256),
                device=query.device,
                dtype=torch.float8_e4m3fn,
            )
            weights_work = buffers.at_least(
                "prefill_paged_logits_weights_work",
                (q_capacity, 1, q_heads_per_kv),
                device=query.device,
                dtype=torch.float32,
            )
            ks = buffers.at_least(
                "prefill_paged_logits_ks",
                (q_capacity,),
                device=query.device,
                dtype=torch.int32,
            )
            ke = buffers.at_least(
                "prefill_paged_logits_ke",
                (q_capacity,),
                device=query.device,
                dtype=torch.int32,
            )
            k_scale = buffers.at_least(
                "prefill_paged_logits_k_scale",
                (num_prefill_reqs * max_regions,),
                device=query.device,
                dtype=torch.float32,
            )
            k_fp8 = buffers.at_least(
                "prefill_paged_logits_k_fp8",
                (num_prefill_reqs * max_regions, 256),
                device=query.device,
                dtype=torch.float8_e4m3fn,
            )
            # cu_q/cu_k/plan_k_lens depend only on the tile's step-cached
            # query/seq starts -- identical for every DSA layer of a tile.
            # Own them per tile so layers 2..N skip the (1,) cu kernel.
            # One int32 per scheduler request. The cu kernel fills the
            # live prefix; the ceiling is the scheduler's, not the tile's.
            batch_cu_meta = step_metadata.prefill_batch_cu_meta
            if batch_cu_meta is None:
                batch_cu_meta = step_metadata.prefill_batch_cu_meta = {}
            cu_meta = batch_cu_meta.get(tile_idx)
            if cu_meta is None:
                cu_q = torch.empty(
                    (num_prefill_reqs + 1,),
                    device=query.device,
                    dtype=torch.int32,
                )
                cu_k = torch.empty(
                    (num_prefill_reqs + 1,),
                    device=query.device,
                    dtype=torch.int32,
                )
                plan_k_lens = torch.zeros(
                    (max(int(max_num_seqs), 1),),
                    device=query.device,
                    dtype=torch.int32,
                )
                _step5_prefill_batched_logits_cu_kernel[(1,)](
                    tile_query_start_loc_view,
                    tile_seq_lens_view,
                    cu_q,
                    cu_k,
                    plan_k_lens,
                    num_prefill_reqs,
                    region_block_size,
                    block_q,
                    max_regions,
                    num_warps=1,
                )
                batch_cu_meta[tile_idx] = (cu_q, cu_k, plan_k_lens)
            else:
                cu_q, cu_k, plan_k_lens = cu_meta
            _launch_prefill_batched_logits_pack(
                index_q,
                weights,
                tile_query_start_loc_view,
                cu_q,
                cu_k,
                q_work,
                weights_work,
                ks,
                ke,
                num_reqs=num_prefill_reqs,
                tile_rows=tile_rows,
                max_regions=max_regions,
                row_bound=max_request_q_capacity,
            )
            # Scoring is always per request: a step whose CPU query/sequence
            # metadata is missing is an engine bug, not a fallback.
            plan = prefill_per_request_plan(
                attn_metadata,
                num_decode_reqs=num_decode_reqs,
                num_decode_tokens=num_decode_tokens,
                num_prefill_reqs=num_prefill_reqs,
                tile_start=tile_start,
                tile_rows=tile_rows,
                region_block_size=region_block_size,
                block_q=block_q,
                max_regions=max_regions,
            )
            if plan is None:
                raise RuntimeError(
                    "step5 prefill: no per-request plan for this tile "
                    f"(tile_rows={tile_rows}, num_prefill_reqs={num_prefill_reqs}, "
                    f"max_regions={max_regions}); the flat slab route is gone"
                )
            prefill_paged_logits_per_request(
                q_work,
                weights_work,
                summary_cache.mean_cache,
                prefill_block_table,
                plan,
                out=logits,
                k_fp8=k_fp8,
                k_scale=k_scale,
                k_lens=plan_k_lens,
            )

        with torch.profiler.record_function("step5_dsa.prefill_mixed.topk"):
            # region cu / history_lengths depend only on step-cached
            # q_positions and row_owners: identical for every DSA layer
            # of a tile, so build each once per tile.  NOTE: history
            # must stay the UNclamped div -- the step buffer holds
            # min(region, max_regions), a different value.
            hist_cache = step_metadata.prefill_region_history_lengths
            if hist_cache is None:
                hist_cache = step_metadata.prefill_region_history_lengths = {}
            tile_hist = hist_cache.get(tile_idx)
            if tile_hist is None:
                tile_hist = torch.div(
                    q_positions_view,
                    region_block_size,
                    rounding_mode="floor",
                )
                hist_cache[tile_idx] = tile_hist
            region_cu_cache = step_metadata.prefill_region_cu_seqlens
            if region_cu_cache is None:
                region_cu_cache = step_metadata.prefill_region_cu_seqlens = {}
            region_cu = region_cu_cache.get(tile_idx)
            triton_topk = step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND == "triton"
            needs_region_cu = not triton_topk or (
                step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_TIES == "deep_gemm"
            )
            if region_cu is None and needs_region_cu:
                region_cu = _cu_seqlens_from_request_indices(
                    row_owners_view,
                    int(kernel_block_table.shape[0]),
                    tile_rows,
                )
                region_cu_cache[tile_idx] = region_cu
            topk_workspace = None
            if triton_topk:
                capacity = prefill_topk_candidate_capacity(topk)
                topk_workspace = (
                    buffers.at_least(
                        "prefill_topk_stats",
                        (tile_rows, 8),
                        device=query.device,
                        dtype=torch.int32,
                    ),
                    buffers.at_least(
                        "prefill_topk_candidates",
                        (tile_rows, 2 * capacity),
                        device=query.device,
                        dtype=torch.int32,
                    ),
                )
            direct_history = (
                prefill_fp8 is not None
                and key_cache.shape[2] == 1
                and tile_rows > 1
                and topk > 0
                and (topk & (topk - 1)) == 0
                and topk <= 1024
                and kernel_block_table.is_contiguous()
                and step5_envs.VLLM_METAX_STEP5_FUSED_REGION_TABLE
                and not triton_topk
                and step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_TIES == "logical_id"
            )
            if direct_history:
                history = region_topk_pack(
                    logits,
                    tile_hist,
                    q_positions_view,
                    kernel_block_table,
                    row_owners_view,
                    topk=topk,
                    cu_seqlens=region_cu,
                )
            else:
                packed_regions, region_counts = prefill_sparse_meta(
                    logits,
                    q_positions_view,
                    kernel_block_table,
                    row_owners_view,
                    topk=topk,
                    region_size=region_block_size,
                    regions_per_page=PAGE_SIZE // region_block_size,
                    history_lengths=tile_hist,
                    cu_seqlens=region_cu,
                    workspace=topk_workspace,
                )

        with torch.profiler.record_function("step5_dsa.prefill_mixed.attn"):
            if direct_history:
                assert prefill_fp8 is not None
                prefill_from_history(
                    query[tile_token_start:tile_token_end],
                    key_cache,
                    value_cache,
                    history,
                    q_positions_view,
                    kernel_block_table,
                    row_owners_view,
                    softmax_scale=float(scale),
                    region_size=region_block_size,
                    out=output_view[tile_token_start:tile_token_end],
                    fp8=prefill_fp8,
                )
                continue
            # Production path: chunked per-query pack, then tiled causal
            # FA when Q >= 128 (SWA grid). The old grouped-union route
            # (build_prefill_union_work_queue + sparse_attention_prefill_union)
            # shared KV across nearby queries but its PyTorch builder was
            # a host loop with .item() syncs and was too slow; it and its
            # scratch have been removed.
            sparse_attention_prefill(
                query[tile_token_start:tile_token_end],
                key_cache,
                value_cache,
                packed_regions[:tile_rows],
                region_counts[:tile_rows],
                softmax_scale=float(scale),
                # Every request is bounded by the step's logical region
                # count. The kernel builds an independent union/cu_k per
                # request, so no compact count crosses back to the host.
                max_union_regions=actual_num_regions,
                request_start_loc=tile_query_start_loc_view,
                row_owners=row_owners_view,
                num_requests=num_prefill_reqs,
                out=output_view[tile_token_start:tile_token_end],
                fa_version=fa_version,
                fp8=prefill_fp8,
            )
