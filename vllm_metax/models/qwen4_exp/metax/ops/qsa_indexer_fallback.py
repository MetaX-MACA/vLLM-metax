# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Memory-bounded QSA index-selection fallback for MACA devices."""

from __future__ import annotations

import math
import os

import torch
from vllm.triton_utils import tl, triton

_USE_OPTIMIZED = bool(int(os.getenv("VLLM_METAX_QSA_OPTIMIZED", "1")))
_USE_TRITON_TOPK = bool(int(os.getenv("VLLM_METAX_QSA_TRITON_TOPK", "1")))
_USE_SCORE_EARLY_EXIT = bool(int(os.getenv("VLLM_METAX_QSA_SCORE_EARLY_EXIT", "1")))

# Enable MMA scoring for eligible BF16 query rows.
_USE_MMA_SCORE = bool(int(os.getenv("VLLM_METAX_QSA_MMA_SCORE", "1")))
# Single-request lean kernel: each program's dot is (BLOCK_M, HEAD_DIM) x
# (HEAD_DIM, BLOCK_N), so (64, 64, 4 warps) keeps the MMA tile well sized on the
# 16x16x16 atom and measured best on C600-UL (within ~2% of the sweep optimum).
_MMA_BLOCK_M = 64
_MMA_BLOCK_N = 64
_MMA_NUM_WARPS = 4
# Contiguous multi-request variant: it folds every head into the MMA M axis, so
# the dot M dimension is NUM_HEADS * BLOCK_M. Reusing the single-request
# BLOCK_M=64 pushes that to 256 rows (NUM_HEADS=4), which overflows the shared
# memory / register budget and starves occupancy. A C600-UL sweep of
# (BLOCK_M, BLOCK_N, num_warps) showed BLOCK_M=16 (dot M=64) is ~4.4x faster on
# multi-request prefill than 64/64/4, so the two kernels keep separate params.
_MMA_CONTIG_BLOCK_M = 16
_MMA_CONTIG_BLOCK_N = 64
_MMA_CONTIG_NUM_WARPS = 4


@triton.jit
def _qsa_index_score_kernel(
    q_ptr,
    k_ptr,
    table_ptr,
    req_ptr,
    visible_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_table_req,
    stride_logits_row,
    num_columns,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EARLY_EXIT: tl.constexpr,
):
    """MACA-friendly QSA score kernel which avoids a narrow-N MMA."""
    row = tl.program_id(0)
    tile_start = tl.program_id(1) * BLOCK_N
    cols = tile_start + tl.arange(0, BLOCK_N)
    req = tl.load(req_ptr + row)
    visible = tl.load(visible_ptr + row)
    if EARLY_EXIT:
        # A tile fully beyond the visible prefix only emits -inf stores;
        # skip its page-table and K loads and the per-head dot loop.
        # (Same shortcut as the fused ops/qsa_indexer.py kernel.)
        if tile_start >= visible:
            neg_inf = tl.full((BLOCK_N,), -float("inf"), tl.float32)
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                neg_inf,
                cols < num_columns,
            )
            return
    dims = tl.arange(0, BLOCK_D)
    valid_col = (cols < num_columns) & (cols < visible)
    logical_page = tl.minimum(cols // PAGE_SIZE, TABLE_WIDTH - 1)
    page_offset = cols % PAGE_SIZE
    physical_page = tl.load(
        table_ptr + req * stride_table_req + logical_page,
        mask=valid_col,
        other=0,
    ).to(tl.int64)
    valid_col &= (physical_page >= 0) & (physical_page < CACHE_PAGES)
    keys = tl.load(
        k_ptr
        + physical_page[:, None] * stride_k_block
        + page_offset[:, None] * stride_k_token
        + dims[None, :],
        mask=valid_col[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    score = tl.zeros((BLOCK_N,), tl.float32)
    for head in range(NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(keys * query[None, :], axis=1)
        score += tl.maximum(dot, 0.0)
    score *= 1.0 / (HEAD_DIM**0.5)
    tl.store(
        logits_ptr + row * stride_logits_row + cols,
        tl.where(valid_col, score, -float("inf")),
        cols < num_columns,
    )


@triton.jit
def _qsa_index_score_kernel_mma(
    q_ptr,
    k_ptr,
    table_ptr,
    req_ptr,
    visible_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    num_columns,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-request MMA (tl.dot) score kernel: gather one K tile, reuse it.

    The dedicated fast path for a single-request batch (``page_table.shape[0]
    == 1``). Loads one (BLOCK_N, HEAD_DIM) K tile per program, then scores it
    against BLOCK_M query rows for every head via ``tl.dot`` accumulated in a
    static head loop. Keeping the request handling out of the kernel (there is
    only one request) lets the compiler pipeline the K gather against the head
    loop and avoids the reshape/sum-across-heads reduction that the contiguous
    multi-request variant needs, which is measurably faster on single-request
    prefill. The hardware MMA amortises the K gather across BLOCK_M rows,
    breaking the L2/DRAM bandwidth wall of the scalar variant.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < num_rows
    req = tl.load(req_ptr + pid_m * BLOCK_M)
    visible = tl.load(visible_ptr + rows, mask=row_ok, other=0)
    logical_page = tl.minimum(cols // PAGE_SIZE, TABLE_WIDTH - 1)
    page_offset = cols % PAGE_SIZE
    valid_col = cols < num_columns
    phys = tl.load(
        table_ptr + req * stride_table_req + logical_page,
        mask=valid_col,
        other=0,
    ).to(tl.int64)
    valid_col &= (phys >= 0) & (phys < CACHE_PAGES)
    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM
    # Keys tile: (BLOCK_N, BLOCK_D) bf16, loaded once and reused across rows.
    keys = tl.load(
        k_ptr
        + phys[:, None] * stride_k_block
        + page_offset[:, None] * stride_k_token
        + dims[None, :],
        mask=valid_col[:, None] & d_ok[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    keys_T = tl.trans(keys)  # (BLOCK_D, BLOCK_N)
    score = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for head in range(NUM_HEADS):
        query = tl.load(
            q_ptr + rows[:, None] * stride_q_row + head * stride_q_head + dims[None, :],
            mask=row_ok[:, None] & d_ok[None, :],
            other=0.0,
        )
        # MMA: (BLOCK_M, BLOCK_D) x (BLOCK_D, BLOCK_N) -> (BLOCK_M, BLOCK_N)
        dot = tl.dot(query, keys_T)
        score += tl.maximum(dot, 0.0)
    score *= 1.0 / (HEAD_DIM**0.5)
    keep = valid_col[None, :] & (cols[None, :] < visible[:, None])
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        tl.where(keep, score, -float("inf")),
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


@triton.jit
def _qsa_index_score_kernel_mma_segmented(
    q_ptr,
    k_ptr,
    table_ptr,
    req_ptr,
    visible_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    num_columns,
    segmap_ptr,
    segend_ptr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SEG_TILES: tl.constexpr,
):
    """Lean MMA score kernel for batches tiled along request boundaries.

    Same per-tile body as ``_qsa_index_score_kernel_mma`` -- one gathered
    ``(BLOCK_N, HEAD_DIM)`` K tile reused for ``BLOCK_M`` query rows over a
    static head loop -- but the row tiling no longer starts at row 0 of the
    batch. ``segmap_ptr``/``segend_ptr`` describe the segments: segment
    ``seg = pid_t // SEG_TILES`` spans the half-open chunk-local row interval
    ``[segmap_ptr[seg], segend_ptr[seg])`` and the tile covers ``BLOCK_M`` rows
    from its start. Both are compact, one entry per request; ``SEG_TILES`` only
    splits the flat tile id into (segment, tile within segment). Because a
    segment is a single request, every row of a tile shares one page table, so
    ``req`` can still be a scalar.

    The segment end is what makes that true: segments shorter than ``BLOCK_M``
    (many short requests) would otherwise let a tile starting at one request
    spill onto the next one's rows. Truncating at ``segend`` leaves those rows
    to their own segment, and an empty tile -- one whose whole ``BLOCK_M`` lies
    past its segment, which happens because every segment is given the same
    ``SEG_TILES`` -- exits before loading anything.

    That property is what keeps the head loop *static*. Wrapping it in a
    runtime request loop would make both ``tl.dot`` operands loop-variant
    (keys *and* query), which ``pipeline-maca`` cannot lower -- the reason the
    fold-heads variant exists at all. Cutting tiles at the request boundaries
    removes the loop instead of hoisting the query operand out of it, so a
    multi-request batch pays neither the ``(NUM_HEADS, BLOCK_M, BLOCK_N)``
    reshape/sum reduction nor the re-read of the accumulator.

    ``SEG_TILES`` is ``ceil(longest segment / BLOCK_M)``, so a short segment
    contributes tiles that start past its end; the ``row_ok`` mask is empty for
    them and they return without touching memory. The last tile of a segment is
    partially filled whenever its length is not a multiple of ``BLOCK_M``, which
    the same mask handles.
    """
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    seg = pid_t // SEG_TILES
    first = tl.load(segmap_ptr + seg)
    rows = first + (pid_t % SEG_TILES) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # Truncate at the segment end, then drop tiles that lie wholly outside it.
    row_ok = rows < tl.load(segend_ptr + seg)
    if tl.max(row_ok.to(tl.int32)) == 0:
        return
    # Scalar request id: valid only because the tile cannot straddle a segment.
    req = tl.load(req_ptr + tl.minimum(first, num_rows - 1))
    visible = tl.load(visible_ptr + rows, mask=row_ok, other=0)
    logical_page = tl.minimum(cols // PAGE_SIZE, TABLE_WIDTH - 1)
    page_offset = cols % PAGE_SIZE
    valid_col = cols < num_columns
    phys = tl.load(
        table_ptr + req * stride_table_req + logical_page,
        mask=valid_col,
        other=0,
    ).to(tl.int64)
    valid_col &= (phys >= 0) & (phys < CACHE_PAGES)
    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM
    # Keys tile: (BLOCK_N, BLOCK_D) bf16, loaded once and reused across rows.
    keys = tl.load(
        k_ptr
        + phys[:, None] * stride_k_block
        + page_offset[:, None] * stride_k_token
        + dims[None, :],
        mask=valid_col[:, None] & d_ok[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    keys_T = tl.trans(keys)  # (BLOCK_D, BLOCK_N)
    score = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for head in range(NUM_HEADS):
        query = tl.load(
            q_ptr + rows[:, None] * stride_q_row + head * stride_q_head + dims[None, :],
            mask=row_ok[:, None] & d_ok[None, :],
            other=0.0,
        )
        # MMA: (BLOCK_M, BLOCK_D) x (BLOCK_D, BLOCK_N) -> (BLOCK_M, BLOCK_N)
        dot = tl.dot(query, keys_T)
        score += tl.maximum(dot, 0.0)
    score *= 1.0 / (HEAD_DIM**0.5)
    keep = valid_col[None, :] & (cols[None, :] < visible[:, None])
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        tl.where(keep, score, -float("inf")),
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


@triton.jit
def _qsa_index_score_kernel_mma_contig(
    q_ptr,
    k_ptr,
    table_ptr,
    req_ptr,
    visible_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    num_columns,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CACHE_PAGES: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """MMA (tl.dot) based multi-row score kernel for contiguous batches.

    Loads one (BLOCK_N, HEAD_DIM) K tile and scores it against BLOCK_M query
    rows at once via ``tl.dot(query, keys_T)``. Because the hardware MMA unit
    performs the head_dim contraction, the K gather cost is amortised across
    BLOCK_M rows instead of re-issued per row, which breaks the L2/DRAM
    bandwidth wall that dominates the scalar variant on prefill shapes.

    Layout contract: rows are laid out contiguously by request, i.e. ``req_ptr``
    is non-decreasing (this is what ``bucketize`` / ``repeat_interleave`` produce
    in the production prefill/decode selectors, and what ``_select_blocks``
    gates on). In that layout a BLOCK_M tile covers a contiguous id range
    ``[req_first, req_last]``; the loop gathers one shared K tile per request and
    applies it with MMA to the tile rows, keeping only the rows whose ``req_ptr``
    equals that request. When a tile lies fully inside a single request
    (``req_first == req_last``) the loop collapses to one pass, reproducing the
    single-request fast path. Tiles that straddle a request boundary pay a few
    extra passes, which is rare for long-context prefill where a request spans
    many BLOCK_M tiles.

    All heads are folded into the MMA M axis (``NUM_HEADS * BLOCK_M`` rows) and
    loaded once, before the request loop, so the only loop-variant operand of
    ``tl.dot`` inside the runtime request loop is the gathered K tile. MACA's
    ``pipeline-maca`` pass fails to lower a ``tl.dot`` whose two operands are
    *both* reloaded inside a dynamic loop, which the natural head-outer/request
    -inner nesting would produce; folding heads sidesteps it while still
    gathering each request's K tile exactly once. The per-head ReLU is applied on
    the folded ``(NUM_HEADS, BLOCK_M, BLOCK_N)`` tile, then summed over heads.

    ``EARLY_EXIT`` semantics from the scalar kernel are intentionally not
    replicated: with the tile shape (BLOCK_M=64, BLOCK_N=64) most tail work
    is on the padded store axis, not the dot loop, so the shortcut no longer
    pays for the extra branching.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < num_rows
    reqs = tl.load(req_ptr + rows, mask=row_ok, other=0).to(tl.int32)
    req_first = tl.load(req_ptr + pid_m * BLOCK_M).to(tl.int32)
    last_row = tl.minimum(pid_m * BLOCK_M + BLOCK_M, num_rows) - 1
    req_last = tl.load(req_ptr + last_row).to(tl.int32)
    visible = tl.load(visible_ptr + rows, mask=row_ok, other=0)
    logical_page = tl.minimum(cols // PAGE_SIZE, TABLE_WIDTH - 1)
    page_offset = cols % PAGE_SIZE
    col_in_range = cols < num_columns
    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM
    col_lt_vis = cols[None, :] < visible[:, None]
    # Fold every head of the tile into the dot M axis: row hr of ``qall`` is
    # (head=hr // BLOCK_M, tile_row=hr % BLOCK_M), so one MMA below scores all
    # heads of all rows against a single gathered K tile.
    hr = tl.arange(0, NUM_HEADS * BLOCK_M)
    head_idx = hr // BLOCK_M
    tile_row = pid_m * BLOCK_M + hr % BLOCK_M
    qall = tl.load(
        q_ptr
        + tile_row[:, None] * stride_q_row
        + head_idx[:, None] * stride_q_head
        + dims[None, :],
        mask=(tile_row < num_rows)[:, None] & d_ok[None, :],
        other=0.0,
    )
    score = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    valid = tl.zeros((BLOCK_M, BLOCK_N), tl.int1)
    # One shared K tile per request in the tile's (contiguous) id range; the
    # per-row ``reqs`` mask keeps only the rows that own the gathered keys.
    # num_stages=1 keeps the MACA software-pipeliner out of this runtime-bounded
    # loop: tl.dot cannot be lowered when the pass wraps a dynamic scf.for.
    for rq in tl.range(req_first, req_last + 1, num_stages=1):
        phys = tl.load(
            table_ptr + rq * stride_table_req + logical_page,
            mask=col_in_range,
            other=0,
        ).to(tl.int64)
        col_ok = col_in_range & (phys >= 0) & (phys < CACHE_PAGES)
        # Keys tile: (BLOCK_N, BLOCK_D) bf16, gathered once per request and
        # reused across every head and row of this request in the tile.
        keys = tl.load(
            k_ptr
            + phys[:, None] * stride_k_block
            + page_offset[:, None] * stride_k_token
            + dims[None, :],
            mask=col_ok[:, None] & d_ok[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        keys_T = tl.trans(keys)  # (BLOCK_D, BLOCK_N)
        # MMA: (NUM_HEADS*BLOCK_M, BLOCK_D) x (BLOCK_D, BLOCK_N) -> all heads.
        big = tl.maximum(tl.dot(qall, keys_T), 0.0)
        contrib = tl.sum(tl.reshape(big, (NUM_HEADS, BLOCK_M, BLOCK_N)), axis=0)
        match = reqs == rq
        score += tl.where(match[:, None], contrib, 0.0)
        valid |= match[:, None] & col_ok[None, :]
    score *= 1.0 / (HEAD_DIM**0.5)
    keep = valid & col_lt_vis
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        tl.where(keep, score, -float("inf")),
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


@triton.jit
def _store_topk_indices(
    indices,
    values,
    output,
    stride_in,
    stride_out_row,
    stride_out_col,
    WIDTH: tl.constexpr,
    SELECTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    active = col < SELECTED
    index = tl.load(indices + row * stride_in + col, active, other=-1)
    score = tl.load(values + row * stride_in + col, active, other=-float("inf"))
    # Invalid/missing selections are sentinels, never future cache positions.
    index = tl.where(active & (score != -float("inf")), index, -1)
    tl.store(output + row * stride_out_row + col * stride_out_col, index, col < WIDTH)


@triton.jit
def _qsa_key32(score):
    """Order-preserving fp32 -> signed int32 key (ascending float order).

    Positive floats (bit31 clear) keep their bits; negative floats xor with
    0x7FFFFFFF, which flips the magnitude bits and leaves bit31 set, so all
    negative floats map below all positive ones while keeping their order.
    Compared as plain int32, so no 64-bit integer ops are needed.
    """
    b = score.to(tl.int32, bitcast=True)
    return tl.where(b >= 0, b, b ^ 2147483647)


@triton.jit
def _qsa_persistent_topk_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    SELECTED: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Fused persistent top-k over the visible prefix of each logits row.

    Replaces the ``torch.topk`` + ``_store_topk_indices`` chain, whose MACA
    ATen mbtopk implementation costs ~295us/call at [96, 5600] / k=512
    (~14 kernels including two ~68us workspace memsets and a sorted=True
    radix sort). One program owns one row and makes a single sweep:

    1. A 32-step binary search over the order-preserving int32 key of the
       fp32 scores locates the k-th largest key. When the visible prefix
       fits in one tile (the common decode case) the keys are loaded once
       and stay in registers across the search; wider rows re-read tiles
       from L2. Only the ``visible`` leading columns are scanned.
    2. One deterministic compaction pass (``tl.cumsum`` in column order)
       writes the selected block indices directly to ``out_ptr``. Every
       score strictly above the k-th key is kept; threshold ties are
       admitted in column order only until the k slots fill, so a large
       score at a late column is never displaced by a tie at an early one.

    The -1 sentinel contract of ``_store_topk_indices`` is preserved:
    holes (invalid pages, scored -inf) that only win slots when fewer
    than k finite scores exist are stored as -1, and trailing unfilled
    slots are -1. The grid is static per capture shape (no host sync,
    no dynamic allocation), so the launch is CUDA-graph safe.
    """
    row = tl.program_id(0)
    visible = tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns)
    k = tl.minimum(SELECTED, visible)

    # Overflow-safe upper midpoint: ceil((lo + hi) / 2) evaluated as
    # (lo & hi) + ((lo ^ hi) >> 1) + ((lo ^ hi) & 1), valid for the full
    # signed int32 domain including negatives. (A three-mid variant halves
    # the rounds but measures slower: every tl.sum reduction serializes on
    # the barrier, so fewer reductions win over fewer dependent steps.)
    if visible <= BLOCK_W:
        cols = tl.arange(0, BLOCK_W)
        live = cols < visible
        score = tl.load(
            logits_ptr + row * stride_logits_row + cols,
            mask=live,
            other=-float("inf"),
        )
        key = _qsa_key32(score)
        lo = -2147483647 - 1
        hi = 2147483647
        for _ in range(32):
            mid = (lo & hi) + ((lo ^ hi) >> 1) + ((lo ^ hi) & 1)
            cnt = tl.sum((live & (key >= mid)).to(tl.int32))
            take = cnt >= k
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        # Compaction: every candidate strictly above the k-th key is kept,
        # and only enough threshold ties to fill the remaining k - n_gt
        # slots are admitted, in column order. Truncating all candidates
        # by column order alone could drop a larger score at a late column
        # in favour of a threshold tie at an early one.
        gt = live & (key > lo)
        eq = live & (key == lo)
        n_gt = tl.sum(gt.to(tl.int32))
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
        keep = gt | (eq & (eq_rank < k - n_gt))
        pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        selected = tl.where(score > -float("inf"), cols, -1)
        tl.store(
            out_ptr + row * stride_out_row + pos * stride_out_col,
            selected,
            mask=keep,
        )
        base = tl.sum(keep.to(tl.int32))
    else:
        lo = -2147483647 - 1
        hi = 2147483647
        for _ in range(32):
            mid = (lo & hi) + ((lo ^ hi) >> 1) + ((lo ^ hi) & 1)
            cnt = 0
            for tile in range(0, visible, BLOCK_W):
                cols = tile + tl.arange(0, BLOCK_W)
                live = cols < visible
                score = tl.load(
                    logits_ptr + row * stride_logits_row + cols,
                    mask=live,
                    other=-float("inf"),
                )
                key = _qsa_key32(score)
                cnt += tl.sum((live & (key >= mid)).to(tl.int32))
            take = cnt >= k
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)

        # Same tie rule as the fast path, but the candidates are spread
        # over tiles: first count strictly-above and tied candidates, then
        # admit ties by their global column-order rank until k slots fill.
        n_gt = 0
        n_eq = 0
        for tile in range(0, visible, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            live = cols < visible
            score = tl.load(
                logits_ptr + row * stride_logits_row + cols,
                mask=live,
                other=-float("inf"),
            )
            key = _qsa_key32(score)
            n_gt += tl.sum((live & (key > lo)).to(tl.int32))
            n_eq += tl.sum((live & (key == lo)).to(tl.int32))
        admit = k - n_gt

        base = 0
        eq_base = 0
        for tile in range(0, visible, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            live = cols < visible
            score = tl.load(
                logits_ptr + row * stride_logits_row + cols,
                mask=live,
                other=-float("inf"),
            )
            key = _qsa_key32(score)
            gt = live & (key > lo)
            eq = live & (key == lo)
            eq_rank = eq_base + tl.cumsum(eq.to(tl.int32), axis=0) - 1
            keep = gt | (eq & (eq_rank < admit))
            pos = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            # Holes score -inf and never hold a real cache position.
            selected = tl.where(score > -float("inf"), cols, -1)
            tl.store(
                out_ptr + row * stride_out_row + pos * stride_out_col,
                selected,
                mask=keep,
            )
            base += tl.sum(keep.to(tl.int32))
            eq_base += tl.sum(eq.to(tl.int32))

    # Trailing unfilled slots keep the -1 sentinel, as _store_topk_indices.
    tail = tl.arange(0, WIDTH_P2)
    neg = tl.full((WIDTH_P2,), -1, tl.int32)
    tl.store(
        out_ptr + row * stride_out_row + tail * stride_out_col,
        neg,
        mask=(tail >= base) & (tail < WIDTH),
    )


def _select_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    *,
    workspace_bytes: int = 128 * 1024 * 1024,
    max_columns: int | None = None,
    contiguous_rows: bool = False,
    max_query_len: int | None = None,
) -> None:
    """Select QSA blocks using bounded, device-only PyTorch operations."""
    rows = q.shape[0]
    columns = page_table.shape[1] * k_cache.shape[1]
    if max_columns is not None:
        columns = min(columns, max_columns)
    width = block_indices.shape[1]
    if rows == 0 or width == 0:
        return
    if columns == 0:
        block_indices.fill_(-1)
        return

    # The Triton kernel reads paged keys directly and only materializes logits.
    # Chunk logits to a fixed budget; there is no gathered K tensor.
    bytes_per_row = max(columns * 4, 1)
    rows_per_chunk = max(1, min(rows, workspace_bytes // bytes_per_row))
    # The MMA score kernel amortises one K tile across BLOCK_M rows of the same
    # request. This holds exactly for a single-request batch (page_table has one
    # row, so every row trivially belongs to it) and, more generally, whenever
    # ``token_to_req`` is laid out contiguously by request (non-decreasing, as
    # produced by the prefill ``bucketize``) -- either by cutting the tiles at
    # the request boundaries (segmented, see below) or, in the legacy kernel,
    # by walking the small request range a tile straddles and keeping only each
    # row's own request. Ragged / interleaved batches
    # (``contiguous_rows=False`` with several requests) stay on the scalar
    # kernel. A full BLOCK_M of rows is required before tiling pays off: below
    # it (decode, one/few rows per request) the shared-K reuse never kicks in
    # and the extra tiling work only adds overhead, so those batches keep the
    # scalar path.
    single_request = page_table.shape[0] == 1
    # The lean and fold-heads kernels want different tile shapes (see the
    # constant comments above): pick the matching (BLOCK_M, BLOCK_N, warps).
    if single_request:
        mma_block_m, mma_block_n, mma_warps = (
            _MMA_BLOCK_M,
            _MMA_BLOCK_N,
            _MMA_NUM_WARPS,
        )
    else:
        mma_block_m, mma_block_n, mma_warps = (
            _MMA_CONTIG_BLOCK_M,
            _MMA_CONTIG_BLOCK_N,
            _MMA_CONTIG_NUM_WARPS,
        )
    use_mma = (
        _USE_MMA_SCORE
        and q.dtype == k_cache.dtype == torch.bfloat16
        and mma_block_n <= columns
        and rows_per_chunk >= mma_block_m
        and (single_request or contiguous_rows)
    )
    # Request-boundary segmented tiling: cutting the row tiles at every request
    # start (and truncating them at the request end) means no tile can straddle
    # two requests, so even a multi-request batch runs through the lean
    # structure -- static head loop, one scalar page table per tile, no
    # fold-heads reshape/sum over the accumulator. That removes the measured
    # 1.22~1.39x fold-heads penalty from multi-request prefill. Two host-known
    # inputs are required: ``contiguous_rows`` (the layout that makes a
    # request's rows one interval) and ``max_query_len``, which bounds how many
    # tiles the longest segment needs. Ragged or interleaved batches cannot be
    # segmented, and a batch with far more segments than tiles (heavily skewed
    # lengths) would launch mostly empty programs, so both stay on the legacy
    # kernels.
    num_segments = page_table.shape[0]
    seg_tiles = max(1, -(-(max_query_len or 0) // _MMA_BLOCK_M))
    segmented = (
        use_mma
        and contiguous_rows
        and not single_request
        and max_query_len is not None
        # Uniform SEG_TILES tiles per segment: short segments contribute empty
        # programs that return after one masked load. Only worth it while that
        # padding stays small compared to the tiles the batch really needs.
        and seg_tiles * num_segments <= 4 * triton.cdiv(rows, _MMA_BLOCK_M)
    )
    if segmented:
        mma_block_m, mma_block_n, mma_warps = (
            _MMA_BLOCK_M,
            _MMA_BLOCK_N,
            _MMA_NUM_WARPS,
        )
        mma_kernel = _qsa_index_score_kernel_mma_segmented
        # Chunk-independent global bounds of every request's row interval.
        # (searchsorted's third positional argument is out_int32, so the side
        # selector has to be spelled out as ``right``.)
        request_ids = torch.arange(num_segments, device=q.device)
        seg_first = torch.searchsorted(token_to_req, request_ids)
        seg_last = torch.searchsorted(token_to_req, request_ids, right=True)
    elif use_mma and (
        single_request or q.shape[1] == triton.next_power_of_2(q.shape[1])
    ):
        # Align down so each chunk stays within the logits workspace budget.
        rows_per_chunk = (rows_per_chunk // mma_block_m) * mma_block_m
        # Single-request batches use the lean kernel (no request loop, no
        # reshape/sum-across-heads), which is markedly faster; multi-request
        # contiguous batches need the fold-heads variant that walks the request
        # range a tile straddles.
        mma_kernel = (
            _qsa_index_score_kernel_mma
            if single_request
            else _qsa_index_score_kernel_mma_contig
        )
    else:
        # The folded-head kernel needs a power-of-two range for tl.arange.
        use_mma = False
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        chunk_rows = end - start
        logits = torch.empty(
            (chunk_rows, columns), dtype=torch.float32, device=q.device
        )
        block_d = triton.next_power_of_2(q.shape[-1])
        if segmented:
            # Chunk-local half-open row interval of each segment. A request the
            # chunk starts past gets [chunk_rows, 0) and one that begins after
            # the chunk gets [chunk_rows, chunk_rows); both are empty, so all
            # of their tiles take the early exit.
            seg_start = torch.where(
                seg_last <= start,
                chunk_rows,
                (seg_first - start).clamp_(min=0, max=chunk_rows),
            ).to(torch.int32)
            # seg_last >= seg_first, so a request starting past the chunk
            # clamps to chunk_rows and one ending before it clamps to 0 -- the
            # latter then forms the empty [chunk_rows, 0) interval.
            seg_end = (seg_last - start).clamp_(min=0, max=chunk_rows).to(torch.int32)
            grid_rows = num_segments * seg_tiles
            score_args: tuple[torch.Tensor, ...] = (seg_start, seg_end)
            score_kwargs = {"SEG_TILES": seg_tiles}
        elif use_mma:
            grid_rows = triton.cdiv(chunk_rows, mma_block_m)
            score_args = ()
            score_kwargs = {}
        if use_mma:
            mma_kernel[(grid_rows, triton.cdiv(columns, mma_block_n))](
                q[start:end],
                k_cache,
                page_table,
                token_to_req[start:end],
                visible_blocks[start:end],
                logits,
                *q.stride()[:-1],
                *k_cache.stride()[:2],
                *page_table.stride()[:-1],
                *logits.stride()[:-1],
                chunk_rows,
                columns,
                *score_args,
                PAGE_SIZE=k_cache.shape[1],
                TABLE_WIDTH=page_table.shape[1],
                CACHE_PAGES=k_cache.shape[0],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                BLOCK_M=mma_block_m,
                BLOCK_N=mma_block_n,
                BLOCK_D=block_d,
                **score_kwargs,
                num_warps=mma_warps,
            )
        else:
            # Launch shape from a device-time sweep at the decode logits shape
            # ([96, 5600], visible 1024..5600): BLOCK_N=32 with one warp beats
            # BLOCK_N=16 with four on MACA at every visibility (46 vs 137 us at
            # visible=1024, 153 vs 231 us at visible=5600) because the tl.sum
            # reductions never cross a warp barrier.
            block_n = 32
            _qsa_index_score_kernel[(end - start, triton.cdiv(columns, block_n))](
                q[start:end],
                k_cache,
                page_table,
                token_to_req[start:end],
                visible_blocks[start:end],
                logits,
                *q.stride()[:-1],
                *k_cache.stride()[:2],
                *page_table.stride()[:-1],
                *logits.stride()[:-1],
                columns,
                PAGE_SIZE=k_cache.shape[1],
                TABLE_WIDTH=page_table.shape[1],
                CACHE_PAGES=k_cache.shape[0],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                EARLY_EXIT=_USE_SCORE_EARLY_EXIT,
                num_warps=1,
            )
        selected = min(width, columns)
        if _USE_TRITON_TOPK:
            # Size BLOCK_W to the row width so the kernel takes its fast path
            # (whole visible prefix loaded once and kept in registers across the
            # 32-step binary search) instead of the slow path that re-reads every
            # tile on each search step. A fixed 1024 forced the slow path for all
            # but the shortest rows: at columns=4800 this costs 130us/row vs 40us,
            # and 2008 vs 975 us at columns=2048 (C600-UL sweep). Widen the tile to
            # next_pow2(columns), capped at 8192 to bound register pressure for
            # long-context rows (beyond the cap we fall back to the tiled path,
            # still with fewer re-reads than 1024). Very wide single tiles need
            # 8 warps to cover the register tile without the 4-warp cliff.
            block_w = min(triton.next_power_of_2(columns), 8192)
            _qsa_persistent_topk_kernel[(end - start,)](
                logits,
                visible_blocks[start:end],
                block_indices[start:end],
                logits.stride(0),
                block_indices.stride(0),
                block_indices.stride(1),
                columns,
                SELECTED=selected,
                WIDTH=width,
                WIDTH_P2=triton.next_power_of_2(width),
                BLOCK_W=block_w,
                num_warps=8 if block_w >= 8192 else 4,
            )
        else:
            values, indices = torch.topk(logits, selected, dim=-1)
            _store_topk_indices[(end - start, triton.cdiv(width, 256))](
                indices,
                values,
                block_indices[start:end],
                indices.stride(0),
                block_indices.stride(0),
                block_indices.stride(1),
                WIDTH=width,
                SELECTED=selected,
                BLOCK=256,
            )


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
) -> None:
    """Portable replacement for the NVIDIA-oriented decode selector."""
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    num_requests = q.shape[0] // decode_query_len
    token_to_req = torch.arange(num_requests, device=q.device).repeat_interleave(
        decode_query_len
    )
    _select_blocks(q, k_cache, page_table, token_to_req, visible_blocks, block_indices)


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
) -> None:
    """Portable replacement for the NVIDIA-oriented prefill selector."""
    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    relative_starts = query_start_loc - query_start_loc[0]
    rows = torch.arange(q.shape[0], device=q.device, dtype=relative_starts.dtype)
    token_to_req = torch.bucketize(rows, relative_starts[1:], right=True)
    _select_blocks(
        q,
        k_cache,
        page_table,
        token_to_req,
        visible_blocks,
        block_indices,
        contiguous_rows=True,
        # Bounds the segmented tiling; the caller guarantees it is the real
        # maximum, so 0 (or a not-yet-computed value) simply disables it.
        max_query_len=max_query_len if max_query_len > 0 else None,
        max_columns=(
            max(1, math.ceil(max_seq_len / compress_ratio)) if _USE_OPTIMIZED else None
        ),
    )


__all__ = ["qsa_select_paged_decode", "qsa_select_paged_prefill"]
