# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Exact small-batch C600U decode top-k, with logical-ID tie breaking.

Four stages: certified pivot, tile counts, deterministic gather, exact finish.
Sampling never approximates the selection. Infinities/zeros are supported;
NaN scores are outside the scoring contract. All temporary storage is local
per invocation, so graph pools/streams own its lifetime without a global cache.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _score_keys(v):
    # Numeric equality includes signed zero; infinities remain legitimate scores.
    v = tl.where(v == 0.0, 0.0, v)
    b = v.to(tl.uint32, bitcast=True)
    return tl.where((b & 0x80000000) != 0, ~b, b | 0x80000000).to(tl.uint32)


@triton.jit
def _prefix_sum(v):
    matrix = v.reshape((v.shape[0] // 64, 64))
    local = tl.cumsum(matrix, 1)
    total = tl.sum(matrix, 1)
    offset = tl.cumsum(total, 0) - total
    return (local + offset[:, None]).reshape((v.shape[0],))


@triton.jit
def _decode_topk_threshold(
    X,
    L,
    Stats,
    Pairs,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDED_SAMPLE: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.minimum(tl.maximum(tl.load(L + row), 0), COLS)
    pivot = tl.full((), 0, tl.uint32)
    count, quota = n, tl.full((), 0, tl.int32)
    mode, rounds = tl.full((), 2, tl.int32), tl.full((), 0, tl.int32)
    if n > K:
        # Strided samples propose a pivot; full-row counts certify it.
        s = tl.arange(0, 1024)
        if STRIDED_SAMPLE:
            # Small decode batches fit substantially more of these cache lines
            # in L2 than prefill. Avoid correlated 64-score windows on ramps.
            sample_col = (s * n) // 1024
        else:
            sample_col = (s // 64) * (n // 16) + s % 64
            sample_col = sample_col % n
        sample = tl.topk(_score_keys(tl.load(X + row * STRIDE + sample_col)), 64)
        si = tl.arange(0, 64)
        rlo, rhi = tl.full((), 0, tl.int32), tl.full((), 63, tl.int32)
        rank = tl.minimum(63, ((K + CAP) // 2) * 1024 // n)
        pivot = tl.max(tl.where(si == rank, sample, 0), 0)
        low, high = tl.full((), 0, tl.uint32), tl.full((), 0xFFFFFFFF, tl.uint32)
        mode = tl.full((), -1, tl.int32)
        lane = tl.arange(0, BLOCK)
        # At most 7 sample probes plus 32 ordered-FP32 key bisections.
        while (mode < 0) & (rounds < 42):
            ng = tl.full((BLOCK,), 0, tl.int32)
            ne = tl.full((BLOCK,), 0, tl.int32)
            for begin in range(0, n, BLOCK):
                col = begin + lane
                v = tl.load(X + row * STRIDE + col, col < n, other=0.0)
                key = _score_keys(v)
                ng += ((col < n) & (key > pivot)).to(tl.int32)
                ne += ((col < n) & (key == pivot)).to(tl.int32)
            greater, equal = tl.sum(ng, 0), tl.sum(ne, 0)
            rounds += 1
            if (greater > K) & (greater <= CAP):
                mode, count = tl.full((), 0, tl.int32), greater
            elif (greater <= K) & (greater + equal >= K):
                mode, count, quota = tl.full((), 1, tl.int32), K, K - greater
            else:
                if greater > CAP:
                    low = tl.maximum(low, pivot + 1)
                    rhi = tl.minimum(rhi, rank - 1)
                else:
                    high = tl.minimum(high, pivot - 1)
                    rlo = tl.maximum(rlo, rank + 1)
                if rlo <= rhi:
                    rank = (rlo + rhi) // 2
                    pivot = tl.max(tl.where(si == rank, sample, 0), 0)
                else:
                    pivot = low + ((high - low) >> 1)
        if mode < 0:
            mode, count = tl.full((), 3, tl.int32), tl.full((), 0, tl.int32)
    tl.store(Stats + row * 5 + 0, pivot.to(tl.int32))
    tl.store(Stats + row * 5 + 1, count)
    tl.store(Stats + row * 5 + 2, quota)
    tl.store(Stats + row * 5 + 3, mode)
    tl.store(Stats + row * 5 + 4, rounds)
    pad = tl.arange(0, 2 * CAP)
    tl.store(Pairs + row * 2 * CAP + pad, 0)


@triton.jit
def _decode_topk_tile_counts(
    X,
    L,
    Stats,
    Counts,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    n = tl.minimum(tl.maximum(tl.load(L + row), 0), COLS)
    pivot = tl.load(Stats + row * 5).to(tl.uint32)
    mode = tl.load(Stats + row * 5 + 3)
    key = _score_keys(tl.load(X + row * STRIDE + col, col < n, other=0.0))
    selected = (col < n) & (key > pivot) & (mode != 3)
    if mode == 2:
        selected = col < n
    equal = (col < n) & (key == pivot) & (mode == 1)
    tl.store(Counts + (row * TILES + tile) * 2, tl.sum(selected.to(tl.int32), 0))
    tl.store(Counts + (row * TILES + tile) * 2 + 1, tl.sum(equal.to(tl.int32), 0))


@triton.jit
def _decode_topk_gather(
    X,
    L,
    Stats,
    Counts,
    Pairs,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    CAP: tl.constexpr,
    TILES: tl.constexpr,
    TILES2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    idx = tl.arange(0, TILES2)
    ng = tl.load(Counts + (row * TILES + idx) * 2, idx < tile, other=0)
    ne = tl.load(Counts + (row * TILES + idx) * 2 + 1, idx < tile, other=0)
    base, seen = tl.sum(ng, 0), tl.sum(ne, 0)
    n = tl.minimum(tl.maximum(tl.load(L + row), 0), COLS)
    pivot = tl.load(Stats + row * 5).to(tl.uint32)
    quota = tl.load(Stats + row * 5 + 2)
    mode = tl.load(Stats + row * 5 + 3)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    key = _score_keys(tl.load(X + row * STRIDE + col, col < n, other=0.0))
    selected = (col < n) & (key > pivot) & (mode != 3)
    if mode == 2:
        selected = col < n
    elif mode == 1:
        equal = (col < n) & (key == pivot)
        selected |= equal & (seen + _prefix_sum(equal.to(tl.int32)) <= quota)
        base += tl.minimum(seen, quota)
    offset = base + _prefix_sum(selected.to(tl.int32)) - 1
    tl.store(
        Pairs + row * 2 * CAP + offset, key.to(tl.int32), selected & (offset < CAP)
    )
    tl.store(Pairs + row * 2 * CAP + CAP + offset, col, selected & (offset < CAP))


@triton.jit
def _decode_topk_finish(Stats, Pairs, Out, K: tl.constexpr, CAP: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.arange(0, CAP)
    count = tl.load(Stats + row * 5 + 1)
    mode = tl.load(Stats + row * 5 + 3)
    key = tl.load(Pairs + row * 2 * CAP + slot).to(tl.uint32)
    ids = tl.load(Pairs + row * 2 * CAP + CAP + slot)
    live = slot < count
    if mode == 0:
        low = tl.min(tl.where(live, key, 0xFFFFFFFF), 0).to(tl.uint32)
        high = tl.max(tl.where(live, key, 0), 0).to(tl.uint32)
        while low < high:
            mid = low + ((high - low) >> 1) + ((high - low) & 1)
            n = tl.sum((live & (key >= mid)).to(tl.int32), 0)
            if n == K:
                low, high = mid, mid
            elif n > K:
                low = mid
            else:
                high = mid - 1
        gt, eq = live & (key > low), live & (key == low)
        selected = gt | (
            eq & (_prefix_sum(eq.to(tl.int32)) <= K - tl.sum(gt.to(tl.int32), 0))
        )
    else:
        selected = live & (slot < K)
    dst = _prefix_sum(selected.to(tl.int32)) - 1
    tl.store(Out + row * K + dst, ids, selected)
    tl.store(Out + row * K + slot, -1, (slot < K) & (slot >= count))


def supports_region_topk(logits: torch.Tensor, lengths: torch.Tensor, k: int) -> bool:
    # A 1M-token graph reserves 131072 region columns even with a shorter live
    # prefix. Kernels use device lengths, not capacity, to select valid scores.
    # Keep tiny batches, prefill, other dtypes/K and larger capacities native.
    return (
        logits.is_cuda
        and lengths.device == logits.device
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and 8 <= logits.shape[0] <= 32
        and 4096 <= logits.shape[1] <= 131072
        and logits.stride(1) == 1
        and k == 512
        and lengths.dtype == torch.int32
        and lengths.ndim == 1
        and lengths.shape[0] == logits.shape[0]
        and lengths.is_contiguous()
    )


def region_topk_ids_triton(
    logits: torch.Tensor, lengths: torch.Tensor, k: int
) -> torch.Tensor:
    rows, cols = logits.shape
    cap, block = 1024, 1024
    tiles = triton.cdiv(cols, block)
    stats = torch.empty((rows, 5), device=logits.device, dtype=torch.int32)
    pairs = torch.empty((rows, 2 * cap), device=logits.device, dtype=torch.int32)
    counts = torch.empty((rows, tiles, 2), device=logits.device, dtype=torch.int32)
    output = torch.empty((rows, k), device=logits.device, dtype=torch.int32)
    _decode_topk_threshold[(rows,)](
        logits,
        lengths,
        stats,
        pairs,
        logits.stride(0),
        cols,
        k,
        cap,
        8192,
        True,
        num_warps=8,
    )
    _decode_topk_tile_counts[(rows, tiles)](
        logits,
        lengths,
        stats,
        counts,
        logits.stride(0),
        cols,
        tiles,
        block,
        num_warps=1,
    )
    _decode_topk_gather[(rows, tiles)](
        logits,
        lengths,
        stats,
        counts,
        pairs,
        logits.stride(0),
        cols,
        cap,
        tiles,
        triton.next_power_of_2(tiles),
        block,
        num_warps=1,
    )
    _decode_topk_finish[(rows,)](stats, pairs, output, k, cap, num_warps=1)
    return output
