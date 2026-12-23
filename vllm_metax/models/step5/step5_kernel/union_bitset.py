# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Packed prefill metadata → sorted unique live region pages.

Tiled DSA prefill used to flatten ``Q×topk`` packed words and call
``torch.unique`` (CUB radix sort + a compact-count host sync). The
region-id space is only ``seq/region_size`` entries, so a live-set fill +
compact is enough: unpack ``phys | valid<<24`` inside the construction,
mark live pages, scan them in id order.

Two interchangeable live-set representations are kept; the host picks one
per call by ``width`` (== topk):

* **flag** — a dense ``num_pages`` int32 array marked with an idempotent
  ``atomic_max(1)``. Spreads atomic traffic across one address per page,
  so it wins when few pages are live (small topk): the atomic contention
  of packing 32 pages onto one word dominates there.
* **bitset** — a bit-packed ``num_pages/32`` int32 array marked with
  ``atomic_or``. Wins at large topk, where the flag array's 32x larger
  zero-init + scan outweighs the contention it saves.

The full-path crossover sits near ``topk≈192`` (rows≈8192): below it flag
is up to ~1.3x faster, above it bitset is up to ~1.2x faster. The switch
uses a conservative ``topk <= _FILL_FLAG_MAX_WIDTH`` threshold. Both paths
produce byte-identical ``(union, cu_q, cu_k, empty, n_union)`` — duplicates
collapse (max / or are both idempotent) and the compact scans in
increasing id order, matching ``torch.unique``.

CPU path is the same algorithm over a Python flag list (no ``unique`` /
``nonzero``). The legacy GPU path is Triton fill + compact followed by a
pinned async 4-byte D2H. The grouped path instead keeps one count per request
on device, builds ``cu_k`` there, and gathers the request unions into one
packed varlen K/V buffer without a host synchronization.
"""

from __future__ import annotations

import torch

from . import _common

PREFILL_VALID_SHIFT = 24
PREFILL_ID_MASK = (1 << PREFILL_VALID_SHIFT) - 1

from vllm.triton_utils import tl, triton

# topk at/below which the flag representation is faster (see module docstring).
# Conservative: the measured full-path crossover is ~192 at rows≈8192.
_FILL_FLAG_MAX_WIDTH = 160
_BITSET_SHARDS = 4

_FILL_DYNAMIC = ("rows", "width", "num_pages", "stride_packed_row")
_FILL_BITSET_ALIGN = ("packed_ptr", "counts_ptr", "bitset_ptr", "empty_ptr")
_FILL_FLAG_ALIGN = ("packed_ptr", "counts_ptr", "flags_ptr", "empty_ptr")
_COMPACT_BITSET_DYNAMIC = ("bit_words", "num_pages", "rows", "region_size")
_COMPACT_BITSET_ALIGN = (
    "bitset_ptr",
    "union_ptr",
    "n_union_ptr",
    "cu_q_ptr",
    "cu_k_ptr",
)
_COMPACT_FLAG_DYNAMIC = ("num_pages", "rows", "region_size")
_COMPACT_FLAG_ALIGN = (
    "flags_ptr",
    "union_ptr",
    "n_union_ptr",
    "cu_q_ptr",
    "cu_k_ptr",
)
_EMPTY_DYNAMIC = (
    "rows",
    "heads",
    "dim",
    "stride_out_row",
    "stride_out_head",
)
_EMPTY_ALIGN = ("out_ptr", "empty_ptr")
_GATHER_DYNAMIC = (
    "max_union",
    "region_size",
    "hkv",
    "dim",
    "stride_k_page",
    "stride_k_tok",
    "stride_k_head",
    "stride_v_page",
    "stride_v_tok",
    "stride_v_head",
    "stride_out_tok",
    "stride_out_head",
)
_GATHER_ALIGN = (
    "k_ptr",
    "v_ptr",
    "union_ptr",
    "n_union_ptr",
    "k_out_ptr",
    "v_out_ptr",
)
_GROUPED_FILL_DYNAMIC = (
    "rows",
    "width",
    "num_pages",
    "num_requests",
    "stride_packed_row",
)
_GROUPED_FILL_ALIGN = (
    "packed_ptr",
    "counts_ptr",
    "row_owners_ptr",
    "live_set_ptr",
    "empty_ptr",
)
_GROUPED_COMPACT_DYNAMIC = (
    "live_stride",
    "num_pages",
    "num_requests",
    "union_capacity",
)
_GROUPED_COMPACT_ALIGN = (
    "live_set_ptr",
    "union_ptr",
    "n_union_ptr",
)
_GROUPED_CU_DYNAMIC = ("num_requests", "region_size")
_GROUPED_CU_ALIGN = (
    "request_start_loc_ptr",
    "n_union_ptr",
    "cu_q_ptr",
    "cu_k_ptr",
)
_GROUPED_GATHER_DYNAMIC = _GATHER_DYNAMIC + (
    "num_requests",
    "union_capacity",
)
_GROUPED_GATHER_ALIGN = _GATHER_ALIGN + ("cu_k_ptr",)


@triton.jit(
    do_not_specialize=_FILL_DYNAMIC,
    do_not_specialize_on_alignment=(_FILL_DYNAMIC + _FILL_BITSET_ALIGN),
)
def _union_bitset_fill_kernel(
    packed_ptr,
    counts_ptr,
    bitset_ptr,
    empty_ptr,
    rows,
    width,
    num_pages,
    stride_packed_row,
    ID_MASK: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SHARDS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    count = tl.load(counts_ptr + row).to(tl.int32)
    # Different rows mark separate bitsets to reduce cross-row contention.
    shard_base = (row % SHARDS) * ((num_pages + 31) // 32)
    # Process all `width` packed slots of this row in parallel: one lane
    # per slot instead of a scalar while-loop over slots.
    slot = tl.arange(0, BLOCK_W)
    in_row = slot < width
    word = tl.load(
        packed_ptr + row * stride_packed_row + slot,
        mask=in_row,
        other=-1,
    ).to(tl.int32)
    phys = word & ID_MASK
    valid = word >> VALID_SHIFT
    live = (
        in_row
        & (slot < count)
        & (word >= 0)
        & (valid > 0)
        & (phys >= 0)
        & (phys < num_pages)
    )
    word_idx = phys // 32
    bit = phys - word_idx * 32
    # Only the atomic OR itself needs to be indivisible. The merge
    # kernel reads the completed shards in the following stream launch.
    tl.atomic_or(
        bitset_ptr + shard_base + word_idx,
        tl.where(live, tl.full((BLOCK_W,), 1, tl.int32) << bit, 0),
        mask=live,
        sem="relaxed",
    )
    live_any = tl.sum(live.to(tl.int32), axis=0)
    tl.store(empty_ptr + row, tl.where(live_any > 0, 0, 1))


@triton.jit
def _union_bitset_merge_shards_kernel(
    bitset_ptr,
    bit_words,
    SHARDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    word_idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = word_idx < bit_words
    merged = tl.load(bitset_ptr + word_idx, mask=mask, other=0)
    for shard in tl.static_range(1, SHARDS):
        merged |= tl.load(
            bitset_ptr + shard * bit_words + word_idx,
            mask=mask,
            other=0,
        )
    tl.store(bitset_ptr + word_idx, merged, mask=mask)


@triton.jit(
    do_not_specialize=_FILL_DYNAMIC,
    do_not_specialize_on_alignment=(_FILL_DYNAMIC + _FILL_FLAG_ALIGN),
)
def _union_flag_fill_kernel(
    packed_ptr,
    counts_ptr,
    flags_ptr,
    empty_ptr,
    rows,
    width,
    num_pages,
    stride_packed_row,
    ID_MASK: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    count = tl.load(counts_ptr + row).to(tl.int32)
    slot = tl.arange(0, BLOCK_W)
    in_row = slot < width
    word = tl.load(
        packed_ptr + row * stride_packed_row + slot,
        mask=in_row,
        other=-1,
    ).to(tl.int32)
    phys = word & ID_MASK
    valid = word >> VALID_SHIFT
    live = (
        in_row
        & (slot < count)
        & (word >= 0)
        & (valid > 0)
        & (phys >= 0)
        & (phys < num_pages)
    )
    # Idempotent per-page mark. atomic_max(flag, 1) spreads contention
    # across one address per live page, unlike atomic_or into a packed
    # word where 32 pages collide on one address.
    tl.atomic_max(
        flags_ptr + phys,
        tl.where(live, 1, 0),
        mask=live,
    )
    live_any = tl.sum(live.to(tl.int32), axis=0)
    tl.store(empty_ptr + row, tl.where(live_any > 0, 0, 1))


@triton.jit
def _union_bitset_tile_counts_kernel(
    bitset_ptr,
    tile_counts_ptr,
    num_pages,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    page = tile * BLOCK + tl.arange(0, BLOCK)
    in_range = page < num_pages
    word = tl.load(bitset_ptr + page // 32, mask=in_range, other=0)
    live = in_range & (((word >> (page % 32)) & 1) != 0)
    tl.store(tile_counts_ptr + tile, tl.sum(live.to(tl.int32), axis=0))


@triton.jit
def _union_bitset_parallel_compact_kernel(
    bitset_ptr,
    tile_counts_ptr,
    union_ptr,
    n_union_ptr,
    cu_q_ptr,
    cu_k_ptr,
    num_pages,
    rows,
    region_size,
    num_tiles,
    BLOCK: tl.constexpr,
    COUNT_BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    tile_id = tl.arange(0, COUNT_BLOCK)
    counts = tl.load(tile_counts_ptr + tile_id, mask=tile_id < num_tiles, other=0)
    running = tl.sum(tl.where(tile_id < tile, counts, 0), axis=0)

    page = tile * BLOCK + tl.arange(0, BLOCK)
    in_range = page < num_pages
    word = tl.load(bitset_ptr + page // 32, mask=in_range, other=0)
    live = in_range & (((word >> (page % 32)) & 1) != 0)
    live_i = live.to(tl.int32)
    offs = tl.cumsum(live_i, axis=0) - live_i
    tl.store(union_ptr + running + offs, page.to(tl.int32), mask=live)

    if tile == 0:
        total = tl.sum(counts, axis=0)
        tl.store(n_union_ptr, total)
        tl.store(cu_q_ptr, 0)
        tl.store(cu_q_ptr + 1, rows)
        tl.store(cu_k_ptr, 0)
        tl.store(cu_k_ptr + 1, total * region_size)


@triton.jit(
    do_not_specialize=_COMPACT_FLAG_DYNAMIC,
    do_not_specialize_on_alignment=(_COMPACT_FLAG_DYNAMIC + _COMPACT_FLAG_ALIGN),
)
def _union_flag_compact_kernel(
    flags_ptr,
    union_ptr,
    n_union_ptr,
    cu_q_ptr,
    cu_k_ptr,
    num_pages,
    rows,
    region_size,
    BLOCK: tl.constexpr,
):
    # Same tiled cumsum compaction as the bitset form, but reads a dense
    # per-page flag directly instead of unpacking a bit from a word.
    if tl.program_id(0) != 0:
        return
    running = tl.full((), 0, tl.int32)
    base = tl.full((), 0, tl.int32)
    while base < num_pages:
        page = base + tl.arange(0, BLOCK)
        in_range = page < num_pages
        flag = tl.load(flags_ptr + page, mask=in_range, other=0)
        live = in_range & (flag != 0)
        live_i = live.to(tl.int32)
        offs = tl.cumsum(live_i, axis=0) - live_i
        tl.store(
            union_ptr + running + offs,
            page.to(tl.int32),
            mask=live,
        )
        running += tl.sum(live_i, axis=0)
        base += BLOCK
    tl.store(n_union_ptr, running)
    tl.store(cu_q_ptr, 0)
    tl.store(cu_q_ptr + 1, rows)
    tl.store(cu_k_ptr, 0)
    tl.store(cu_k_ptr + 1, running * region_size)


@triton.jit(
    do_not_specialize=_GROUPED_FILL_DYNAMIC,
    do_not_specialize_on_alignment=(_GROUPED_FILL_DYNAMIC + _GROUPED_FILL_ALIGN),
)
def _grouped_union_bitset_fill_kernel(
    packed_ptr,
    counts_ptr,
    row_owners_ptr,
    live_set_ptr,
    empty_ptr,
    rows,
    width,
    num_pages,
    num_requests,
    stride_packed_row,
    bit_words,
    ID_MASK: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    request = tl.load(row_owners_ptr + row).to(tl.int32)
    request_valid = (request >= 0) & (request < num_requests)
    count = tl.load(counts_ptr + row).to(tl.int32)
    slot = tl.arange(0, BLOCK_W)
    in_row = slot < width
    word = tl.load(
        packed_ptr + row * stride_packed_row + slot,
        mask=in_row,
        other=-1,
    ).to(tl.int32)
    phys = word & ID_MASK
    valid = word >> VALID_SHIFT
    live = (
        request_valid
        & in_row
        & (slot < count)
        & (word >= 0)
        & (valid > 0)
        & (phys >= 0)
        & (phys < num_pages)
    )
    word_idx = phys // 32
    bit = phys - word_idx * 32
    tl.atomic_or(
        live_set_ptr + request * bit_words + word_idx,
        tl.where(live, tl.full((BLOCK_W,), 1, tl.int32) << bit, 0),
        mask=live,
    )
    live_any = tl.sum(live.to(tl.int32), axis=0)
    tl.store(empty_ptr + row, tl.where(live_any > 0, 0, 1))


@triton.jit(
    do_not_specialize=_GROUPED_FILL_DYNAMIC,
    do_not_specialize_on_alignment=(_GROUPED_FILL_DYNAMIC + _GROUPED_FILL_ALIGN),
)
def _grouped_union_flag_fill_kernel(
    packed_ptr,
    counts_ptr,
    row_owners_ptr,
    live_set_ptr,
    empty_ptr,
    rows,
    width,
    num_pages,
    num_requests,
    stride_packed_row,
    ID_MASK: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    request = tl.load(row_owners_ptr + row).to(tl.int32)
    request_valid = (request >= 0) & (request < num_requests)
    count = tl.load(counts_ptr + row).to(tl.int32)
    slot = tl.arange(0, BLOCK_W)
    in_row = slot < width
    word = tl.load(
        packed_ptr + row * stride_packed_row + slot,
        mask=in_row,
        other=-1,
    ).to(tl.int32)
    phys = word & ID_MASK
    valid = word >> VALID_SHIFT
    live = (
        request_valid
        & in_row
        & (slot < count)
        & (word >= 0)
        & (valid > 0)
        & (phys >= 0)
        & (phys < num_pages)
    )
    tl.atomic_max(
        live_set_ptr + request * num_pages + phys,
        tl.where(live, 1, 0),
        mask=live,
    )
    live_any = tl.sum(live.to(tl.int32), axis=0)
    tl.store(empty_ptr + row, tl.where(live_any > 0, 0, 1))


@triton.jit(
    do_not_specialize=_GROUPED_COMPACT_DYNAMIC,
    do_not_specialize_on_alignment=(_GROUPED_COMPACT_DYNAMIC + _GROUPED_COMPACT_ALIGN),
)
def _grouped_union_compact_kernel(
    live_set_ptr,
    union_ptr,
    n_union_ptr,
    live_stride,
    num_pages,
    num_requests,
    union_capacity,
    USE_FLAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    if request >= num_requests:
        return
    running = tl.full((), 0, tl.int32)
    base = tl.full((), 0, tl.int32)
    while base < num_pages:
        page = base + tl.arange(0, BLOCK)
        in_range = page < num_pages
        if USE_FLAG:
            value = tl.load(
                live_set_ptr + request * live_stride + page,
                mask=in_range,
                other=0,
            )
            live = in_range & (value != 0)
        else:
            word = tl.load(
                live_set_ptr + request * live_stride + page // 32,
                mask=in_range,
                other=0,
            )
            live = in_range & (((word >> (page % 32)) & 1) != 0)
        live_i = live.to(tl.int32)
        offs = tl.cumsum(live_i, axis=0) - live_i
        dst = running + offs
        tl.store(
            union_ptr + request * union_capacity + dst,
            page.to(tl.int32),
            mask=live & (dst < union_capacity),
        )
        running += tl.sum(live_i, axis=0)
        base += BLOCK
    # union_capacity is a host-proven per-request upper bound. Clamp as a
    # final memory-safety guard if malformed metadata violates the bound.
    tl.store(n_union_ptr + request, tl.minimum(running, union_capacity))


@triton.jit(
    do_not_specialize=_GROUPED_CU_DYNAMIC,
    do_not_specialize_on_alignment=(_GROUPED_CU_DYNAMIC + _GROUPED_CU_ALIGN),
)
def _grouped_union_cu_kernel(
    request_start_loc_ptr,
    n_union_ptr,
    cu_q_ptr,
    cu_k_ptr,
    num_requests,
    region_size,
):
    if tl.program_id(0) != 0:
        return
    running_k = tl.full((), 0, tl.int32)
    request = tl.full((), 0, tl.int32)
    while request < num_requests:
        tl.store(
            cu_q_ptr + request,
            tl.load(request_start_loc_ptr + request).to(tl.int32),
        )
        tl.store(cu_k_ptr + request, running_k)
        running_k += tl.load(n_union_ptr + request).to(tl.int32) * region_size
        request += 1
    tl.store(
        cu_q_ptr + num_requests,
        tl.load(request_start_loc_ptr + num_requests).to(tl.int32),
    )
    tl.store(cu_k_ptr + num_requests, running_k)


@triton.jit(
    do_not_specialize=_EMPTY_DYNAMIC,
    do_not_specialize_on_alignment=(_EMPTY_DYNAMIC + _EMPTY_ALIGN),
)
def _apply_empty_rows_kernel(
    out_ptr,
    empty_ptr,
    rows,
    heads,
    dim,
    stride_out_row,
    stride_out_head,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    if tl.load(empty_ptr + row) == 0:
        return
    h = tl.full((), 0, tl.int32)
    while h < heads:
        off = 0
        while off < dim:
            d = off + tl.arange(0, BLOCK)
            mask = d < dim
            tl.store(
                out_ptr + row * stride_out_row + h * stride_out_head + d,
                tl.zeros([BLOCK], tl.float32),
                mask=mask,
            )
            off += BLOCK
        h += 1


@triton.jit(
    do_not_specialize=_GATHER_DYNAMIC,
    do_not_specialize_on_alignment=(_GATHER_DYNAMIC + _GATHER_ALIGN),
)
def _gather_union_kv_kernel(
    k_ptr,
    v_ptr,
    union_ptr,
    n_union_ptr,
    k_out_ptr,
    v_out_ptr,
    max_union,
    region_size,
    hkv,
    dim,
    stride_k_page,
    stride_k_tok,
    stride_k_head,
    stride_v_page,
    stride_v_tok,
    stride_v_head,
    stride_out_tok,
    stride_out_head,
    BLOCK_D: tl.constexpr,
):
    # One CTA per union slot. n_union lives on device so this can be
    # launched before the host has the compact count.
    slot = tl.program_id(0)
    n_union = tl.load(n_union_ptr)
    if (slot >= n_union) | (slot >= max_union):
        return
    page = tl.load(union_ptr + slot).to(tl.int64)
    t = tl.full((), 0, tl.int32)
    while t < region_size:
        h = tl.full((), 0, tl.int32)
        while h < hkv:
            off = 0
            while off < dim:
                d = off + tl.arange(0, BLOCK_D)
                mask = d < dim
                k_val = tl.load(
                    k_ptr
                    + page * stride_k_page
                    + t * stride_k_tok
                    + h * stride_k_head
                    + d,
                    mask=mask,
                )
                v_val = tl.load(
                    v_ptr
                    + page * stride_v_page
                    + t * stride_v_tok
                    + h * stride_v_head
                    + d,
                    mask=mask,
                )
                out_tok = slot * region_size + t
                tl.store(
                    k_out_ptr + out_tok * stride_out_tok + h * stride_out_head + d,
                    k_val,
                    mask=mask,
                )
                tl.store(
                    v_out_ptr + out_tok * stride_out_tok + h * stride_out_head + d,
                    v_val,
                    mask=mask,
                )
                off += BLOCK_D
            h += 1
        t += 1


@triton.jit(
    do_not_specialize=_GATHER_DYNAMIC + ("num_pages",),
    do_not_specialize_on_alignment=(_GATHER_DYNAMIC + _GATHER_ALIGN),
)
def _gather_union_kv_token_kernel(
    k_ptr,
    v_ptr,
    union_ptr,
    n_union_ptr,
    k_out_ptr,
    v_out_ptr,
    max_union,
    region_size,
    hkv,
    dim,
    num_pages,
    stride_k_page,
    stride_k_tok,
    stride_k_head,
    stride_v_page,
    stride_v_tok,
    stride_v_head,
    stride_out_tok,
    stride_out_head,
    BLOCK_D: tl.constexpr,
):
    # Two CTAs per 8-token region; each copies four tokens per head.
    # BLOCK_D stays 64: head_dim 192 is not a power of two, and a 256-wide
    # load addresses 64 elements past the row. MetaX issues those lanes,
    # which faults on the last head of the last region page. Page math is
    # int64 because a PP-sharded pool can exceed 2^31 elements.
    slot = tl.program_id(0)
    token = tl.program_id(1) * 4 + tl.arange(0, 4)
    n_union = tl.load(n_union_ptr)
    if (slot >= n_union) | (slot >= max_union):
        return
    page = tl.load(union_ptr + slot).to(tl.int64)
    valid_page = (page >= 0) & (page < num_pages)
    page = tl.where(valid_page, page, tl.full((), 0, tl.int64))
    sk_page = tl.full((), stride_k_page, tl.int64)
    sk_tok = tl.full((), stride_k_tok, tl.int64)
    sk_head = tl.full((), stride_k_head, tl.int64)
    sv_page = tl.full((), stride_v_page, tl.int64)
    sv_tok = tl.full((), stride_v_tok, tl.int64)
    sv_head = tl.full((), stride_v_head, tl.int64)
    so_tok = tl.full((), stride_out_tok, tl.int64)
    so_head = tl.full((), stride_out_head, tl.int64)
    tok = token.to(tl.int64)
    out_tok = slot.to(tl.int64) * region_size + tok
    k_page = page * sk_page + tok[:, None] * sk_tok
    v_page = page * sv_page + tok[:, None] * sv_tok
    out_base = out_tok[:, None] * so_tok
    h = tl.full((), 0, tl.int32)
    while h < hkv:
        h_i = h.to(tl.int64)
        k_head = k_page + h_i * sk_head
        v_head = v_page + h_i * sv_head
        out_head = out_base + h_i * so_head
        d_base = tl.full((), 0, tl.int32)
        while d_base < dim:
            d = d_base + tl.arange(0, BLOCK_D)
            # Clamped index keeps a partial tail tile inside the row even
            # when the backend issues masked-off lanes.
            d_safe = tl.minimum(d, dim - 1).to(tl.int64)
            mask = valid_page & (token[:, None] < region_size) & (d[None, :] < dim)
            k_val = tl.load(
                k_ptr + k_head + d_safe[None, :],
                mask=mask,
                other=0.0,
            )
            v_val = tl.load(
                v_ptr + v_head + d_safe[None, :],
                mask=mask,
                other=0.0,
            )
            tl.store(
                k_out_ptr + out_head + d_safe[None, :],
                k_val,
                mask=mask,
            )
            tl.store(
                v_out_ptr + out_head + d_safe[None, :],
                v_val,
                mask=mask,
            )
            d_base += BLOCK_D
        h += 1


@triton.jit(
    do_not_specialize=_GROUPED_GATHER_DYNAMIC,
    do_not_specialize_on_alignment=(_GROUPED_GATHER_DYNAMIC + _GROUPED_GATHER_ALIGN),
)
def _gather_grouped_union_kv_kernel(
    k_ptr,
    v_ptr,
    union_ptr,
    n_union_ptr,
    cu_k_ptr,
    k_out_ptr,
    v_out_ptr,
    max_union,
    region_size,
    hkv,
    dim,
    stride_k_page,
    stride_k_tok,
    stride_k_head,
    stride_v_page,
    stride_v_tok,
    stride_v_head,
    stride_out_tok,
    stride_out_head,
    num_requests,
    union_capacity,
    BLOCK_D: tl.constexpr,
):
    packed_slot = tl.program_id(0)
    request = packed_slot // union_capacity
    slot = packed_slot - request * union_capacity
    if request >= num_requests:
        return
    n_union = tl.load(n_union_ptr + request).to(tl.int32)
    if (slot >= n_union) | (slot >= max_union):
        return
    page = tl.load(union_ptr + request * union_capacity + slot).to(tl.int64)
    out_region = tl.load(cu_k_ptr + request).to(tl.int32) // region_size + slot
    t = tl.full((), 0, tl.int32)
    while t < region_size:
        h = tl.full((), 0, tl.int32)
        while h < hkv:
            off = 0
            while off < dim:
                d = off + tl.arange(0, BLOCK_D)
                mask = d < dim
                k_val = tl.load(
                    k_ptr
                    + page * stride_k_page
                    + t * stride_k_tok
                    + h * stride_k_head
                    + d,
                    mask=mask,
                )
                v_val = tl.load(
                    v_ptr
                    + page * stride_v_page
                    + t * stride_v_tok
                    + h * stride_v_head
                    + d,
                    mask=mask,
                )
                out_tok = out_region * region_size + t
                tl.store(
                    k_out_ptr + out_tok * stride_out_tok + h * stride_out_head + d,
                    k_val,
                    mask=mask,
                )
                tl.store(
                    v_out_ptr + out_tok * stride_out_tok + h * stride_out_head + d,
                    v_val,
                    mask=mask,
                )
                off += BLOCK_D
            h += 1
        t += 1


# ---- d2d6: logical-order staging (D2) + valid-token tail (D6) ----
_D2D6_ID_MASK = (1 << PREFILL_VALID_SHIFT) - 1


def _d2d6_live_valid(packed, counts, num_pages):
    device = packed.device
    if packed.ndim != 2:
        packed = packed.reshape(packed.shape[0], -1)
    width = int(packed.shape[1])
    w = packed.to(torch.int32)
    slot = torch.arange(width, device=device).unsqueeze(0)
    cnt = counts.to(torch.int32).reshape(-1, 1)
    phys_all = w & _D2D6_ID_MASK
    valid_all = w >> PREFILL_VALID_SHIFT
    live = (
        (slot < cnt)
        & (w >= 0)
        & (valid_all > 0)
        & (phys_all >= 0)
        & (phys_all < num_pages)
    )
    idx = torch.where(live, phys_all, torch.zeros_like(phys_all)).reshape(-1)
    val = torch.where(live, valid_all, torch.zeros_like(valid_all)).reshape(-1)
    maxvalid = torch.zeros(num_pages, dtype=torch.int32, device=device)
    maxvalid.index_reduce_(0, idx, val, "amax", include_self=True)
    return maxvalid


def _d2d6_forward(bt_row, regions_per_page, num_logical):
    bt = bt_row.to(torch.int64).reshape(-1)
    r = torch.arange(num_logical, dtype=torch.int64, device=bt.device)
    lp = r // regions_per_page
    sub = r - lp * regions_per_page
    return bt[lp] * regions_per_page + sub


def _d2d6_reorder_single(
    union_buf,
    cu_k,
    n_union_t,
    packed,
    counts,
    num_pages,
    region_size,
    block_table,
    regions_per_page,
):
    maxvalid = _d2d6_live_valid(packed, counts, num_pages)
    n = int(n_union_t.reshape(-1)[0].item())
    if block_table is not None and regions_per_page:
        bt = block_table.reshape(block_table.shape[0], -1)
        num_logical = min(int(bt.shape[-1]) * int(regions_per_page), num_pages)
        forward = _d2d6_forward(bt[0], int(regions_per_page), num_logical)
        in_range = (forward >= 0) & (forward < num_pages)
        selvalid = maxvalid[forward.clamp(0, num_pages - 1)]
        keep = in_range & (selvalid > 0)
        new_union = forward[keep].to(torch.int32)
        total_valid = int(selvalid[keep].to(torch.int64).sum().item())
    else:
        pages = union_buf[:n].to(torch.int64)
        total_valid = int(maxvalid[pages].to(torch.int64).sum().item())
        new_union = pages.to(torch.int32)
    union_buf.zero_()
    if new_union.numel():
        union_buf[: new_union.numel()] = new_union
    n_union_t.fill_(int(new_union.numel()))
    cu_k.zero_()
    # ``fill_`` rather than ``cu_k[1] = total_valid``: a host-scalar store
    # is a pageable 4-byte H2D copy, and such a copy waits for the whole
    # stream. Note this whole function syncs anyway (``n_union_t.item()``
    # above); this only avoids adding a second stall.
    cu_k[1:2].fill_(total_valid)
    return union_buf, cu_k, n_union_t


_PINNED_N_UNION: torch.Tensor | None = None


def _pinned_n_union() -> torch.Tensor:
    global _PINNED_N_UNION
    if _PINNED_N_UNION is None:
        _PINNED_N_UNION = torch.empty(1, dtype=torch.int32, pin_memory=True)
    return _PINNED_N_UNION


def copy_n_union_async(
    n_union_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Enqueue a 4-byte D2H of the compact count. Does not wait.

    Returns ``(host_buf, event)``. ``event`` is a CUDA event recorded
    after the copy, or ``None`` when ``n_union_t`` is already on CPU.
    """
    src = n_union_t.reshape(1).to(dtype=torch.int32)
    if not src.is_cuda:
        return src.contiguous(), None
    host = _pinned_n_union()
    host.copy_(src, non_blocking=True)
    event = torch.cuda.current_stream().record_event()
    return host, event


def n_union_from_copy(host: torch.Tensor, event: torch.cuda.Event | None) -> int:
    """Read the host compact count after ``copy_n_union_async``.

    Waits only for the D2H event, not for later kernels (gather) queued
    on the same stream after the copy.
    """
    if event is not None:
        event.synchronize()
    buf = host.detach()
    if buf.device.type != "cpu":
        buf = buf.to("cpu")
    return int(buf.numpy().reshape(-1)[0])


def _union_from_packed_triton(
    packed: torch.Tensor,
    counts: torch.Tensor,
    num_region_pages: int,
    region_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = int(packed.shape[0])
    width = int(packed.shape[1]) if packed.ndim == 2 else 0
    n_pages = int(num_region_pages)
    packed_i = packed.contiguous().to(dtype=torch.int32)
    counts_i = counts.contiguous().to(dtype=torch.int32).reshape(-1)
    empty = packed_i.new_empty((rows,), dtype=torch.int32)
    union_buf = packed_i.new_empty((max(n_pages, 1),), dtype=torch.int32)
    n_union_t = packed_i.new_empty((1,), dtype=torch.int32)
    cu_q = packed_i.new_empty((2,), dtype=torch.int32)
    cu_k = packed_i.new_empty((2,), dtype=torch.int32)
    if rows > 0 and width > 0 and n_pages > 0:
        block_w = _common.next_power_of_2(width)
        # Pick the live-set representation by topk (== width): flag+atomic_max
        # for small topk (little contention, cheap dense array), bitset+
        # atomic_or for large topk (dense flag array's 32x zero-init/scan is
        # no longer worth the reduced contention). See module docstring.
        use_flag = width <= _FILL_FLAG_MAX_WIDTH
        if use_flag:
            flags = packed_i.new_zeros((n_pages,), dtype=torch.int32)
            _union_flag_fill_kernel[(rows,)](
                packed_i,
                counts_i,
                flags,
                empty,
                rows,
                width,
                n_pages,
                int(packed_i.stride(0)),
                ID_MASK=PREFILL_ID_MASK,
                VALID_SHIFT=PREFILL_VALID_SHIFT,
                BLOCK_W=block_w,
                num_warps=1,
            )
            _union_flag_compact_kernel[(1,)](
                flags,
                union_buf,
                n_union_t,
                cu_q,
                cu_k,
                n_pages,
                rows,
                int(region_size),
                BLOCK=4096,
                num_warps=8,
            )
        else:
            bit_words = (n_pages + 31) // 32
            bitset = packed_i.new_zeros(
                (_BITSET_SHARDS * bit_words,), dtype=torch.int32
            )
            _union_bitset_fill_kernel[(rows,)](
                packed_i,
                counts_i,
                bitset,
                empty,
                rows,
                width,
                n_pages,
                int(packed_i.stride(0)),
                ID_MASK=PREFILL_ID_MASK,
                VALID_SHIFT=PREFILL_VALID_SHIFT,
                BLOCK_W=block_w,
                SHARDS=_BITSET_SHARDS,
                num_warps=1,
            )
            _union_bitset_merge_shards_kernel[((bit_words + 255) // 256,)](
                bitset,
                bit_words,
                SHARDS=_BITSET_SHARDS,
                BLOCK=256,
                num_warps=4,
            )
            compact_block = 4096
            num_tiles = (n_pages + compact_block - 1) // compact_block
            tile_counts = packed_i.new_empty((num_tiles,), dtype=torch.int32)
            _union_bitset_tile_counts_kernel[(num_tiles,)](
                bitset,
                tile_counts,
                n_pages,
                BLOCK=compact_block,
                num_warps=8,
            )
            _union_bitset_parallel_compact_kernel[(num_tiles,)](
                bitset,
                tile_counts,
                union_buf,
                n_union_t,
                cu_q,
                cu_k,
                n_pages,
                rows,
                int(region_size),
                num_tiles,
                BLOCK=compact_block,
                COUNT_BLOCK=_common.next_power_of_2(num_tiles),
                num_warps=8,
            )
    else:
        empty.fill_(1)
        # ``fill_`` rather than ``cu_q[0] = 0``: a host-scalar store is a
        # pageable 4-byte H2D copy, and such a copy waits for the whole stream.
        cu_q[:1].fill_(0)
        cu_q[1:2].fill_(rows)
        cu_k[:2].fill_(0)
        n_union_t[:1].fill_(0)
    return union_buf, cu_q, cu_k, empty, n_union_t


def union_pages_from_packed(
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    num_region_pages: int,
    *,
    region_size: int,
    block_table: torch.Tensor | None = None,
    regions_per_page: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed ``phys|valid<<24`` → ordered union pages and FA cu_seqlens.

    Returns ``(union_buf, cu_q, cu_k, empty, n_union_t)``. ``union_buf``
    has length ``num_region_pages``; the first ``n_union_t[0]`` entries
    are the sorted live page ids. ``cu_k[1]`` is the actual union K
    length on device. Does **not** D2H the compact count — callers that
    need a host ``U`` must ``copy_n_union_async`` and only wait after
    queuing device gather.
    """
    if packed_regions.ndim != 2:
        raise ValueError(
            f"packed_regions must be [Q, topk], got {tuple(packed_regions.shape)}"
        )
    if int(region_counts.numel()) < int(packed_regions.shape[0]):
        raise ValueError(
            f"region_counts length {int(region_counts.numel())} < "
            f"rows {int(packed_regions.shape[0])}"
        )
    union_buf, cu_q, cu_k, empty, n_union_t = _union_from_packed_triton(
        packed_regions, region_counts, num_region_pages, region_size
    )
    union_buf, cu_k, n_union_t = _d2d6_reorder_single(
        union_buf,
        cu_k,
        n_union_t,
        packed_regions,
        region_counts,
        num_region_pages,
        region_size,
        block_table,
        regions_per_page,
    )
    return union_buf, cu_q, cu_k, empty, n_union_t


def _grouped_union_from_packed_triton(
    packed: torch.Tensor,
    counts: torch.Tensor,
    row_owners: torch.Tensor,
    request_start_loc: torch.Tensor,
    num_region_pages: int,
    region_size: int,
    union_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = int(packed.shape[0])
    width = int(packed.shape[1]) if packed.ndim == 2 else 0
    num_requests = int(request_start_loc.numel()) - 1
    n_pages = int(num_region_pages)
    cap = int(union_capacity)
    packed_i = packed.contiguous().to(dtype=torch.int32)
    counts_i = counts.contiguous().to(dtype=torch.int32).reshape(-1)
    owners_i = row_owners.contiguous().to(dtype=torch.int32).reshape(-1)
    starts_i = request_start_loc.contiguous().to(dtype=torch.int32).reshape(-1)
    empty = packed_i.new_empty((rows,), dtype=torch.int32)
    union_buf = packed_i.new_empty((max(num_requests * cap, 1),), dtype=torch.int32)
    n_union_t = packed_i.new_empty((num_requests,), dtype=torch.int32)
    cu_q = packed_i.new_empty((num_requests + 1,), dtype=torch.int32)
    cu_k = packed_i.new_empty((num_requests + 1,), dtype=torch.int32)
    if rows > 0 and width > 0 and n_pages > 0 and num_requests > 0:
        block_w = _common.next_power_of_2(width)
        use_flag = width <= _FILL_FLAG_MAX_WIDTH
        if use_flag:
            live_stride = n_pages
            live_set = packed_i.new_zeros(
                (num_requests, live_stride), dtype=torch.int32
            )
            _grouped_union_flag_fill_kernel[(rows,)](
                packed_i,
                counts_i,
                owners_i,
                live_set,
                empty,
                rows,
                width,
                n_pages,
                num_requests,
                int(packed_i.stride(0)),
                ID_MASK=PREFILL_ID_MASK,
                VALID_SHIFT=PREFILL_VALID_SHIFT,
                BLOCK_W=block_w,
                num_warps=1,
            )
        else:
            live_stride = (n_pages + 31) // 32
            live_set = packed_i.new_zeros(
                (num_requests, live_stride), dtype=torch.int32
            )
            _grouped_union_bitset_fill_kernel[(rows,)](
                packed_i,
                counts_i,
                owners_i,
                live_set,
                empty,
                rows,
                width,
                n_pages,
                num_requests,
                int(packed_i.stride(0)),
                live_stride,
                ID_MASK=PREFILL_ID_MASK,
                VALID_SHIFT=PREFILL_VALID_SHIFT,
                BLOCK_W=block_w,
                num_warps=1,
            )
        _grouped_union_compact_kernel[(num_requests,)](
            live_set,
            union_buf,
            n_union_t,
            live_stride,
            n_pages,
            num_requests,
            cap,
            USE_FLAG=use_flag,
            BLOCK=4096,
            num_warps=8,
        )
        _grouped_union_cu_kernel[(1,)](
            starts_i,
            n_union_t,
            cu_q,
            cu_k,
            num_requests,
            int(region_size),
            num_warps=1,
        )
    else:
        empty.fill_(1)
        n_union_t.zero_()
        cu_q.copy_(starts_i)
        cu_k.zero_()
    return union_buf, cu_q, cu_k, empty, n_union_t


def grouped_union_pages_from_packed(
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    row_owners: torch.Tensor,
    request_start_loc: torch.Tensor,
    num_region_pages: int,
    *,
    region_size: int,
    union_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one ordered union and one FA sequence boundary per request.

    ``request_start_loc`` is the device-side ``[R+1]`` boundary array for the
    already request-major query rows. ``union_capacity`` is a host-proven upper
    bound for each request. The returned ``n_union_t`` has shape ``[R]`` and
    stays on device; ``cu_k`` is its device-side prefix sum in tokens.
    """
    if packed_regions.ndim != 2:
        raise ValueError(
            f"packed_regions must be [Q, topk], got {tuple(packed_regions.shape)}"
        )
    device = packed_regions.device
    if device.type != "cuda":
        raise ValueError(f"packed_regions must be on a CUDA device, got {device}")
    if packed_regions.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"packed_regions must be int32/int64, got {packed_regions.dtype}"
        )
    rows = int(packed_regions.shape[0])
    if int(region_counts.numel()) < rows:
        raise ValueError(
            f"region_counts length {int(region_counts.numel())} < rows {rows}"
        )
    if region_counts.device != device or region_counts.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"region_counts must be int32/int64 on {device}, got "
            f"{region_counts.dtype} on {region_counts.device}"
        )
    if int(row_owners.numel()) < rows:
        raise ValueError(f"row_owners length {int(row_owners.numel())} < rows {rows}")
    if row_owners.device != device or row_owners.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"row_owners must be int32/int64 on {device}, got "
            f"{row_owners.dtype} on {row_owners.device}"
        )
    if (
        request_start_loc.device != device
        or request_start_loc.ndim != 1
        or (request_start_loc.dtype not in (torch.int32, torch.int64))
    ):
        raise ValueError(
            f"request_start_loc must be a 1D int32/int64 tensor on {device}, "
            f"got shape={tuple(request_start_loc.shape)} "
            f"dtype={request_start_loc.dtype} device={request_start_loc.device}"
        )
    num_requests = int(request_start_loc.numel()) - 1
    if num_requests <= 0:
        raise ValueError(
            "request_start_loc must contain at least two entries (num_reqs "
            f"+ 1); got numel={int(request_start_loc.numel())}, "
            f"dtype={request_start_loc.dtype}, "
            f"device={request_start_loc.device}."
        )
    if int(union_capacity) <= 0:
        raise ValueError(f"union_capacity must be positive, got {int(union_capacity)}")
    return _grouped_union_from_packed_triton(
        packed_regions,
        region_counts,
        row_owners,
        request_start_loc,
        int(num_region_pages),
        int(region_size),
        int(union_capacity),
    )


def gather_union_kv(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    union_buf: torch.Tensor,
    n_union_t: torch.Tensor,
    *,
    region_size: int,
    max_union: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather union pages into contiguous ``[max_union * region_size, H, D]``.

    Reads ``n_union`` from device. Launch this *before* waiting on the
    compact-count D2H so the GPU stays busy in the former host-sync hole.
    """
    rs = int(region_size)
    cap = max(int(max_union), 1)
    hkv = int(k_view.shape[2])
    dim = int(k_view.shape[3])
    tokens = cap * rs
    k_out = k_view.new_empty((tokens, hkv, dim))
    v_out = v_view.new_empty((tokens, hkv, dim))
    # The trace uses 8-token regions. Split those tokens across CTAs
    # and avoid the old serial token/dimension loops for normal head dims.
    token_path = rs == 8 and 0 < dim <= 256
    if token_path:
        _gather_union_kv_token_kernel[(cap, (rs + 3) // 4)](
            k_view,
            v_view,
            union_buf,
            n_union_t.reshape(1),
            k_out,
            v_out,
            cap,
            rs,
            hkv,
            dim,
            int(k_view.shape[0]),
            int(k_view.stride(0)),
            int(k_view.stride(1)),
            int(k_view.stride(2)),
            int(v_view.stride(0)),
            int(v_view.stride(1)),
            int(v_view.stride(2)),
            int(k_out.stride(0)),
            int(k_out.stride(1)),
            BLOCK_D=64,
            num_warps=4,
        )
    else:
        _gather_union_kv_kernel[(cap,)](
            k_view,
            v_view,
            union_buf,
            n_union_t.reshape(1),
            k_out,
            v_out,
            cap,
            rs,
            hkv,
            dim,
            int(k_view.stride(0)),
            int(k_view.stride(1)),
            int(k_view.stride(2)),
            int(v_view.stride(0)),
            int(v_view.stride(1)),
            int(v_view.stride(2)),
            int(k_out.stride(0)),
            int(k_out.stride(1)),
            BLOCK_D=64,
            num_warps=4,
        )
    return k_out, v_out


def gather_grouped_union_kv(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    union_buf: torch.Tensor,
    n_union_t: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    region_size: int,
    union_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-request unions into the packed order described by ``cu_k``."""
    rs = int(region_size)
    cap = int(union_capacity)
    num_requests = int(n_union_t.numel())
    hkv = int(k_view.shape[2])
    dim = int(k_view.shape[3])
    total_capacity = max(num_requests * cap, 1)
    k_out = k_view.new_empty((total_capacity * rs, hkv, dim))
    v_out = v_view.new_empty((total_capacity * rs, hkv, dim))
    _gather_grouped_union_kv_kernel[(total_capacity,)](
        k_view,
        v_view,
        union_buf,
        n_union_t,
        cu_k,
        k_out,
        v_out,
        cap,
        rs,
        hkv,
        dim,
        int(k_view.stride(0)),
        int(k_view.stride(1)),
        int(k_view.stride(2)),
        int(v_view.stride(0)),
        int(v_view.stride(1)),
        int(v_view.stride(2)),
        int(k_out.stride(0)),
        int(k_out.stride(1)),
        num_requests,
        cap,
        BLOCK_D=64,
        num_warps=4,
    )
    return k_out, v_out


def apply_empty_rows(
    out: torch.Tensor,
    empty: torch.Tensor,
) -> None:
    """Zero rows whose compact mask is set.

    One Triton kernel on CUDA; a host loop over the mask otherwise. Not
    an Aten ``where`` / ``fill_`` chain.
    """
    if out.ndim != 3:
        raise ValueError(
            f"out must have shape [rows, heads, dim], got {tuple(out.shape)}"
        )
    rows = int(out.shape[0])
    if empty.device != out.device or int(empty.numel()) < rows:
        raise ValueError(
            "empty must have one entry per output row on the output device, "
            f"got shape={tuple(empty.shape)} device={empty.device}, "
            f"expected at least {rows} entries on {out.device}"
        )
    if rows == 0:
        return
    heads = int(out.shape[1])
    dim = int(out.shape[2])
    empty_i = empty.reshape(-1).to(dtype=torch.int32).contiguous()
    _apply_empty_rows_kernel[(rows,)](
        out,
        empty_i,
        rows,
        heads,
        dim,
        int(out.stride(0)),
        int(out.stride(1)) if out.ndim > 1 else 0,
        BLOCK=64,
        num_warps=1,
    )
