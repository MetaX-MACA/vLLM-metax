# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Build the paged-FA metadata that the sparse attention paths consume.

Both paths end in one shape -- ``(table, cu_q, cu_k, empty)`` for a varlen FA
call -- from two different packed-word layouts:

* decode words are ``start_token | phys << 32`` with a per-row cache length;
  ``decode_paged_fa_prep`` unpacks them as they are.
* prefill words are ``phys | valid << 24`` with every row exactly one full
  region; ``prefill_paged_fa_prep`` reads them straight out of the word, so the
  old re-pack into decode's layout is gone.

``step5_dsa.decode.attn_kernel`` and ``step5_dsa.sparse_gqa.prefill_mixed``
used to issue a chain of Aten kernels for this -- clamp, live mask, ``where``
into a block table, seqlens reduce, empty compare, ``clamp_min``, ``arange``,
``zeros``, ``cumsum``, ``contiguous``, ``zero_`` / ``fill_``. The FA kernel is
the real work; the rest was launch overhead on tiny shapes.

GPU path: one Triton CTA per row unpacks packed words into ``block_table`` /
``cu_q`` / ``cu_k`` / ``empty``. The workspace is cached per device so MetaX
``empty`` + ``fill_`` is paid once. Post-FA output handling for decode lives
next door in ``decode_attn_out``.
"""

from __future__ import annotations

import torch

from . import _common
from .. import envs

DECODE_PHYS_SHIFT = 32
#: Prefill packed region word: ``phys | valid << PREFILL_VALID_SHIFT``.
#: ``prefill_paged_fa_prep`` unpacks these straight out of the word instead of
#: re-encoding them into ``DECODE_PHYS_SHIFT`` form first.
PREFILL_VALID_SHIFT = 24
PREFILL_ID_MASK = (1 << PREFILL_VALID_SHIFT) - 1

from vllm.triton_utils import tl, triton

_PREP_DYNAMIC = (
    "batch",
    "width",
    "num_region_pages",
    "region_size",
    "stride_packed_row",
    "stride_table_row",
)
_PREP_ALIGN = (
    "packed_ptr",
    "counts_ptr",
    "kv_ptr",
    "table_ptr",
    "empty_ptr",
    "cu_q_ptr",
    "cu_k_ptr",
)
_PREP_ROWS_DYNAMIC = (
    "width",
    "num_region_pages",
    "region_size",
    "stride_packed_row",
    "stride_table_row",
)
_PREP_ROWS_ALIGN = (
    "packed_ptr",
    "counts_ptr",
    "kv_ptr",
    "table_ptr",
    "empty_ptr",
    "seqlen_ptr",
    "seqused_ptr",
)
# The serial prep loop exists for the one geometry the per-row kernel cannot
# take: rows wider than its block (it would not compile). It is *not* a
# small-batch fast path. A sweep over 180 (batch, width) shapes
# (``agent_workspace/fa_prep/REPORT.md``) found the crossing point is set by
# ``width``, not by ``batch``: the old ``batch >= 64`` rule sent 22/180 shapes
# down the serial path where the per-row kernel was up to 25x faster (48 rows x
# 4096 slots: 1.9 ms vs 77 us). Selecting per-row whenever it compiles costs at
# most 1.3x on the smallest geometries (32 rows x 32 slots: 65 us vs 50 us), so
# the branch key is the block width alone.
_PARALLEL_PREP_MAX_WIDTH = 4096
# ``width`` must stay below 2**16: the rows kernel packs the running full and
# partial counts into the two halves of one int32 scan.
_PARALLEL_PREP_MAX_COUNT = 1 << 16


@triton.jit(
    do_not_specialize=_PREP_DYNAMIC,
    do_not_specialize_on_alignment=(_PREP_DYNAMIC + _PREP_ALIGN),
)
def _fa_prep_serial_kernel(
    packed_ptr,
    counts_ptr,
    kv_ptr,
    table_ptr,
    empty_ptr,
    cu_q_ptr,
    cu_k_ptr,
    batch,
    width,
    num_region_pages,
    region_size,
    stride_packed_row,
    stride_table_row,
    PHYS_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
    PREFILL_WORDS: tl.constexpr = False,
    VALID_SHIFT: tl.constexpr = 0,
    ID_MASK: tl.constexpr = 0,
):
    # One CTA. Tuned for small batches (decode's handful of rows, a prefill
    # tail chunk): looping rows and prefixing cu_seqlens here beats a second
    # launch plus a seqlens buffer. The row kernel below takes large batches.
    if tl.program_id(0) != 0:
        return
    tl.store(cu_q_ptr, 0)
    tl.store(cu_k_ptr, 0)
    running = tl.full((), 0, tl.int32)
    mask64 = (tl.full((), 1, tl.int64) << PHYS_SHIFT) - 1
    zero64 = tl.full((), 0, tl.int64)
    rs64 = tl.full((), region_size, tl.int64)
    row = tl.full((), 0, tl.int32)
    while row < batch:
        count = tl.load(counts_ptr + row).to(tl.int32)
        slot = tl.arange(0, BLOCK_W)
        in_row = slot < width
        word = tl.load(
            packed_ptr + row * stride_packed_row + slot,
            mask=in_row,
            other=0,
        ).to(tl.int64)
        if PREFILL_WORDS:
            # Cache length is one full region and ``valid`` sits in the word:
            # going through ``start = region_size - valid`` and ``kv - start``
            # would only undo itself. Dead slots are negative; zeroing their
            # length lets the phys range check below reject them.
            valid64 = tl.minimum(tl.maximum(word >> VALID_SHIFT, zero64), rs64)
            valid64 = tl.where(word >= 0, valid64, zero64)
            phys = word & ID_MASK
        else:
            kv = tl.load(kv_ptr + row).to(tl.int64)
            start = word & mask64
            phys = (word >> PHYS_SHIFT) & mask64
            valid64 = tl.minimum(tl.maximum(kv - start, zero64), rs64)
        live = (
            in_row
            & (slot < count)
            & (valid64 > 0)
            & (phys >= 0)
            & (phys < num_region_pages)
        )
        # Paged FA truncates only the final page. Compact live full pages
        # first, preserving their order, then append the partial page.
        # Logical regions are distinct/aligned, so at most one can be
        # partial at a given kv_seqlen. Reject unrepresentable metadata.
        full = live & (valid64 == rs64)
        partial = live & (valid64 < rs64)
        full_count = tl.sum(full.to(tl.int32), axis=0)
        partial_count = tl.sum(partial.to(tl.int32), axis=0)
        full_rank = tl.cumsum(full.to(tl.int32), axis=0) - 1
        partial_rank = full_count + tl.cumsum(partial.to(tl.int32), axis=0) - 1
        rank = tl.where(full, full_rank, partial_rank)
        # Separate destinations for live pages and padding: no store races.
        tl.store(
            table_ptr + row * stride_table_row + slot,
            0,
            mask=in_row & (slot >= full_count + partial_count),
        )
        tl.store(
            table_ptr + row * stride_table_row + rank, phys.to(tl.int32), mask=live
        )
        seqlen = tl.sum(tl.where(live, valid64.to(tl.int32), 0), axis=0)
        is_empty = seqlen == 0
        tl.store(
            empty_ptr + row, tl.where(partial_count > 1, 2, tl.where(is_empty, 1, 0))
        )
        running = running + tl.where(is_empty, 1, seqlen)
        tl.store(cu_q_ptr + row + 1, row + 1)
        tl.store(cu_k_ptr + row + 1, running)
        row = row + 1


@triton.jit(
    do_not_specialize=_PREP_ROWS_DYNAMIC,
    do_not_specialize_on_alignment=(_PREP_ROWS_DYNAMIC + _PREP_ROWS_ALIGN),
)
def _fa_prep_rows_kernel(
    packed_ptr,
    counts_ptr,
    kv_ptr,
    table_ptr,
    empty_ptr,
    seqlen_ptr,
    seqused_ptr,
    width,
    num_region_pages,
    region_size,
    stride_packed_row,
    stride_table_row,
    PHYS_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
    PREFILL_WORDS: tl.constexpr = False,
    VALID_SHIFT: tl.constexpr = 0,
    ID_MASK: tl.constexpr = 0,
    HAS_SEQUSED: tl.constexpr = False,
    VIRTUAL_PAGE_GROUPS: tl.constexpr = 1,
):
    # Same per-row compaction as _fa_prep_serial_kernel, but one program
    # per row. cu_q/cu_k are left to _fa_prep_scan_kernel so prefill
    # does not serialize thousands of rows through a single CTA.
    #
    # ``HAS_SEQUSED`` writes the per-row cache length FA3's paged form reads
    # (empty rows get the dummy 1) instead, which is the whole of what the
    # grouped decode path needs: it launches one FA call per KV head and only
    # ever consumed ``seqused_k``. That drops the single-CTA scan.
    row = tl.program_id(0)
    slot = tl.arange(0, BLOCK_W)
    in_row = slot < width
    count = tl.load(counts_ptr + row).to(tl.int32)
    word = tl.load(
        packed_ptr + row * stride_packed_row + slot,
        mask=in_row,
        other=0,
    ).to(tl.int64)
    mask64 = (tl.full((), 1, tl.int64) << PHYS_SHIFT) - 1
    zero64 = tl.full((), 0, tl.int64)
    rs64 = tl.full((), region_size, tl.int64)
    if PREFILL_WORDS:
        # Cache length is one full region and ``valid`` sits in the word:
        # going through ``start = region_size - valid`` and ``kv - start``
        # would only undo itself. Dead slots are negative; zeroing their
        # length lets the phys range check below reject them.
        valid64 = tl.minimum(tl.maximum(word >> VALID_SHIFT, zero64), rs64)
        valid64 = tl.where(word >= 0, valid64, zero64)
        phys = word & ID_MASK
    else:
        kv = tl.load(kv_ptr + row).to(tl.int64)
        start = word & mask64
        phys = (word >> PHYS_SHIFT) & mask64
        valid64 = tl.minimum(tl.maximum(kv - start, zero64), rs64)
    live = (
        in_row
        & (slot < count)
        & (valid64 > 0)
        & (phys >= 0)
        & (phys < num_region_pages)
    )
    full = live & (valid64 == rs64)
    partial = live & (valid64 < rs64)
    # One scan instead of two: the low 16 bits carry the running full count and
    # the high 16 the running partial count, so a single ``tl.cumsum`` yields
    # both ranks. ``width <= _PARALLEL_PREP_MAX_WIDTH`` (4096) keeps either
    # count far from 2**16, so the halves never carry into each other -- the
    # launcher asserts that bound. Full pages still come first: ``full_rank``
    # counts only fulls and ``partial_rank`` starts after all of them.
    packed_i = full.to(tl.int32) | (partial.to(tl.int32) << 16)
    ranks = tl.cumsum(packed_i, axis=0)
    totals = tl.sum(packed_i, axis=0)
    full_count = totals & 0xFFFF
    partial_count = totals >> 16
    full_rank = (ranks & 0xFFFF) - 1
    partial_rank = full_count + (ranks >> 16) - 1
    rank = tl.where(full, full_rank, partial_rank)
    page_id = phys.to(tl.int32)
    padding_page = 0
    if VIRTUAL_PAGE_GROUPS > 1:
        # Rows are token-major (token, group). Map each validated physical
        # page into that group's single-head view, including the dummy page.
        padding_page = row % VIRTUAL_PAGE_GROUPS
        page_id = page_id * (region_size * VIRTUAL_PAGE_GROUPS) + padding_page
    tl.store(
        table_ptr + row * stride_table_row + slot,
        padding_page,
        mask=in_row & (slot >= full_count + partial_count),
    )
    tl.store(table_ptr + row * stride_table_row + rank, page_id, mask=live)
    seqlen = tl.sum(tl.where(live, valid64.to(tl.int32), 0), axis=0)
    is_empty = seqlen == 0
    tl.store(empty_ptr + row, tl.where(partial_count > 1, 2, tl.where(is_empty, 1, 0)))
    tl.store(seqlen_ptr + row, seqlen)
    if HAS_SEQUSED:
        # Same value the scan derives from ``seqlens`` (``where(0, 1, n)``),
        # so FA sees an identical ``seqused_k`` without the extra launch.
        tl.store(seqused_ptr + row, tl.maximum(seqlen, 1))


@triton.jit(
    do_not_specialize=["batch"],
)
def _fa_prep_scan_kernel(
    seqlens_ptr,
    cu_q_ptr,
    cu_k_ptr,
    batch,
    BLOCK_ROWS: tl.constexpr = 128,
):
    # Integer prefix sums preserve the serial result exactly, including
    # the dummy token for empty rows. Single CTA, chunked over rows, so any
    # batch works.
    if tl.program_id(0) != 0:
        return
    tl.store(cu_q_ptr, 0)
    tl.store(cu_k_ptr, 0)
    lanes = tl.arange(0, BLOCK_ROWS)
    running = tl.full((), 0, tl.int32)
    base = tl.full((), 0, tl.int32)
    while base < batch:
        rows = base + lanes
        active = rows < batch
        seqlens = tl.load(seqlens_ptr + rows, mask=active, other=0).to(tl.int32)
        lengths = tl.where(active, tl.where(seqlens == 0, 1, seqlens), 0)
        prefix = tl.cumsum(lengths, axis=0)
        tl.store(cu_q_ptr + rows + 1, rows + 1, mask=active)
        tl.store(cu_k_ptr + rows + 1, running + prefix, mask=active)
        running += tl.sum(lengths, axis=0)
        base += BLOCK_ROWS


# device -> (table_1d, seqlens, empty, cu_q, cu_k). Grow-only so MetaX
# empty+fill is paid once; every later decode overwrites the prefix it needs.
_PREP_WS: dict[
    tuple,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}

# Per-row cache length for the grouped decode path, grow-only and device-keyed
# like ``_PREP_WS`` so its pointer is stable across steps and graph captures.
_SEQUSED_WS: dict[tuple, torch.Tensor] = {}

# Graph replay uses captured addresses even after the active workspace grows.
# Keep only storage seen during capture; eager-only generations can be freed.
_CAPTURED_FA_META_STORAGE: dict[tuple, torch.UntypedStorage] = {}


def _retain_captured_workspace(*buffers: torch.Tensor) -> None:
    if not torch.cuda.is_current_stream_capturing():
        return
    for buf in buffers:
        storage = buf.untyped_storage()
        key = (buf.device.type, buf.device.index, storage.data_ptr())
        _CAPTURED_FA_META_STORAGE.setdefault(key, storage)


def _seqused_workspace(device: torch.device, batch: int) -> torch.Tensor:
    key = (device.type, device.index)
    buf = _SEQUSED_WS.get(key)
    if buf is None or buf.device != device or int(buf.numel()) < max(batch, 1):
        buf = torch.empty((max(batch, 1),), dtype=torch.int32, device=device)
        _SEQUSED_WS[key] = buf
    _retain_captured_workspace(buf)
    return buf[:batch]


def _prep_workspace(
    device: torch.device, batch: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    table_n = max(batch, 1) * max(width, 1)
    row_n = max(batch, 1)
    cu_n = max(batch, 1) + 1
    ws = _PREP_WS.get(key)
    if (
        ws is None
        or ws[0].device != device
        or int(ws[0].numel()) < table_n
        or int(ws[1].numel()) < row_n
        or int(ws[2].numel()) < row_n
        or int(ws[3].numel()) < cu_n
    ):
        table = torch.empty((table_n,), dtype=torch.int32, device=device)
        seqlens = torch.empty((row_n,), dtype=torch.int32, device=device)
        empty = torch.empty((row_n,), dtype=torch.int32, device=device)
        # ``cu_q`` is the identity prefix sum ``[0, 1, ...]`` for every batch, so
        # it is built once here instead of by the scan on every call: the grouped
        # decode path feeds it to FA as ``cu_seqlens_q`` and would otherwise pay
        # an ``arange`` launch per layer for a constant.
        cu_q = torch.arange(cu_n, dtype=torch.int32, device=device)
        cu_k = torch.empty((cu_n,), dtype=torch.int32, device=device)
        _PREP_WS[key] = (table, seqlens, empty, cu_q, cu_k)
        ws = _PREP_WS[key]
    table_1d, seqlens_buf, empty_buf, cu_q_buf, cu_k_buf = ws
    _retain_captured_workspace(*ws)
    if batch == 0:
        return (
            table_1d[:0].view(0, width),
            seqlens_buf[:0],
            empty_buf[:0],
            cu_q_buf[:1],
            cu_k_buf[:1],
        )
    table = (
        table_1d[: batch * width].view(batch, width)
        if width
        else table_1d[:0].view(batch, 0)
    )
    return (
        table,
        seqlens_buf[:batch],
        empty_buf[:batch],
        cu_q_buf[: batch + 1],
        cu_k_buf[: batch + 1],
    )


class NormalizedDecodeFAMeta(tuple):
    """Provenance marker for decode FA metadata already in prep form.

    ``(table, cu_q, cu_k, empty)``: full live pages, then the partial page.
    ``sparse_attention_decode`` rebuilds a plain tuple through
    ``decode_paged_fa_prep`` because that tuple cannot express a partial
    region that is not last. The fused converter already emits this
    normalized layout, so it wraps the workspace to skip that rebuild and
    its packed-word validation.
    """

    __slots__ = ()


class NormalizedGroupedDecodeFAMeta(tuple):
    """FA3 metadata for token-major two-head batches.

    The tuple is (virtual page table, cu_q, seqused_k, empty). Each page ID
    already includes the KV head and seqused_k includes FA's dummy token.
    """

    __slots__ = ()


def decode_fa_meta_workspace(
    device: torch.device, batch: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grow-only ``(table, seqlens, empty, cu_q, cu_k)`` for the fused path.

    Same device-keyed cache ``decode_paged_fa_prep`` uses, so a deployment
    that mixes both paths never keeps two sets of graph-stable buffers.
    """
    return _prep_workspace(device, batch, width)


def _paged_fa_prep_triton(
    packed: torch.Tensor,
    counts: torch.Tensor,
    kv_seqlens: torch.Tensor | None,
    *,
    region_size: int,
    num_region_pages: int,
    prefill_words: bool = False,
    seqused: bool = False,
    virtual_page_groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed words -> FA ``block_table``/cu_seqlens, shared by both phases.

    Only the word layout and how ``valid`` is obtained differ, and that is the
    ``prefill_words`` switch: decode words are ``start | phys << 32`` with the
    row's cache length in ``kv_seqlens``, prefill words are
    ``phys | valid << 24`` with the row's cache length equal to one full
    region. The two public entries below are just the two layouts.

    ``seqused`` returns the per-row cache length (``max(seqlen, 1)``, the dummy
    token included) in the third slot instead of the ``cu_k`` prefix sum. It is
    what the grouped decode path feeds FA: the per-row kernel already computes
    that value, so the returned metadata needs no single-CTA scan.
    """
    batch, width = (int(v) for v in packed.shape)
    packed_i = packed if packed.is_contiguous() else packed.contiguous()
    counts_i = counts.to(torch.int32).reshape(-1)
    if not counts_i.is_contiguous():
        counts_i = counts_i.contiguous()
    if prefill_words:
        # Prefill words carry ``valid`` themselves and every row's cache
        # length is one full region, so the kernel never loads ``kv``.
        kv_i = None
    else:
        assert kv_seqlens is not None
        kv_i = kv_seqlens.to(torch.int32).reshape(-1)
        if not kv_i.is_contiguous():
            kv_i = kv_i.contiguous()
    table, _seqlens, empty, cu_q, cu_k = _prep_workspace(packed_i.device, batch, width)
    # Dummy pointer when the kernel will not dereference it.
    seqused_buf = _seqused_workspace(packed_i.device, batch) if seqused else _seqlens
    if batch == 0:
        # ``fill_`` rather than ``cu_q[0] = 0``: a host-scalar store is a
        # pageable 4-byte H2D copy, and such a copy waits for the whole stream.
        cu_q[:1].fill_(0)
        cu_k[:1].fill_(0)
        return table, cu_q, seqused_buf, empty
    block_w = _common.next_power_of_2(max(width, 1))
    if width >= _PARALLEL_PREP_MAX_COUNT:
        # The rows kernel's single int32 scan carries the running full count in
        # the low 16 bits and the partial count in the high 16; a wider row
        # would carry between them.
        raise ValueError(
            "paged FA prep needs fewer than "
            f"{_PARALLEL_PREP_MAX_COUNT} region slots per row, got {width}"
        )
    if prefill_words and block_w > _PARALLEL_PREP_MAX_WIDTH:
        # Both fallbacks are worse than failing here. The serial kernel would
        # push every row through one CTA (a cliff, not a slow path), and the
        # per-row kernel cannot take a BLOCK_W this wide either -- it keeps a
        # handful of BLOCK_W-long int64 vectors live, which overruns the
        # per-thread local memory budget and would not compile.
        raise ValueError(
            "prefill paged FA needs at most "
            f"{_PARALLEL_PREP_MAX_WIDTH} region slots per row, got {width} "
            f"(BLOCK_W={block_w}); raise _PARALLEL_PREP_MAX_WIDTH or split "
            "the row across several programs"
        )
    if block_w <= _PARALLEL_PREP_MAX_WIDTH:
        _fa_prep_rows_kernel[(batch,)](
            packed_i,
            counts_i,
            kv_i,
            table,
            empty,
            _seqlens,
            seqused_buf,
            width,
            int(num_region_pages),
            int(region_size),
            int(packed_i.stride(0)),
            int(table.stride(0)),
            PHYS_SHIFT=DECODE_PHYS_SHIFT,
            BLOCK_W=block_w,
            PREFILL_WORDS=prefill_words,
            VALID_SHIFT=PREFILL_VALID_SHIFT,
            ID_MASK=PREFILL_ID_MASK,
            HAS_SEQUSED=seqused,
            VIRTUAL_PAGE_GROUPS=virtual_page_groups,
            num_warps=8 if block_w >= 2048 else 4,
        )
        if not seqused:
            _fa_prep_scan_kernel[(1,)](
                _seqlens,
                cu_q,
                cu_k,
                batch,
                BLOCK_ROWS=128,
                num_warps=4,
            )
    else:
        if seqused:
            # Only the per-row kernel stores the per-row length; the serial one
            # folds every row into cu_k. Grouped decode never gets here (its
            # row is one page list, far under the cap), so fail loudly instead
            # of silently handing FA a stale ``seqused_k``.
            raise ValueError(
                "per-row seqused needs the per-row prep kernel, but width "
                f"{width} exceeds {_PARALLEL_PREP_MAX_WIDTH} slots"
            )
        _fa_prep_serial_kernel[(1,)](
            packed_i,
            counts_i,
            kv_i,
            table,
            empty,
            cu_q,
            cu_k,
            batch,
            width,
            int(num_region_pages),
            int(region_size),
            int(packed_i.stride(0)),
            int(table.stride(0)),
            PHYS_SHIFT=DECODE_PHYS_SHIFT,
            BLOCK_W=block_w,
            PREFILL_WORDS=prefill_words,
            VALID_SHIFT=PREFILL_VALID_SHIFT,
            ID_MASK=PREFILL_ID_MASK,
            num_warps=4 if block_w >= 256 else 1,
        )
    # Device-side assertion: no host synchronization, including CUDA graphs.
    # empty==2 is reserved for metadata paged FA cannot represent. The tail is
    # three extra launches (~40 us on C600-U, over half of a decode prep), so it
    # is opt-in; ``empty == 2`` still marks those rows and the post-FA scatter
    # zeroes them either way.
    if envs.VLLM_METAX_STEP5_PREP_DEVICE_ASSERT:
        torch._assert_async(
            (empty <= 1).all(),
            "paged FA requires at most one live partial region per row",
        )
    return table, cu_q, seqused_buf if seqused else cu_k, empty


@triton.jit
def _prefill_history_kernel(
    history,
    positions,
    pages,
    owners,
    out,
    used,
    empty,
    stride,
    num_pages,
    K: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    REGIONS_PER_PAGE: tl.constexpr,
    REGIONS_PER_BLOCK: tl.constexpr,
    BLOCK_PITCH: tl.constexpr,
    REGION_PITCH: tl.constexpr,
    ID_MASK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(positions + row)
    current = tl.maximum(pos // REGION_SIZE, 0)
    slots = tl.arange(0, K)
    words = tl.load(history + row * K + slots)
    ids = words & ID_MASK
    # Only completed regions participate in TopK. Preserve their order and
    # compact invalid pages before appending the sole possible partial page.
    live = (slots < current) & (words > ID_MASK) & (ids < num_pages)
    rank = tl.cumsum(live.to(tl.int32), axis=0) - 1
    count = tl.sum(live.to(tl.int32), axis=0)
    dst = out + row * (K + 1)
    owner = tl.load(owners + row)
    page = tl.load(pages + owner * stride + current // REGIONS_PER_PAGE)
    last = page * REGIONS_PER_PAGE + current % REGIONS_PER_PAGE
    valid = (pos >= 0) & (page >= 0) & (last < num_pages)
    physical = (ids // REGIONS_PER_BLOCK) * BLOCK_PITCH + (
        ids % REGIONS_PER_BLOCK
    ) * REGION_PITCH
    tail = (last // REGIONS_PER_BLOCK) * BLOCK_PITCH + (
        last % REGIONS_PER_BLOCK
    ) * REGION_PITCH
    tl.store(dst + rank, physical, mask=live)
    tl.store(dst + count, tl.where(valid, tail, 0))
    tl.store(dst + slots + 1, 0, mask=slots >= count)
    length = count * REGION_SIZE + tl.where(valid, pos % REGION_SIZE + 1, 0)
    tl.store(used + row, tl.maximum(length, 1))
    tl.store(empty + row, (length == 0).to(tl.int32))


def prefill_history_fa3(
    history: torch.Tensor,
    positions: torch.Tensor,
    pages: torch.Tensor,
    owners: torch.Tensor,
    *,
    region_size: int,
    regions_per_page: int,
    num_pages: int,
    page_layout: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build FA3 metadata directly from full history and the current position."""
    rows, k = history.shape
    table, used, empty, cu_q, _ = _prep_workspace(history.device, rows, k + 1)
    _prefill_history_kernel[(rows,)](
        history.contiguous(),
        positions.contiguous(),
        pages,
        owners.contiguous(),
        table,
        used,
        empty,
        pages.stride(0) if pages.shape[0] > 1 else 0,
        num_pages,
        k,
        region_size,
        regions_per_page,
        *page_layout,
        PREFILL_ID_MASK,
        num_warps=4,
    )
    return table, cu_q, used, empty


def prefill_paged_fa_prep(
    packed: torch.Tensor,
    counts: torch.Tensor,
    *,
    region_size: int,
    num_region_pages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FA ``block_table``/cu_seqlens straight from prefill packed words.

    Same contract and same output tuple ``(table, cu_q, cu_k, empty)`` as
    :func:`decode_paged_fa_prep`, but the words keep the prefill layout
    ``phys | valid << PREFILL_VALID_SHIFT`` and every row's cache length is one
    full region, so the kernel reads ``valid`` out of the word instead of
    ``kv - start``. Re-encoding them into decode's ``start | phys << 32`` form
    only for the kernel to unpack again cost eleven launches per layer;
    ``docs/step5_fa2_fa3_path_opt/PLAN.md`` 5 has the trace numbers.

    ``packed`` is ``[batch, width]`` with ``batch`` query rows (one FA sequence
    each), negative words meaning empty slots.
    """
    if packed.ndim != 2:
        raise ValueError(f"packed must be [batch, width], got {tuple(packed.shape)}")
    batch = int(packed.shape[0])
    if int(counts.numel()) < batch:
        raise ValueError(f"counts length {int(counts.numel())} < batch {batch}")
    return _paged_fa_prep_triton(
        packed,
        counts,
        None,
        region_size=int(region_size),
        num_region_pages=int(num_region_pages),
        prefill_words=True,
    )


def decode_paged_fa_prep(
    packed: torch.Tensor,
    counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    region_size: int,
    num_region_pages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack decode packed words into FA ``block_table`` / cu_seqlens.

    Packed word is ``start_token | phys << 32``. ``valid`` is
    ``clamp(kv_seqlen - start, 0, region_size)``. Live full pages are
    stably compacted before the unique partial page, regardless of input
    slot order. Multiple live partial pages are rejected: one paged FA
    sequence cannot represent them. Distinct aligned logical regions
    naturally satisfy this requirement. Empty rows (no live
    tokens) get dummy ``seqlen=1`` so FA can launch the full batch
    without a host compact, and ``empty[row]=1`` so the post-FA scatter
    can zero them.

    Returns ``(table, cu_q, cu_k, empty)``. ``empty`` is int32 0/1.

    Phase names the word layout, not who calls it: this entry takes decode
    words, :func:`prefill_paged_fa_prep` takes prefill words. Both run the
    same three kernels below and pick the same small-batch / wide-row branch.
    """
    if packed.ndim != 2:
        raise ValueError(f"packed must be [batch, width], got {tuple(packed.shape)}")
    batch = int(packed.shape[0])
    if int(counts.numel()) < batch or int(kv_seqlens.numel()) < batch:
        raise ValueError(
            f"counts/kv_seqlens length "
            f"{int(counts.numel())}/{int(kv_seqlens.numel())} < batch {batch}"
        )
    return _paged_fa_prep_triton(
        packed,
        counts,
        kv_seqlens,
        region_size=region_size,
        num_region_pages=num_region_pages,
    )


def decode_paged_fa_seqused(
    packed: torch.Tensor,
    counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    region_size: int,
    num_region_pages: int,
    virtual_page_groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode prep for the grouped path: ``(table, cu_q, seqused, empty)``.

    Same words, same block table and the same ``empty`` rows as
    :func:`decode_paged_fa_prep`, but the third slot is the per-row cache
    length FA3's paged form reads (``max(seqlen, 1)``, so empty rows keep FA's
    dummy token) instead of the ``cu_k`` prefix sum.

    That is the whole difference: the grouped decode path launches one FA call
    per KV head and only ever consumed ``seqused_k = cu_k[1:] - cu_k[:-1]``, so
    the single-CTA ``_fa_prep_scan_kernel`` that turns ``seqlens`` into a prefix
    sum was running purely to be differenced again. The per-row kernel already
    computes the length, so it stores it directly and one launch per layer goes
    away. ``cu_q`` is the workspace's constant ``arange``, so it costs nothing
    either.

    When folding KV groups into the FA batch, ``virtual_page_groups``
    remaps each page for its token-major group after checking the physical ID.
    ``num_region_pages`` is still the physical page count.
    """
    if packed.ndim != 2:
        raise ValueError(f"packed must be [batch, width], got {tuple(packed.shape)}")
    batch = int(packed.shape[0])
    if int(counts.numel()) < batch or int(kv_seqlens.numel()) < batch:
        raise ValueError(
            f"counts/kv_seqlens length "
            f"{int(counts.numel())}/{int(kv_seqlens.numel())} < batch {batch}"
        )
    return _paged_fa_prep_triton(
        packed,
        counts,
        kv_seqlens,
        region_size=region_size,
        num_region_pages=num_region_pages,
        seqused=True,
        virtual_page_groups=virtual_page_groups,
    )
