# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Paged CSA summary update: Triton kernels, shared state, and model wiring.

The kernels own the once-per-step and per-layer work that turns the indexer's
``index_k`` / ``index_z`` into the paged CSA summary cache:

* ``_csa_seq_reset_kernel`` -- drop a request's ring bookkeeping when its
  sequence does not continue on this slot;
* ``_csa_scan_kernel`` -- map rows to (request, offset, window, region), decide
  activation-vs-staging per region, enqueue the activation work list, close
  staged regions;
* ``_csa_advance_kernel`` -- roll each request's ring forward after the scan;
* ``_csa_mark_provisional_kernel`` -- speculative-decoding row marking;
* ``_csa_stage_kernel`` -- per layer: copy staging rows into ``pending`` and
  clear a restarted region's cache row.

The wheel writes each closed region's summary straight into ``mean_cache[dst]``.
There is no scratch buffer and no scatter kernel.

``PagedCSAState`` is layer-invariant (slot ownership and generations are
properties of the token stream, not of a layer); ``PagedCSALayerState`` holds
the only per-layer buffer, the raw carried rows.

The second half of this module is what the model path needs around the
kernels:

* a per-workspace/virtual-engine registry for the ONE ``PagedCSAState`` every
  DSA layer shares;
* the once-per-step sequence (begin, preprocess), placed in the
  ``runtime_layout is None`` block of ``_maybe_update_summary_cache`` -- the
  only step-once site inside the attention forward, graph-capturable because
  the first CSA layer records it and replay re-runs it once per step;
* the per-layer update; the layout contract flag is consumed once per step
  after preprocess;
* page-recycle handling for the scheduler-side reset. Nothing is retired: the
  staging key is the request id recovered from ``query_start_loc`` and a
  recycled page's old tenant is being torn down, so its rows are unreachable
  to the new owner.

  KNOWN LIMITATION: a recycled page can still hand a departed tenant's
  *carried* window claim to the next tenant of the same region, which then
  closes a window holding the old tenant's staged rows. Step5 PD/fake connectors
  address this with CSABatchStateTracker before forward: they permute carried
  state by request ID and clear new/retired slots. Other callers must preserve
  batch-slot ownership themselves.

There is a single CSA update path, for verifier rows as well: paged always owns the summary update (see ``_csa_mark_provisional_kernel`` for
how a region a draft row completed is published in the very step that needs
it: the close fires on the eighth row, draft or committed, with no
certification pass and no region-level mark).
"""

from __future__ import annotations

import inspect
import logging

import torch

from .summary_layout import summary_write_view

REGION_BLOCK_SIZE = 8
PROXY_DIM = 256

# --- CSA summary compression -------------------------------------------------
# ``deep_gemm.bf16_csa_compress_region`` is the operator group's wheel and the
# platform parity baseline (upstream-of-upstream: ``inference/kernel.py`` with
# the official ``csa_compact_update_sm90_gqa`` semantics). It is the only
# implementation: a box without the wheel has no CSA compressor at all.
#
# ``request_slot`` passes each entry's physical-region id as
# ``summary_fp8_offsets``, so the wheel writes ``mean_cache[dst]`` in place.
# Nothing is allocated inside the call, so it stays CUDA-graph capturable.
# ``fast_math`` is pinned False: the wheel defaults it True, and that path is
# not the byte-exact baseline. The fp32 leg is off. An entry with
# ``count <= 0`` is skipped by the wheel, which is why a dead ``dec_dst == -1``
# is never resolved.

_WHEEL_IMPL: object = None
_WHEEL_ERR: str | None = None
_WHEEL_TRIED = False
_WHEEL_READY = False


def _compress_wheel():
    """Resolve ``deep_gemm.bf16_csa_compress_region``; ``None`` when absent.

    ``_WHEEL_ERR`` carries why the lookup failed, so the caller can report the
    real cause (missing package vs. package without the symbol).
    """
    global _WHEEL_IMPL, _WHEEL_ERR, _WHEEL_TRIED
    if not _WHEEL_TRIED:
        _WHEEL_TRIED = True
        try:
            import deep_gemm
        except Exception as exc:
            _WHEEL_ERR = f"import deep_gemm raised {type(exc).__name__}: {exc}"
            return None
        _WHEEL_IMPL = getattr(deep_gemm, "bf16_csa_compress_region", None)
        if _WHEEL_IMPL is None:
            _WHEEL_ERR = (
                "deep_gemm is importable from "
                f"{getattr(deep_gemm, '__file__', '<unknown>')} but exposes no "
                "bf16_csa_compress_region"
            )
    return _WHEEL_IMPL


def compress_regions(
    index_k,
    index_z,
    token_start,
    token_count,
    summary_fp8,
    summary_fp8_offsets,
) -> None:
    """Write each entry at ``summary_fp8[summary_fp8_offsets[i]]``.

    ``summary_fp8`` is the paged cache viewed as ``[n_reg, heads, proxy_dim]``.
    The wheel skips entries whose ``count <= 0``, which is why a dead
    ``dec_dst == -1`` is never resolved.
    """
    global _WHEEL_READY
    fn = _compress_wheel()
    if fn is None:
        raise RuntimeError(
            "Step5 CSA summary compression: deep_gemm.bf16_csa_compress_region "
            "is unavailable, so every DSA layer's CSA summary write will fail.\n"
            f"  cause: {_WHEEL_ERR}\n"
            f"  call: entries={int(token_start.numel())} "
            f"index_k={tuple(index_k.shape)} {index_k.dtype} on "
            f"{index_k.device}, index_z={tuple(index_z.shape)}, "
            f"region_block_size={REGION_BLOCK_SIZE}, proxy_dim={PROXY_DIM}\n"
            '  Verify with: python -c "import deep_gemm; '
            "print(deep_gemm.__file__, "
            "hasattr(deep_gemm, 'bf16_csa_compress_region'))\""
        )
    if not _WHEEL_READY:
        params = inspect.signature(fn).parameters
        missing = [
            name
            for name in (
                "return_summary_fp32",
                "summary_fp32_offsets",
                "summary_fp8_offsets",
            )
            if name not in params
        ]
        if missing:
            raise RuntimeError(
                "deep_gemm.bf16_csa_compress_region is too old for direct "
                f"write; missing kwargs: {', '.join(missing)}"
            )
        _WHEEL_READY = True
    fn(
        index_k,
        index_z,
        token_start,
        token_count,
        REGION_BLOCK_SIZE,
        summary_fp32=None,
        summary_fp8=summary_fp8,
        fast_math=False,
        return_summary_fp32=False,
        summary_fp32_offsets=None,
        summary_fp8_offsets=summary_fp8_offsets,
        backend="maca_c",
    )


# Binary-search unroll, kept independent of runtime batch size (mirrors
# decode_summary_layout._SEARCH_STEPS): one variant covers up to 4095 requests.
_SEARCH_STEPS = 12
# ``step_min_pos`` preload: larger than any position, so a request that fed no row this
# step reports no start position. Only the *min* accumulator uses it -- a max accumulator
# needs ``-1``, or ``atomic_max`` leaves the sentinel standing.
_NO_POSITION = 1 << 30

from vllm.triton_utils import tl, triton


@triton.jit
def _summary_output_offsets_kernel(
    act_dst,
    act_count,
    dec_dst,
    dec_count,
    act_out,
    dec_out,
    ACT: tl.constexpr,
    DEC: tl.constexpr,
    SPP: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    act_valid = offsets < ACT
    region = tl.load(act_dst + offsets, act_valid, other=-1).to(tl.int64)
    count = tl.load(act_count + offsets, act_valid, other=0)
    physical = (region // SPP) * PAGE_ROWS + region % SPP
    tl.store(
        act_out + offsets,
        tl.where((count > 0) & (region >= 0), physical, -1),
        act_valid,
    )
    dec_offset = offsets - ACT
    dec_valid = (dec_offset >= 0) & (dec_offset < DEC)
    region = tl.load(dec_dst + dec_offset, dec_valid, other=-1).to(tl.int64)
    count = tl.load(dec_count + dec_offset, dec_valid, other=0)
    physical = (region // SPP) * PAGE_ROWS + region % SPP
    tl.store(
        dec_out + dec_offset,
        tl.where((count > 0) & (region >= 0), physical, -1),
        dec_valid,
    )


# ------------------------------------------------------------------------
# Step-once, BEFORE the scan: drop a request's ring bookkeeping when its sequence
# does not continue on this slot. ``req`` is the batch position (recovered from
# query_start_loc) and home_L / cur_win / the window tables / pending are indexed by
# it, but neither begin_step nor page recycle clears them -- they persist across
# steps for a live sequence. When request A finishes and request B lands on the same
# slot, B would otherwise inherit A's tables. With the region mark gone those tables
# are what the staging decision reads (a row of a region this request never claimed
# is an inherited prefix suffix and is discarded), so a stale table no longer merely
# misfires a closure -- it can misclassify B's own rows.
#
# Continuity is the test, and it is exact rather than a proxy. Positions inside one
# sequence are contiguous and strictly increasing, so the request's first fed position
# this step is the previous step's last position plus one -- across prefill into
# decode as well, which is exactly the transition where the tail region's claim has to
# survive. Anything else is a different sequence, or the same one resumed from a
# prefix hit, and both want the tables cleared. This replaces the old "a fed row at
# position 0" test, which missed every prefix-cache start (no position-0 row is ever
# fed there) and left that hole for the certification gap bound to paper over.
# ------------------------------------------------------------------------
@triton.jit
def _csa_seq_reset_kernel(
    token_valid_ptr,
    token_positions_ptr,
    flat_slot_ptr,
    query_start_loc_ptr,
    last_start_ptr,
    last_pos_ptr,
    home_L_ptr,
    cur_win_ptr,
    win_seen0_ptr,
    win_region_ptr,
    num_reqs,
    WINDOW: tl.constexpr,
    REGION: tl.constexpr,
):
    # One program per request: a request's rows are ordered, so its first row carries
    # its smallest position this step.
    req = tl.program_id(0).to(tl.int32)
    if req >= num_reqs:
        return
    # The ring tables are keyed by the request id recovered from
    # query_start_loc: a live sequence keeps its batch position while it stays
    # in the batch, and the ring state it left behind is still its own.
    slot = req
    row = tl.load(query_start_loc_ptr + req).to(tl.int32)
    if tl.load(token_valid_ptr + row) == 0:
        return
    pos = tl.load(token_positions_ptr + row).to(tl.int32)
    # A continuation starts within the range the previous step's own rows spanned:
    # ``[last_start, last_pos + 1]``. A rejection pulls the start back (the rejected
    # drafts are re-fed), never forward past ``last_pos + 1``; single-row decode starts
    # exactly at ``last_pos + 1``. Anything else is a different sequence on this slot,
    # or the same one resumed past a cached prefix.
    last_start = tl.load(last_start_ptr + slot)
    last_pos = tl.load(last_pos_ptr + slot)
    if (pos >= last_start) & (pos <= last_pos + 1):
        # Rejection can rewind across a region boundary. The physical claim
        # identifies which of the two retained windows owns the re-fed row.
        phys = tl.load(flat_slot_ptr + row).to(tl.int32)
        for w in range(WINDOW):
            if (phys >= 0) & (tl.load(win_region_ptr + slot * WINDOW + w) == phys):
                tl.store(home_L_ptr + slot, pos // REGION)
                tl.store(cur_win_ptr + slot, w)
        return
    tl.store(home_L_ptr + slot, -1)
    tl.store(cur_win_ptr + slot, 0)
    for w in range(WINDOW):
        tl.store(win_seen0_ptr + slot * WINDOW + w, 0)
        tl.store(win_region_ptr + slot * WINDOW + w, -1)


# ------------------------------------------------------------------------
# Step-once: map rows to (request, offset, window, region), decide the
# activation-vs-staging path per region, enqueue the activation work list, and
# close staged regions. Layer-invariant, so the whole model pays it once.
# ------------------------------------------------------------------------
@triton.jit
def _csa_scan_kernel(
    row_region_ptr,
    row_off_ptr,
    row_win_ptr,
    row_req_ptr,
    row_stage_ptr,
    token_valid_ptr,
    token_positions_ptr,
    flat_slot_ptr,
    reset_slots_ptr,
    query_start_loc_ptr,
    row_prov_ptr,
    win_seen0_ptr,
    win_region_ptr,
    home_L_ptr,
    cur_win_ptr,
    step_maxL_ptr,
    step_min_pos_ptr,
    step_max_pos_ptr,
    act_start_ptr,
    act_count_ptr,
    act_dst_ptr,
    act_n_ptr,
    dec_count_ptr,
    dec_dst_ptr,
    contract_ok_ptr,
    n_rows,
    n_reg,
    num_reqs,
    n_slots,
    REGION: tl.constexpr,
    WINDOW: tl.constexpr,
    PROV: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    """One program per token row.

    Reads only per-step INPUT tensors (flat_slot/token_valid/positions/reset and
    the already-stamped row_prov), plus the window tables it also writes, so no
    program depends on another's *decisions*: the activation-membership test
    looks at the eight neighbouring rows but takes their values from inputs, not
    from anything this launch writes.

    The one intra-launch dependency is a window's ``off == 0`` claim feeding its
    ``off == REGION - 1`` closure, and that pair can only coexist in a step that
    holds a whole region's eight rows. Such a region is either fully committed
    (the activation path, which never touches the window tables) or it contains a
    draft -- and with ``num_speculative_tokens + 1 <= REGION`` a verifier step
    feeds at most ``REGION`` rows, so only the boundary case ``k == REGION - 1``
    can put a draft and the closure in one launch. That case is out of scope here
    (it also needs a region-sized ``reorder_batch_threshold``); for ``k <= 6`` the
    claim and the closure are always in different steps.
    """
    row = tl.program_id(0).to(tl.int32)
    if row >= n_rows:
        return
    if tl.load(token_valid_ptr + row) == 0:
        tl.store(row_region_ptr + row, -1)
        tl.store(row_stage_ptr + row, 0)
        return

    # request id = upper_bound(query_start_loc, row) - 1, clamped.
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), num_reqs, tl.int32)
    for _ in range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        mid_val = tl.load(query_start_loc_ptr + mid).to(tl.int32)
        go_right = (mid_val <= row).to(tl.int32)
        lo = tl.where(go_right == 1, mid + 1, lo)
        hi = tl.where(go_right == 1, hi, mid)
    req = tl.maximum(lo - 1, 0)
    req = tl.minimum(req, num_reqs - 1)
    sreq = req

    phys = tl.load(flat_slot_ptr + row).to(tl.int32)
    if (phys < 0) | (phys >= n_reg):
        tl.store(row_region_ptr + row, -1)
        tl.store(row_stage_ptr + row, 0)
        return

    position = tl.load(token_positions_ptr + row).to(tl.int32)
    off = position % REGION
    base = position - off
    L = base // REGION
    # Role-based window: the region the request is carrying (== home_L) uses the
    # active window cur_win; any other region touched this step (one newly
    # started) uses the other window. Two windows cover head-completing + tail,
    # for any chunk size. Reads only; home_L/cur_win are advanced after the step.
    home_L = tl.load(home_L_ptr + sreq)
    cw = tl.load(cur_win_ptr + sreq)
    win = tl.where(L == home_L, cw, cw ^ 1)
    # Prefix-replay suffix row: a row of a region this request is not filling. A full
    # prefix hit leaves the scheduler recomputing only the tail token(s) of an
    # already-stored region; its offset-0 row is gone for good, so the region can never
    # close here and the stored bytes are already correct -- staging the row would only
    # write pending offsets that no close will ever read.
    #
    # The window claim is the test, and it has to be read race-free. A region that
    # starts in this very launch has its offset-0 row among our siblings, and that row
    # writes these tables in this launch, so such a region is never judged here: only a
    # region carried over from an earlier step is, and its claim was written by that
    # earlier launch. A row of a region the request is still filling keeps the claim,
    # which is what makes a mid-region continuation and the re-fed rows of a region
    # that just closed provisionally take the staging path and land corrected bytes.
    first_pos = tl.load(token_positions_ptr + tl.load(query_start_loc_ptr + req))
    if (
        (off != 0)
        and (base < first_pos)
        and (tl.load(win_region_ptr + sreq * WINDOW + win) != phys)
    ):
        tl.store(row_region_ptr + row, -1)
        tl.store(row_stage_ptr + row, 0)
        return
    tl.atomic_max(step_maxL_ptr + sreq, L)
    # Largest position this request feeds this step. The advance kernel folds it into
    # last_pos, which the sequence gate compares against next step's first position.
    tl.atomic_max(step_max_pos_ptr + sreq, position)
    # Smallest position this request feeds this step, over the rows that carry
    # summary work -- a discarded replay suffix row (above) is not one.
    tl.atomic_min(step_min_pos_ptr + sreq, position)
    tl.store(row_region_ptr + row, phys)
    tl.store(row_off_ptr + row, off)
    tl.store(row_win_ptr + row, win)
    # The request id, so stage/compress read the owner's rows.
    tl.store(row_req_ptr + row, sreq)

    # Is this region fully present in this step's activations as one committed,
    # contiguous, in-order eight-row run? Test the eight rows [row-off, row-off+8)
    # against input arrays; every row of the region computes the same answer.
    r0 = row - off
    tokens = tl.arange(0, REGION)
    idx = r0 + tokens
    span_ok = (idx >= 0) & (idx < n_rows)
    span_valid = tl.load(token_valid_ptr + idx, mask=span_ok, other=0)
    span_region = tl.load(flat_slot_ptr + idx, mask=span_ok, other=-1).to(tl.int32)
    span_pos = tl.load(token_positions_ptr + idx, mask=span_ok, other=-1).to(tl.int32)
    want_pos = base + tokens
    span_prov = tl.load(row_prov_ptr + idx, mask=span_ok, other=0).to(tl.int32)
    ordered = (span_region == phys) & (span_pos == want_pos) & (span_valid != 0)
    if PROV:
        committed_run = ordered & (span_prov == 0)
    else:
        committed_run = ordered
    # A lane outside the row stream (span_ok False) is an ABSENT row, so it must
    # break the run -- default the masked lanes to 0, never 1, or a lone offset-0
    # row would look like a complete region and skip staging.
    act_sourced = tl.min(tl.where(span_ok, committed_run.to(tl.int32), 0)) == 1

    if act_sourced:
        tl.store(row_stage_ptr + row, 0)
        # The offset-0 row is the unique queue entry for the eight-row run.
        if off == 0:
            # Sanity: reset_slots must name this region exactly on offset 0.
            rs = tl.load(reset_slots_ptr + row).to(tl.int32)
            if rs != phys:
                tl.store(contract_ok_ptr, 0)
            at = tl.atomic_add(act_n_ptr, 1)
            tl.store(act_start_ptr + at, row)
            tl.store(act_count_ptr + at, REGION)
            tl.store(act_dst_ptr + at, phys)
        return

    # Staging path.
    tl.store(row_stage_ptr + row, 1)
    slot = sreq * WINDOW + win
    if slot >= n_slots:
        # WINDOW must bound a request's open regions; overflow is a config error.
        tl.store(contract_ok_ptr, 0)
        return
    if off == 0:
        # Fresh fill of this region in this window: claim it.
        tl.store(win_seen0_ptr + slot, 1)
        tl.store(win_region_ptr + slot, phys)
    elif off == REGION - 1:
        is_prov = tl.load(row_prov_ptr + row).to(tl.int32) if PROV else 0
        already = tl.load(win_seen0_ptr + slot)
        # Publish the region whose off-0 this request fed, draft row or not: the
        # reader in this very step is entitled to it (see the module docstring), and
        # a draft is enough because the queries that consume the summary are exactly
        # the ones whose logits the rejection sampler keeps.
        #
        # A committed row closes the region -- nothing further can arrive for it, so
        # the window is released. A provisional row leaves the claim in place: the
        # re-fed rows of this region restage, and a later re-close at this offset
        # after a rejection publishes the corrected bytes. That self-heal is the
        # whole reason the claim outlives a provisional close.
        if already != 0:
            tl.store(dec_count_ptr + slot, REGION)
            tl.store(dec_dst_ptr + slot, phys)
            if is_prov == 0:
                tl.store(win_seen0_ptr + slot, 0)
                tl.store(win_region_ptr + slot, -1)


# ------------------------------------------------------------------------
# Step-once, AFTER the scan: roll each request's ring forward. If the request
# touched a region other than its home this step (a new region started, or a
# full act-sourced region passed the home by), that region was staged into the
# other window; make it the new home and active window for the next step.
# ------------------------------------------------------------------------
@triton.jit
def _csa_advance_kernel(
    home_L_ptr,
    cur_win_ptr,
    step_maxL_ptr,
    step_max_pos_ptr,
    step_min_pos_ptr,
    last_start_ptr,
    last_pos_ptr,
    max_slots,
):
    req = tl.program_id(0).to(tl.int32)
    if req >= max_slots:
        return
    # Remember the position range this request's sequence occupied this step, which is
    # what the sequence gate compares the next step's first position against. A request
    # that fed no valid row keeps the previous values: its sequence has not moved, and
    # the ring state it left behind is still its own.
    high = tl.load(step_max_pos_ptr + req)
    if high >= 0:
        tl.store(last_pos_ptr + req, high)
    low = tl.load(step_min_pos_ptr + req)
    if low >= 0:
        tl.store(last_start_ptr + req, low)
    L = tl.load(step_maxL_ptr + req)
    if L < 0:
        return
    home = tl.load(home_L_ptr + req)
    if L != home:
        cw = tl.load(cur_win_ptr + req)
        tl.store(cur_win_ptr + req, cw ^ 1)
        tl.store(home_L_ptr + req, L)


# ------------------------------------------------------------------------
# Speculative-decoding row marking. Kept verbatim from the pool design: it
# only produces ``row_prov`` (draft rows), which the scan and the closure rule
# consume. No per-region certification is needed any more.
# ------------------------------------------------------------------------
@triton.jit
def _csa_mark_provisional_kernel(
    query_start_loc_ptr,
    token_valid_ptr,
    valid_requests_ptr,
    row_prov_ptr,
    contract_ok_ptr,
    n_rows,
    num_verifier_requests,
    max_rows_per_req,
):
    """Stamp the draft rows of a speculative batch as provisional.

    One program is ``(request, index within the request)`` over the verifier
    prefix. Row 0 of a multi-row request is the token the previous step already
    accepted, so it is never provisional; rows after it are drafts the verifier
    may drop. ``num_verifier_requests`` is the capture-time decode prefix and
    ``valid_requests`` the live count, so a replay that scheduled fewer requests
    stores nothing for the stale tail. Prefill requests sit after the decode
    prefix and are excluded: every prompt token is a token the model was given.
    """
    req = tl.program_id(0).to(tl.int32)
    index = tl.program_id(1).to(tl.int32)
    live = tl.load(valid_requests_ptr).to(tl.int32)
    if (req >= num_verifier_requests) | (req >= live):
        return
    start = tl.load(query_start_loc_ptr + req).to(tl.int32)
    end = tl.load(query_start_loc_ptr + req + 1).to(tl.int32)
    row = start + index
    if index == max_rows_per_req - 1:
        if row + 1 < end:
            tl.store(contract_ok_ptr, 0)
    if (index > 0) & (row < end) & (row < n_rows):
        if tl.load(token_valid_ptr + row) != 0:
            tl.store(row_prov_ptr + row, 1)


# ------------------------------------------------------------------------
# Per-layer: copy the staging-path rows into pending and, on a region restart,
# clear that physical region's cache row (recycled-page protection).
# ------------------------------------------------------------------------
@triton.jit
def _csa_stage_kernel(
    index_k_ptr,
    index_z_ptr,
    pending_k_ptr,
    pending_z_ptr,
    mean_ptr,
    row_region_ptr,
    row_off_ptr,
    row_win_ptr,
    row_req_ptr,
    row_stage_ptr,
    reset_slots_ptr,
    n_rows,
    live_tokens,
    stride_token,
    stride_head,
    stride_pending_req,
    stride_pending_win,
    stride_pending_off,
    stride_pending_head,
    stride_mean_head,
    REGION: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    SPP: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
):
    """Copy each staged row verbatim into ``pending[req, win, off, :]``.

    No version stamp is written because there is nothing to arbitrate: a request
    owns its pending slots and re-walks a region from offset 0 before ever
    reading it, so a stale byte is always overwritten first. The window is not
    zeroed here -- zeroing from one row would race the other rows of the same
    region writing their own offsets in the same launch, and closure guarantees
    every offset was staged before it is read.

    A restart row (``reset_slots == region``) zeroes this physical region's
    summary row so a recycled page cannot expose a previous tenant's bytes. Only
    the offset-0 row of a region touches ``mean[phys]`` here, so no same-region
    row collides.
    """
    row = tl.program_id(0).to(tl.int32)
    head = tl.program_id(1).to(tl.int32)
    if row >= n_rows or head >= NUM_HEADS:
        return
    # Padded layout rows past the live index are not staged. Returning
    # before the load lets the caller pass the unpadded index tensor.
    if row >= live_tokens:
        return
    dims = tl.arange(0, BLOCK_D)
    # The recycled-page clear sits outside the ``row_stage == 0`` early return,
    # so a region-start row that never reaches the staging path still cannot
    # leave the previous tenant's bytes in mean[phys] for the indexer to score.
    # reset_slots[row] >= 0 already implies the row is a valid region start
    # (decode_summary_layout: region_start = valid & pos % REGION == 0), so
    # padded and invalid rows clear nothing. Each head CTA clears only its own
    # D-vector. NUM_HEADS == 1 stores at ``rs * D + dim``.
    rs = tl.load(reset_slots_ptr + row).to(tl.int32)
    if rs >= 0:
        physical = (rs.to(tl.int64) // SPP) * PAGE_ROWS + rs % SPP
        mean_off = (physical * NUM_HEADS + head) * stride_mean_head
        tl.store(mean_ptr + mean_off + dims, tl.zeros([BLOCK_D], tl.float8e4nv))
    if tl.load(row_stage_ptr + row) == 0:
        return
    region = tl.load(row_region_ptr + row)
    if region < 0:
        return
    req = tl.load(row_req_ptr + row)
    win = tl.load(row_win_ptr + row)
    off = tl.load(row_off_ptr + row)

    source = row.to(tl.int64) * stride_token + head.to(tl.int64) * stride_head + dims
    dest = (
        req.to(tl.int64) * stride_pending_req
        + win.to(tl.int64) * stride_pending_win
        + off.to(tl.int64) * stride_pending_off
        + head.to(tl.int64) * stride_pending_head
        + dims
    )
    tl.store(pending_k_ptr + dest, tl.load(index_k_ptr + source))
    tl.store(pending_z_ptr + dest, tl.load(index_z_ptr + source))


# ------------------------------------------------------------------------
# There is no certification pass. A staged region goes live as soon as its eight
# rows are staged, even when the last of them is a provisional draft: the reader in
# that same step is entitled to it, and the queries that consume the summary are
# exactly the ones whose logits the rejection sampler keeps. A rejected draft is
# re-fed at its own offset, restages into the same slot and re-closes, which rewrites
# the summary with the accepted bytes -- and the window keeps its claim until a
# *committed* off-7 row releases it, so that re-close always takes the staging path.
#
# So there is nothing to certify and no region-level mark to hold. The pass that used
# to live here existed only to set such a mark, and its gap bound is what made the
# behaviour depend on k (``k == 1`` certified nothing at all, and a boundary-crossing
# step at ``k == 3`` could miss its window and lose the mark permanently).
# ------------------------------------------------------------------------


class PagedCSAState:
    """Layer-invariant, request-keyed state. Allocated once, accumulated per step.

    Which window a request currently fills, whether that region's offset 0 has been
    staged, and the activation/staging work lists are properties of the token stream,
    not of a layer, so one table serves every layer. The only per-layer state is the
    raw ``pending`` rows.
    """

    def __init__(
        self,
        *,
        num_pages: int,
        summaries_per_page: int,
        max_num_seqs: int,
        max_rows: int,
        device,
        provisional: bool = False,
        num_kv_heads: int = 1,
    ) -> None:
        if int(max_num_seqs) <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {max_num_seqs}")
        self.pd_token_positions: torch.Tensor | None = None
        self.pd_num_verifier_requests = 0
        self.n_reg = int(num_pages) * int(summaries_per_page)
        self.spp = int(summaries_per_page)
        self.region_size = REGION_BLOCK_SIZE
        self.proxy_dim = PROXY_DIM
        self.num_pages = int(num_pages)
        self.max_req = int(max_num_seqs)
        # Two windows always: the role ring needs a distinct slot for the region
        # completing this step and the region starting this step (chunked prefill),
        # independent of speculation. Speculation adds the provisional-row gate only.
        self.window = 2
        # One slot per batch position: the ring tables are keyed by the request id
        # recovered from query_start_loc, so the pool is exactly the rank capacity.
        self.n_req_slots = self.max_req
        self.n_slots = self.n_req_slots * self.window
        self.max_rows = int(max_rows)
        self.provisional = bool(provisional)
        self.num_kv_heads = int(num_kv_heads)
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        # Rows registered by the most recent csa_paged_preprocess; layer_update
        # must see exactly this many index rows (-1 until preprocess has run).
        self.step_rows = -1
        # Largest draft run the caller can schedule (num_speculative_tokens + 1),
        # refreshed by preprocess. Read only under speculation, where it separates a
        # request's committed row 0 from its draft rows; nothing in the close or write
        # path is conditioned on it any more, so no behaviour here varies with k.
        self.max_rows_per_req = 1
        # At most one activation entry per eight rows, plus slack for the tail.
        self.max_act = int(max_rows) // REGION_BLOCK_SIZE + 2

        self.row_region = torch.full((max_rows,), -1, device=device, dtype=torch.int32)
        self.row_off = torch.zeros((max_rows,), device=device, dtype=torch.int32)
        self.row_win = torch.zeros((max_rows,), device=device, dtype=torch.int32)
        self.row_req = torch.full((max_rows,), -1, device=device, dtype=torch.int32)
        self.row_stage = torch.zeros((max_rows,), device=device, dtype=torch.int32)
        self.row_reset = torch.full((max_rows,), -1, device=device, dtype=torch.int32)
        self.row_prov = torch.zeros((max_rows,), device=device, dtype=torch.int32)

        # win_seen0 is per (request, window) and persists ACROSS steps: it says the
        # request has staged the region currently occupying this window from offset 0.
        # A committed off-7 row releases it; a provisional one deliberately keeps it, so
        # the re-fed rows of that same region still take the staging path.
        self.win_seen0 = torch.zeros((self.n_slots,), device=device, dtype=torch.int32)
        # win_region shares the key and the lifetime: the physical region staged in this
        # window (its off-0 row was fed and claimed it), -1 when the window is free. The
        # claim is what decides the staging path -- a row of a region this request no
        # longer claims is an inherited prefix suffix, and is discarded instead.
        self.win_region = torch.full(
            (self.n_slots,), -1, device=device, dtype=torch.int32
        )

        # Role-based window ring. ``home_L[req]`` is the logical region currently in
        # the request's *active* pending window (``cur_win[req]``); a region newly
        # started this step goes to the other window. Only ever two partial regions
        # per request per step (the one completing + the one starting), so two
        # windows suffice for ANY chunk size -- unlike ``region % W``, which aliases
        # when a big chunk completes region L and starts L+2. All persist across
        # steps; ``step_maxL``/``step_max_pos`` are this step's largest region and
        # largest position, cleared in begin_step and folded into home_L / last_pos by
        # the advance kernel.
        self.home_L = torch.full(
            (self.n_req_slots,), -1, device=device, dtype=torch.int32
        )
        self.cur_win = torch.zeros(
            (self.n_req_slots,), device=device, dtype=torch.int32
        )
        self.step_maxL = torch.full(
            (self.n_req_slots,), -1, device=device, dtype=torch.int32
        )
        self.step_min_pos = torch.full(
            (self.n_req_slots,), _NO_POSITION, device=device, dtype=torch.int32
        )
        # Max-accumulated, so its empty sentinel is -1 (``_NO_POSITION`` is the *min*
        # accumulator's large sentinel and would survive an atomic_max untouched).
        self.step_max_pos = torch.full(
            (self.n_req_slots,), -1, device=device, dtype=torch.int32
        )
        # The position range this request's sequence occupied in its previous step: first fed
        # and last fed. A continuation's next first position is exactly
        # ``[last_start, last_pos + 1]`` -- a step starts at the position the last one left
        # unfed, and a rejection can only pull that start backwards, never past the previous
        # step's own start. Anything outside the range is a different sequence on this slot,
        # or the same one resumed past a cached prefix.
        self.last_start = torch.full(
            (self.n_req_slots,), _NO_POSITION, device=device, dtype=torch.int32
        )
        self.last_pos = torch.full(
            (self.n_req_slots,), -1, device=device, dtype=torch.int32
        )

        self.act_start = torch.zeros((self.max_act,), device=device, dtype=torch.int32)
        self.act_count = torch.zeros((self.max_act,), device=device, dtype=torch.int32)
        # Direct-write row offset per entry: the physical region id, i.e. the
        # first index into mean_cache.view(n_reg, heads, proxy_dim). Dead
        # entries are gated by count == 0; the wheel never resolves their
        # offset. This is the offset table the upper layer hands to the wheel.
        self.act_dst = torch.zeros((self.max_act,), device=device, dtype=torch.int32)
        self.act_n = torch.zeros((1,), device=device, dtype=torch.int32)

        # Staging work list is (request, window)-indexed; start/size are constant and
        # built once (each slot is its own eight-row region in pending.view(-1, 1, D)).
        self.dec_start = torch.arange(
            0,
            self.n_slots * REGION_BLOCK_SIZE,
            step=REGION_BLOCK_SIZE,
            device=device,
            dtype=torch.int32,
        )
        self.dec_count = torch.zeros((self.n_slots,), device=device, dtype=torch.int32)
        # Same direct-write offset contract as act_dst. -1 is the free-slot
        # sentinel; dec_count == 0 keeps the wheel from ever reading it.
        self.dec_dst = torch.full((self.n_slots,), -1, device=device, dtype=torch.int32)
        # Shared, graph-stable output address scratch. Logical region IDs in
        # act_dst/dec_dst remain unchanged for request state and handoff.
        self.act_write_dst = torch.empty_like(self.act_dst)
        self.dec_write_dst = torch.empty_like(self.dec_dst)

        self.contract_ok = torch.ones((1,), device=device, dtype=torch.int32)
        # PD handoff only: request slot -> producer raw-tail slot, written by
        # PagedTailHandoff.before_forward each step. -1 means the request has no
        # slot and its open region is replayed instead of imported.
        self.pd_raw_slots = torch.full(
            (self.n_req_slots,), -1, device=device, dtype=torch.int32
        )
        # Host-set per step: False proves no request fed a committed contiguous
        # REGION-row run, so the activation compress is a no-op and the layer
        # update may skip it.  Conservative default; begin_step refreshes.
        self.step_act_possible = True
        self.device = torch.device(device)

    def begin_step(self) -> None:
        """Clear the per-step accumulators.

        ``win_seen0`` / ``win_region`` / ``home_L`` / ``cur_win`` / ``last_pos`` are
        deliberately NOT cleared: they are the state of regions still filling / already
        stored, for a sequence that is still running. ``step_maxL`` / ``step_min_pos`` /
        ``step_max_pos`` are per-step accumulators the scan fills and the advance kernel
        folds into home_L / last_pos. ``act_count`` and ``dec_count`` are cleared (not
        just ``act_n``) because both compress grids are static, so dead entries past the
        live count are still read and must gate on count == 0.
        """
        self.row_region.fill_(-1)
        self.row_req.fill_(-1)
        self.row_off.zero_()
        self.row_win.zero_()
        self.row_stage.zero_()
        self.row_prov.zero_()
        self.step_maxL.fill_(-1)
        self.step_min_pos.fill_(_NO_POSITION)
        self.step_max_pos.fill_(-1)
        self.act_n.zero_()
        self.act_count.zero_()
        self.dec_count.zero_()
        self.dec_dst.fill_(-1)
        self.contract_ok.fill_(1)
        self.step_rows = -1


class PagedCSALayerState:
    """Raw carried rows: ``pending[req, window, REGION, heads, PROXY_DIM]``.

    ``heads == 1`` is the same contiguous layout as the previous 4D tensor:
    the extra size-1 axis does not change ``stride(0/1/2)``.
    """

    def __init__(
        self,
        *,
        max_num_seqs: int,
        window: int,
        device,
        dtype=torch.bfloat16,
        num_kv_heads: int = 1,
    ) -> None:
        heads = int(num_kv_heads)
        if heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {heads}")
        self.num_kv_heads = heads
        shape = (int(max_num_seqs), int(window), REGION_BLOCK_SIZE, heads, PROXY_DIM)
        self.pending_k = torch.zeros(shape, device=device, dtype=dtype)
        self.pending_z = torch.zeros(shape, device=device, dtype=dtype)


def _validate(
    mean_cache: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    layer: PagedCSALayerState,
    state: PagedCSAState,
) -> int:
    """Turn the assumptions the kernels cannot check themselves into raised errors."""
    if mean_cache.dtype != torch.uint8 and mean_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"mean_cache must be uint8 or float8_e4m3fn storage, got {mean_cache.dtype}"
        )
    heads = int(state.num_kv_heads)
    if (
        mean_cache.ndim != 4
        or int(mean_cache.shape[2]) != heads
        or int(mean_cache.shape[3]) != PROXY_DIM
        or int(mean_cache.stride(-1)) != 1
    ):
        raise ValueError(
            f"mean_cache must be [pages, spp, {heads}, {PROXY_DIM}] with a "
            f"contiguous last dimension, got {tuple(mean_cache.shape)} "
            f"stride={tuple(mean_cache.stride())}"
        )
    if (
        int(mean_cache.shape[0]) != state.num_pages
        or int(mean_cache.shape[1]) != state.spp
    ):
        raise ValueError(
            f"mean_cache page geometry {tuple(mean_cache.shape[:2])} does not "
            f"match state {(state.num_pages, state.spp)}"
        )
    if tuple(index_k.shape) != tuple(index_z.shape):
        raise ValueError(
            f"index_k/index_z shape mismatch: {tuple(index_k.shape)} vs {tuple(index_z.shape)}"
        )
    if (
        index_k.ndim != 3
        or int(index_k.shape[1]) != heads
        or int(index_k.shape[2]) != PROXY_DIM
    ):
        raise ValueError(
            f"index_k must be [rows, {heads}, {PROXY_DIM}], got {tuple(index_k.shape)}"
        )
    if index_k.stride() != index_z.stride() or int(index_k.stride(2)) != 1:
        raise ValueError(
            "index_k and index_z must share all strides and be contiguous "
            f"in proxy_dim. Got index_k shape={tuple(index_k.shape)} "
            f"stride={tuple(index_k.stride())}, index_z "
            f"shape={tuple(index_z.shape)} "
            f"stride={tuple(index_z.stride())}, on "
            f"{index_k.device}/{index_z.device}."
        )
    expected = (state.n_req_slots, state.window, REGION_BLOCK_SIZE, heads, PROXY_DIM)
    if (
        tuple(layer.pending_k.shape) != expected
        or tuple(layer.pending_z.shape) != expected
    ):
        raise ValueError(
            f"pending must be {expected}, got {tuple(layer.pending_k.shape)} / "
            f"{tuple(layer.pending_z.shape)}"
        )
    if (
        layer.pending_k.stride() != layer.pending_z.stride()
        or int(layer.pending_k.stride(-1)) != 1
    ):
        raise ValueError(
            "pending_k/pending_z must share strides and a dense last dimension"
        )
    # Staging dtype must equal the activation dtype: a narrower copy adds a rounding
    # to the staged path only, which breaks the byte-parity invariant.
    if layer.pending_k.dtype != index_k.dtype or layer.pending_z.dtype != index_z.dtype:
        raise ValueError(
            f"pending dtype must equal the activation dtype: "
            f"pending={layer.pending_k.dtype}/{layer.pending_z.dtype} "
            f"index_k/z={index_k.dtype}/{index_z.dtype}"
        )
    return int(index_k.shape[0])


def csa_paged_preprocess(
    state: PagedCSAState,
    *,
    flat_slot: torch.Tensor,
    token_positions: torch.Tensor,
    token_valid: torch.Tensor,
    reset_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    valid_requests: torch.Tensor | None = None,
    num_verifier_requests: int = 0,
    max_rows_per_req: int = 1,
) -> None:
    """Convert this step's row metadata and build both work lists. Once per step.

    ``query_start_loc`` is required on every step now (the request id of each row is
    the staging key). The verifier arguments (``valid_requests`` /
    ``num_verifier_requests`` / ``max_rows_per_req``) are read only under speculation.
    """
    n_rows = int(flat_slot.shape[0])
    state.pd_token_positions = token_positions
    state.pd_num_verifier_requests = int(num_verifier_requests)
    state.step_rows = n_rows
    state.max_rows_per_req = int(max_rows_per_req)
    if int(max_rows_per_req) >= REGION_BLOCK_SIZE:
        raise ValueError(
            "csa_paged_preprocess: max_rows_per_req must be <= 6 "
            "(_csa_scan_kernel claim/closure share one launch at k == 7/8): "
            f"got max_rows_per_req={int(max_rows_per_req)}, "
            f"REGION_BLOCK_SIZE={int(REGION_BLOCK_SIZE)}."
        )
    if query_start_loc is None:
        raise RuntimeError(
            "csa_paged_preprocess needs query_start_loc every step: the request id "
            "of each row, which keys its staging slot, is recovered from it."
        )
    if state.provisional and (valid_requests is None or int(max_rows_per_req) < 1):
        raise RuntimeError(
            "csa_paged_preprocess was built for speculative decoding but got no "
            "valid_requests / max_rows_per_req; without them every draft row reads "
            "as accepted and unverified summaries get stored."
        )
    if n_rows > state.max_rows:
        raise ValueError(f"{n_rows} rows exceed state capacity {state.max_rows}")

    if n_rows == 0:
        return

    state.row_reset[:n_rows].copy_(reset_slots.to(torch.int32))
    valid_i32 = token_valid.to(torch.int32)
    qsl = query_start_loc.to(torch.int32)
    num_reqs = int(qsl.numel()) - 1
    if num_reqs >= (1 << _SEARCH_STEPS):
        raise ValueError(
            f"csa_paged_preprocess supports at most {(1 << _SEARCH_STEPS) - 1} "
            f"requests with _SEARCH_STEPS={int(_SEARCH_STEPS)}, got {num_reqs}."
        )

    # ``flat_slot`` arrives as int64 on some layouts; the scan indexes int32 tables.
    if flat_slot.dtype != torch.int32:
        flat_slot = flat_slot.to(torch.int32)

    if state.provisional:
        assert valid_requests is not None
        _csa_mark_provisional_kernel[
            (int(query_start_loc.numel()) - 1, int(max_rows_per_req))
        ](
            qsl,
            valid_i32,
            valid_requests.to(torch.int32),
            state.row_prov,
            state.contract_ok,
            n_rows,
            int(num_verifier_requests),
            int(max_rows_per_req),
            num_warps=1,
        )

    _csa_seq_reset_kernel[(num_reqs,)](
        valid_i32,
        token_positions,
        flat_slot,
        qsl,
        state.last_start,
        state.last_pos,
        state.home_L,
        state.cur_win,
        state.win_seen0,
        state.win_region,
        num_reqs,
        WINDOW=state.window,
        REGION=REGION_BLOCK_SIZE,
        num_warps=1,
    )
    _csa_scan_kernel[(n_rows,)](
        state.row_region,
        state.row_off,
        state.row_win,
        state.row_req,
        state.row_stage,
        valid_i32,
        token_positions,
        flat_slot,
        state.row_reset,
        qsl,
        state.row_prov,
        state.win_seen0,
        state.win_region,
        state.home_L,
        state.cur_win,
        state.step_maxL,
        state.step_min_pos,
        state.step_max_pos,
        state.act_start,
        state.act_count,
        state.act_dst,
        state.act_n,
        state.dec_count,
        state.dec_dst,
        state.contract_ok,
        n_rows,
        state.n_reg,
        num_reqs,
        state.n_slots,
        REGION=REGION_BLOCK_SIZE,
        WINDOW=state.window,
        PROV=state.provisional,
        SEARCH_STEPS=_SEARCH_STEPS,
        num_warps=1,
    )
    _csa_advance_kernel[(state.n_req_slots,)](
        state.home_L,
        state.cur_win,
        state.step_maxL,
        state.step_max_pos,
        state.step_min_pos,
        state.last_start,
        state.last_pos,
        state.n_req_slots,
        num_warps=1,
    )


def csa_paged_layer_update(
    state: PagedCSAState,
    layer: PagedCSALayerState,
    *,
    mean_cache: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    live_tokens: int,
) -> None:
    """Stage this layer's carried rows, then compress both sources into the cache."""
    live_rows = _validate(mean_cache, index_k, index_z, layer, state)
    live_tokens = int(live_tokens)
    if live_rows != live_tokens:
        raise ValueError(
            f"csa_paged_layer_update saw {live_rows} index rows but "
            f"live_tokens={live_tokens}"
        )
    step_rows = int(state.step_rows)
    if live_tokens > step_rows:
        raise ValueError(
            f"live_tokens {live_tokens} exceeds the layout step_rows {step_rows}"
        )
    mean_rows, page_rows = summary_write_view(mean_cache)
    heads = int(state.num_kv_heads)
    act_dst, dec_dst = state.act_dst, state.dec_dst
    if page_rows != state.spp:
        act_entries = state.max_act if state.step_act_possible else 0
        _summary_output_offsets_kernel[
            (triton.cdiv(act_entries + state.n_slots, 128),)
        ](
            state.act_dst,
            state.act_count,
            state.dec_dst,
            state.dec_count,
            state.act_write_dst,
            state.dec_write_dst,
            ACT=act_entries,
            DEC=state.n_slots,
            SPP=state.spp,
            PAGE_ROWS=page_rows,
            BLOCK=128,
        )
        act_dst, dec_dst = state.act_write_dst, state.dec_write_dst
    if step_rows:
        _csa_stage_kernel[(step_rows, heads)](
            index_k,
            index_z,
            layer.pending_k,
            layer.pending_z,
            mean_rows,
            state.row_region,
            state.row_off,
            state.row_win,
            state.row_req,
            state.row_stage,
            state.row_reset,
            step_rows,
            live_tokens,
            int(index_k.stride(0)),
            int(index_k.stride(1)),
            int(layer.pending_k.stride(0)),
            int(layer.pending_k.stride(1)),
            int(layer.pending_k.stride(2)),
            int(layer.pending_k.stride(3)),
            PROXY_DIM,
            REGION=REGION_BLOCK_SIZE,
            BLOCK_D=PROXY_DIM,
            WINDOW=state.window,
            NUM_HEADS=heads,
            SPP=state.spp,
            PAGE_ROWS=page_rows,
            num_warps=4,
        )

    # Two launches of the operator over the two token streams: this step's
    # activations, and pending (each slot is one region). Only the source pointers
    # and the work lists differ, so the arithmetic cannot diverge between paths.
    # Both write mean_cache in place: act_dst / dec_dst are the physical-region
    # rows, and a count==0 entry is skipped by the wheel, so dec_dst == -1 is
    # never resolved. The staging list carries the regions this step closed --
    # each one compressed from the same eight pending rows the stage kernel has
    # just written, whether the close came from a committed row or a provisional
    # one.
    # The activation stream can only hold work when some request fed a committed
    # contiguous REGION-row run; when the host metadata proves that impossible
    # (pure-decode steps, the common CUDA-graphed case), its compress launch is a
    # gated no-op over a zeroed static grid and is skipped -- the launch decision
    # replays exactly as captured, since a graph is only ever captured for
    # single-token-decode uniform batches.
    if state.step_act_possible:
        compress_regions(
            index_k,
            index_z,
            state.act_start,
            state.act_count,
            mean_rows,
            act_dst,
        )
    compress_regions(
        layer.pending_k.view(-1, heads, PROXY_DIM),
        layer.pending_z.view(-1, heads, PROXY_DIM),
        state.dec_start,
        state.dec_count,
        mean_rows,
        dec_dst,
    )
    if getattr(layer, "pd_raw_tail", None) is not None:
        from ..pd_paged_tail import capture

        capture(state, layer, index_k, index_z, live_tokens)


logger = logging.getLogger(__name__)

_CONTRACT_ERROR = (
    "Step5 CSA paged layout contract violated: the runtime layout "
    "disagreed with reset-slot semantics, a request opened more regions "
    "than the staging window bound, or a row mapped out of range."
)

# Keyed by (id(workspace), virtual_engine, num_pages, summaries_per_page); the
# tuple holds the workspace
# itself so the id can never be recycled while the state is registered. See
# get_paged_state for why both the model copy and the geometry are in the key.
_STATES: dict[tuple[int, int, int, int], tuple[object, PagedCSAState]] = {}


def get_paged_state(
    *,
    workspace: object,
    virtual_engine: int,
    num_pages: int,
    summaries_per_page: int,
    max_num_seqs: int,
    max_rows: int,
    device: torch.device,
    provisional: bool = False,
    num_kv_heads: int = 1,
) -> PagedCSAState:
    """Return the state shared by every layer of one cache geometry, creating it
    on first call.

    The key is the model copy (its scratch workspace, shared by all DSA layers)
    plus the region geometry. Both halves are needed, and serving found that out
    the hard way:

    * the workspace alone collided across the small profiling summary cache the
      fork binds first (vllm sparse_summary_cache.py:2480) and the real cache
      that replaces it, so the real layers resolved to the profiling state's
      region tables;
    * the cache alone would split the state per layer, because each layer binds
      its own mean_cache backing while the pass shares one geometry -- the other
      layers would then run updates against a state no step had registered.

    Staging is request-keyed, so the sizing input is ``max_num_seqs`` (the request
    upper bound), not the old region-slot pool capacity. A layer asking for a
    LARGER state is a wiring error (shrinking in place would drop ownership), so it
    fails loudly. So is a change in ``provisional``: it selects the constexpr gates
    and the window count of every launch in the state, so one model copy cannot mix
    the two modes.
    """
    key = (id(workspace), int(virtual_engine), int(num_pages), int(summaries_per_page))
    hit = _STATES.get(key)
    if hit is not None:
        _, state = hit
        if state.provisional != bool(provisional):
            raise RuntimeError(
                "Step5 CSA paged state was registered with provisional="
                f"{state.provisional} but a layer requested provisional="
                f"{provisional}; one model copy cannot mix them."
            )
        if state.max_req < int(max_num_seqs) or state.max_rows < int(max_rows):
            raise RuntimeError(
                "Step5 CSA paged state is too small for this step: "
                f"registered max_req={state.max_req} max_rows={state.max_rows}, "
                f"a layer needs max_num_seqs={max_num_seqs} max_rows={max_rows}."
            )
        if int(state.num_kv_heads) != int(num_kv_heads):
            raise RuntimeError(
                "Step5 CSA paged state was registered with "
                f"num_kv_heads={state.num_kv_heads}, a layer requested "
                f"{int(num_kv_heads)}."
            )
        return state
    state = PagedCSAState(
        num_pages=int(num_pages),
        summaries_per_page=int(summaries_per_page),
        max_num_seqs=int(max_num_seqs),
        max_rows=int(max_rows),
        device=device,
        provisional=provisional,
        num_kv_heads=int(num_kv_heads),
    )
    _STATES[key] = (workspace, state)
    return state


def csa_paged_begin_step(
    state: PagedCSAState,
    *,
    token_flat_slot: torch.Tensor,
    token_positions: torch.Tensor,
    token_valid: torch.Tensor,
    reset_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    valid_requests: torch.Tensor | None = None,
    num_verifier_requests: int = 0,
    max_rows_per_req: int = 1,
    may_compress_activations: bool = True,
) -> None:
    """Advance the shared state to this step. Once per step, before any layer.

    There is no release phase any more: request-keyed staging owns nothing and
    version-stamps nothing, so a step is just ``begin_step`` (clear the per-step
    accumulators) then ``preprocess`` (map rows, decide paths, build work lists).

    ``query_start_loc`` is required every step -- each row's request id, which keys
    its staging slot, is recovered from it. The verifier arguments are read only when
    the state tracks speculation: ``valid_requests`` is the live count and
    ``max_rows_per_req`` the largest draft run the caller can schedule.
    ``may_compress_activations`` is the host-side bound (max_query_len >= region):
    False lets the layer update skip the activation compress launch.
    """
    state.begin_step()
    state.step_act_possible = bool(may_compress_activations)
    csa_paged_preprocess(
        state,
        flat_slot=token_flat_slot,
        token_positions=token_positions,
        token_valid=token_valid,
        reset_slots=reset_slots,
        query_start_loc=query_start_loc,
        valid_requests=valid_requests,
        num_verifier_requests=num_verifier_requests,
        max_rows_per_req=max_rows_per_req,
    )
    # scan / mark are the only writers. One check per step covers every layer.
    torch._assert_async(state.contract_ok, _CONTRACT_ERROR)


def paged_summary_update(
    state: PagedCSAState,
    layer: PagedCSALayerState,
    *,
    mean_cache: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    live_tokens: int,
) -> None:
    """One CSA layer's stage+compress. ``index_*`` has ``live_tokens`` rows."""
    csa_paged_layer_update(
        state,
        layer,
        mean_cache=mean_cache,
        index_k=index_k,
        index_z=index_z,
        live_tokens=live_tokens,
    )


def _reset_scheduler_block_ids_metax(
    self,
    block_ids: torch.Tensor,
    *,
    blocks_per_scheduler_block: int,
    clear_mean: bool = True,
) -> None:
    """Logical-layout page reset bound onto ``Step5SparseSummaryCache``.

    Aligned byte pages use Triton int32 stores, avoiding the uint8/vector
    configuration that traps on MetaX. Other layouts retain the PyTorch path.
    This resets only recycled mean pages; PD/fake request-slot ownership is
    maintained by the handoff lifecycle.
    ``clear_mean=False`` keeps the prefix-owned mean payload (request
    completion / preemption).

    This route keys staging by ``(request, window)`` in ``PagedCSAState``, so it
    carries no region->slot ownership and no shared online-reduce scratch: there
    is no active-slot pool to clear and nothing else to retire per page, which
    makes ``clear_mean=False`` a no-op.

    The work is sized by the pages actually recycled, not by the cache: the mean
    payload is written row-wise through ``index_fill_`` on the page dimension, and
    only a batch that covers most of the pool falls back to the streamed masked
    fill. Masking the whole ``mean_cache`` on every call scanned every page of
    every layer on every step, however few blocks the scheduler returned, and
    building the ``[n_reg]`` region mask that went with it cost three more
    full-cache passes.
    """
    mean_cache = self.mean_cache
    n_pages = int(mean_cache.shape[0])
    if n_pages <= 0 or not clear_mean:
        return
    device = mean_cache.device
    ratio = max(1, int(blocks_per_scheduler_block))
    ids = block_ids.to(device=device, dtype=torch.int64).reshape(-1)
    if ids.numel() == 0:
        return
    from .csa_maintenance import reset_mean_pages_kernel

    page_bytes = mean_cache[0].numel() * mean_cache.element_size()
    if (
        mean_cache.is_cuda
        and ids.is_contiguous()
        and page_bytes > 0
        and mean_cache[0].is_contiguous()
        and mean_cache.element_size() == 1
        and mean_cache.stride(0) >= mean_cache[0].numel()
        and mean_cache.stride(0) % 4 == 0
        and mean_cache.shape[-1] % 4 == 0
        and mean_cache.data_ptr() % 4 == 0
        and page_bytes % 4 == 0
    ):
        words = page_bytes // 4
        reset_mean_pages_kernel[(ids.numel() * ratio, triton.cdiv(words, 128))](
            mean_cache.view(torch.int32),
            ids,
            n_pages,
            ratio,
            words,
            128,
            PAGE_WORDS=mean_cache.stride(0) // 4,
            num_warps=4,
        )
        return
    sub = torch.arange(ratio, device=device, dtype=torch.int64)
    pages = ids.unsqueeze(1) * ratio + sub.unsqueeze(0)
    valid = (ids.unsqueeze(1) >= 0) & (pages >= 0) & (pages < n_pages)
    # Two write routes, chosen on host-known counts so neither reads the device.
    # Row-wise stores win while the batch is a slice of the pool; they lose to one
    # streamed masked fill once a call covers most of it -- this reset runs on
    # freshly allocated blocks, so a wide prefill chunk claims a large share of
    # the pool in a single call -- because a page row is only
    # ``summaries_per_page * proxy_dim`` bytes written at a page stride. On
    # C600-UL at the serving pool (49650 pages, 2 regions/page) the masked fill is
    # a flat ~540-590 us while the row-wise store grows 114 us (8 blocks) ->
    # 356 us (16384) -> 651 us (32768), so the two cross near half the pool.
    if ids.numel() * ratio * 2 >= n_pages:
        dest = torch.where(valid, pages, torch.full_like(pages, n_pages))
        page_hits = torch.zeros((n_pages + 1,), device=device, dtype=torch.int32)
        page_hits.scatter_add_(
            0, dest.reshape(-1), valid.reshape(-1).to(dtype=torch.int32)
        )
        mean_cache.masked_fill_((page_hits[:n_pages] > 0).view(n_pages, 1, 1, 1), 0)
        return
    # A padded (-1) or out-of-range id must retire nothing, but the page list
    # stays fixed-length: compacting it needs a host read of the valid count,
    # and a host read in the free path syncs the step. Send those entries to the
    # last page and put that page back afterwards -- unless the caller really
    # did free it, which ``keep_sink`` decides without leaving the device.
    sink = n_pages - 1
    keep_sink = ((pages == sink) & valid).any()
    rows = pages.masked_fill(~valid, sink).reshape(-1)
    saved = mean_cache[sink].clone()
    mean_cache.index_fill_(0, rows, 0)
    mean_cache[sink] = torch.where(keep_sink, mean_cache[sink], saved)


_SUMMARY_CACHE_RESET_PATCHED = False


def ensure_summary_cache_reset_override() -> None:
    """Bind MetaX CSA page reset onto upstream ``Step5SparseSummaryCache``.

    The cache class itself has no CuTe-DSL dependency; only the CUDA reset
    path needs a logical-layout implementation.
    """
    global _SUMMARY_CACHE_RESET_PATCHED
    if _SUMMARY_CACHE_RESET_PATCHED:
        return
    from vllm_metax.models.step5.sparse_summary_cache import Step5SparseSummaryCache

    setattr(
        Step5SparseSummaryCache,
        "_reset_scheduler_block_ids",
        _reset_scheduler_block_ids_metax,
    )
    _SUMMARY_CACHE_RESET_PATCHED = True
