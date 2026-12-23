# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Region top-k selection.

``region_topk_ids`` uses the native op or the opt-in Triton decode selector.
Unsupported Triton shapes use the native op; no Torch fallback is provided.
``region_topk_pack`` keeps the kernel.py pack contract.

Production decode goes through ``decode_sparse_meta``: select with
``region_topk_ids``, then pack ``start_token | phys << 32``.

Prefill: ``region_topk_pack`` (DeepGEMM or sampled Triton, either arm honoring
``..._TIES``), then append current.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

import vllm_metax.models.step5.envs as step5_envs

from . import _common
from .csa_paged import REGION_BLOCK_SIZE

PREFILL_REGION_VALID_SHIFT = 24
DECODE_PHYS_SHIFT = 32
_DECODE_SORT_SENTINEL = 0x7FFF_FFFF_FFFF_FFFF
_REGIONS_PER_PAGE = 2  # page_size=16 / region_size=8


_NATIVE_REGION_TOPK_OP: object = None  # None=untried, False=absent, else the op


def _native_region_topk_ids():
    """Resolve ``torch.ops._C.region_topk_ids`` once; ``None`` when unregistered.

    The decode top-k hard-depends on this compiled op, which ships in a ``_C``
    build. A Python-only checkout (or an older container image) has no such
    symbol; :func:`region_topk_ids` then raises, because there is no second
    selector. Cache the lookup: the attribute access itself raises, and this
    runs on every decode step.
    """
    global _NATIVE_REGION_TOPK_OP
    if _NATIVE_REGION_TOPK_OP is None:
        try:
            _NATIVE_REGION_TOPK_OP = getattr(torch.ops._C, "region_topk_ids")
        except (AttributeError, RuntimeError):
            _NATIVE_REGION_TOPK_OP = False
    return _NATIVE_REGION_TOPK_OP or None


def _c_ops_matching(token: str) -> str:
    """Best-effort listing of ``torch.ops._C`` entries whose name contains token."""
    try:
        names = sorted(n for n in dir(torch.ops._C) if token in n)
    except Exception as exc:  # pragma: no cover - _C missing entirely
        return f"<torch.ops._C unreadable: {exc}>"
    return ", ".join(names) if names else "<none>"


def region_topk_ids(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    *,
    topk: int,
) -> torch.Tensor:
    """Top-k logical region ids via the native decode selector.

    ``lengths[row]`` is the history count ``q_position // region_size`` (current
    region excluded). Tail slots are ``-1``.
    """
    if logits.ndim != 2 or lengths.ndim != 1 or lengths.numel() != logits.shape[0]:
        raise ValueError(
            "decode top-k requires scores [rows, regions] and one length per row"
        )
    if lengths.device != logits.device:
        raise ValueError("decode top-k lengths must be on the scores device")
    if topk <= 0:
        raise ValueError("decode top-k requires a positive topk")
    native = _native_region_topk_ids()
    if native is None:
        raise RuntimeError(
            "Step5 decode top-k: torch.ops._C.region_topk_ids is not registered "
            "in this install, so every decode step of the DSA path will fail.\n"
            f"  inputs: logits={tuple(logits.shape)} {logits.dtype} on "
            f"{logits.device}, lengths={tuple(lengths.shape)} "
            f"{lengths.dtype}, topk={int(topk)}\n"
            f"  torch.ops._C entries matching 'region': {_c_ops_matching('region')}\n"
            "  The symbol ships in mcoplib._C (cherry-picked region_topk_ids "
            "kernel), not vllm_metax._C; a source-only checkout "
            "(USE_PRECOMPILED_KERNEL=0, vllm_metax._C_stable_libtorch from "
            "csrc/) or an image built before that kernel landed will not "
            "have it. Assert the install provides it before serving. "
            'Verify with: python -c "import torch; '
            'print(torch.ops._C.region_topk_ids)" and python -c "import '
            'mcoplib; print(mcoplib.__file__)"'
        )
    assert callable(native), (
        "torch.ops._C.region_topk_ids resolved but is not callable; "
        "reinstall mcoplib / the precompiled _C build."
    )
    return native(logits, lengths.to(torch.int32), int(topk))


# ================== prefill meta start ==================

_CU_SEQLENS_DYNAMIC_ARGS = ("rows", "n_table")
_CU_SEQLENS_ALIGN_ARGS = ("request_indices_ptr", "cu_ptr")


@triton.jit(
    do_not_specialize=_CU_SEQLENS_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(_CU_SEQLENS_DYNAMIC_ARGS + _CU_SEQLENS_ALIGN_ARGS),
)
def _cu_seqlens_from_request_indices_kernel(
    request_indices_ptr,
    cu_ptr,
    rows,
    n_table,
    BLOCK: tl.constexpr,
    SINGLE_TABLE: tl.constexpr,
) -> None:
    if SINGLE_TABLE:
        # Device store of [0, rows]; host `cu[1] = rows` syncs the compute stream.
        tl.store(cu_ptr + 1, rows.to(tl.int32))
        return
    # Histogram into cu[1:], then in-place exclusive prefix (same CTA).
    off = 0
    while off < rows:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < rows
        req = tl.load(request_indices_ptr + idx, mask=mask, other=0).to(tl.int32)
        req = tl.minimum(tl.maximum(req, 0), n_table - 1)
        tl.atomic_add(cu_ptr + req + 1, 1, mask=mask)
        off += BLOCK
    tl.debug_barrier()
    running = tl.full((), 0, tl.int32)
    i = 0
    while i < n_table:
        count = tl.load(cu_ptr + i + 1)
        running += count
        tl.store(cu_ptr + i + 1, running)
        i += 1


def _cu_seqlens_from_request_indices(
    request_indices: torch.Tensor,
    num_reqs: int,
    rows: int,
) -> torch.Tensor:
    """Exclusive row prefix so ``bucketize(arange(rows), cu[1:])`` is the request id.

    Rows must be contiguous per request (non-decreasing ids). A one-row table is
    encoded as ``[0, rows]``.
    """
    device = request_indices.device
    n_table = max(int(num_reqs), 1)
    cu = torch.zeros((n_table + 1,), device=device, dtype=torch.int32)
    if rows == 0:
        return cu
    single_table = n_table == 1
    _cu_seqlens_from_request_indices_kernel[(1,)](
        request_indices if single_table else request_indices.contiguous(),
        cu,
        int(rows),
        int(n_table),
        BLOCK=256,
        SINGLE_TABLE=1 if single_table else 0,
        num_warps=1 if single_table else 4,
    )
    return cu


def region_topk_pack(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    cu_seqlens: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Select top-k and pack prefill words ``phys | valid_tokens << 24``.

    ``VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND`` selects DeepGEMM or Triton, and
    ``VLLM_METAX_STEP5_PREFILL_TOPK_TIES`` selects the tie semantics on either
    backend: ``logical_id`` asks for the stable arm (a score tie takes the
    smaller logical id and selected regions are emitted in ascending logical-id
    order); ``atomic`` and ``deep_gemm`` keep the original unordered
    arrival-order choice, ``deep_gemm`` also being Triton's diagnostic
    reference.  ``cu_seqlens`` may be a caller-cached prefix over
    ``request_indices`` (step-invariant per tile); it is built here when
    omitted.
    """
    if logits.dtype != torch.float32:
        raise ValueError(f"selector expects float32 scores, got {logits.dtype}")
    if logits.ndim != 2:
        raise ValueError(f"selector scores must be 2D, got {tuple(logits.shape)}")
    if block_table.ndim != 2:
        raise ValueError(
            f"block_table must be [num_reqs, pages], got {tuple(block_table.shape)}"
        )
    rows = int(logits.shape[0])
    if (
        lengths.ndim != 1
        or q_positions.ndim != 1
        or lengths.numel() != rows
        or q_positions.numel() != rows
    ):
        raise ValueError("prefill top-k requires one length and position per score row")
    if (
        lengths.device != logits.device
        or q_positions.device != logits.device
        or block_table.device != logits.device
    ):
        raise ValueError("prefill top-k inputs must be on the scores device")
    if request_indices is None:
        request_indices = torch.zeros((rows,), device=logits.device, dtype=torch.int32)
    elif (
        request_indices.ndim != 1
        or request_indices.numel() != rows
        or request_indices.device != logits.device
    ):
        raise ValueError("prefill top-k requires one request index per score row")
    tie_policy = step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_TIES
    if step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND == "triton":
        tie_reference = None
        if tie_policy == "deep_gemm":
            from .region_deep_gemm import fp32_indexer_topk_selector_region_pack

            if cu_seqlens is None:
                cu_seqlens = _cu_seqlens_from_request_indices(
                    request_indices.to(torch.int32), int(block_table.shape[0]), rows
                )
            # Run the same API/policy as the original backend on the original
            # batch. Compacting only tied rows would change auto dispatch and
            # could change the atomic tie choices we want to diagnose.
            tie_reference = fp32_indexer_topk_selector_region_pack(
                logits,
                lengths.to(torch.int32),
                int(topk),
                q_positions.to(torch.int32),
                block_table.to(torch.int32),
                cu_seqlens,
                int(logits.shape[1]) if rows > 0 else 0,
            )["indices"].to(dtype=torch.int32)
        return region_topk_pack_triton(
            logits,
            lengths,
            q_positions,
            block_table,
            request_indices,
            topk=int(topk),
            workspace=workspace,
            tie_reference=tie_reference,
            tie_policy=tie_policy,
        )
    from .region_deep_gemm import fp32_indexer_topk_selector_region_pack

    if cu_seqlens is None:
        cu_seqlens = _cu_seqlens_from_request_indices(
            request_indices.to(torch.int32), int(block_table.shape[0]), rows
        )
    return fp32_indexer_topk_selector_region_pack(
        logits,
        lengths.to(torch.int32),
        int(topk),
        q_positions.to(torch.int32),
        block_table.to(torch.int32),
        cu_seqlens,
        # Host upper bound: per-row scan is still `lengths[row]`.
        # `lengths.max().item()` would drain the compute stream.
        int(logits.shape[1]) if rows > 0 else 0,
        stable=tie_policy == "logical_id",
    )["indices"].to(dtype=torch.int32)


def _shared_table_stride(block_table: torch.Tensor) -> int:
    if int(block_table.shape[0]) <= 1:
        return 0
    return int(block_table.stride(0))


_APPEND_CURRENT_DYNAMIC_ARGS = (
    "stride_history_row",
    "stride_table_row",
    "stride_out_row",
)
_APPEND_CURRENT_ALIGN_ARGS = (
    "history_ptr",
    "q_positions_ptr",
    "block_table_ptr",
    "request_ptr",
    "out_ptr",
    "counts_ptr",
)


@triton.jit(
    do_not_specialize=_APPEND_CURRENT_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _APPEND_CURRENT_DYNAMIC_ARGS + _APPEND_CURRENT_ALIGN_ARGS
    ),
)
def _append_current_region_kernel(
    history_ptr,
    q_positions_ptr,
    block_table_ptr,
    request_ptr,
    out_ptr,
    counts_ptr,
    stride_history_row,
    stride_table_row,
    stride_out_row,
    topk: tl.constexpr,
    region_size: tl.constexpr,
    regions_per_page: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Widen history to ``topk + 1`` and append the query's own region.

    History ``-1`` slots stay in place. The two stores are disjoint
    (``slots != history_count``) so the vector copy cannot race the scalar append.
    """
    row = tl.program_id(0)
    q_position = tl.load(q_positions_ptr + row).to(tl.int32)
    request = tl.load(request_ptr + row).to(tl.int32)
    current_region = tl.maximum(q_position // region_size, 0)
    history_count = tl.minimum(current_region, topk)

    slots = tl.arange(0, BLOCK_K)
    history = tl.load(
        history_ptr + row * stride_history_row + slots, mask=slots < topk, other=-1
    )
    tl.store(
        out_ptr + row * stride_out_row + slots,
        history,
        mask=(slots < topk + 1) & (slots != history_count),
    )

    page = tl.load(
        block_table_ptr
        + request * stride_table_row
        + current_region // regions_per_page
    )
    physical = page * regions_per_page + current_region % regions_per_page
    valid_tokens = tl.minimum(
        tl.maximum(q_position + 1 - current_region * region_size, 0), region_size
    )
    packed = physical | (valid_tokens << VALID_SHIFT)
    tl.store(
        out_ptr + row * stride_out_row + history_count,
        tl.where(page >= 0, packed, -1),
    )
    tl.store(counts_ptr + row, history_count + 1)


_ALL_REGIONS_DYNAMIC_ARGS = ("stride_table_row", "stride_out_row")
_ALL_REGIONS_ALIGN_ARGS = (
    "q_positions_ptr",
    "block_table_ptr",
    "request_ptr",
    "out_ptr",
    "counts_ptr",
)


@triton.jit(
    do_not_specialize=_ALL_REGIONS_DYNAMIC_ARGS,
    do_not_specialize_on_alignment=(
        _ALL_REGIONS_DYNAMIC_ARGS + _ALL_REGIONS_ALIGN_ARGS
    ),
)
def _prefill_all_regions_kernel(
    q_positions_ptr,
    block_table_ptr,
    request_ptr,
    out_ptr,
    counts_ptr,
    stride_table_row,
    stride_out_row,
    topk: tl.constexpr,
    region_size: tl.constexpr,
    regions_per_page: tl.constexpr,
    VALID_SHIFT: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Emit the select-everything row of a request that fits in ``topk``.

    Same output contract as scoring + ``_append_current_region_kernel``, but
    the history is the identity selection ``0..history_count-1``: the row is
    ``[h0..h_{c-1}, current, -1, ...]`` with count ``c + 1``. The two stores
    are disjoint (``slots != history_count``) so the vector fill cannot race
    the scalar append of the query's own region.
    """
    row = tl.program_id(0)
    q_position = tl.load(q_positions_ptr + row).to(tl.int32)
    request = tl.load(request_ptr + row).to(tl.int32)
    current_region = tl.maximum(q_position // region_size, 0)
    history_count = tl.minimum(current_region, topk)

    slots = tl.arange(0, BLOCK_K)
    page = tl.load(
        block_table_ptr + request * stride_table_row + slots // regions_per_page,
        mask=slots < history_count,
        other=-1,
    )
    physical = page * regions_per_page + slots % regions_per_page
    valid_tokens = tl.minimum(
        tl.maximum(q_position + 1 - slots * region_size, 0), region_size
    )
    word = tl.where(page >= 0, physical | (valid_tokens << VALID_SHIFT), -1)
    tl.store(
        out_ptr + row * stride_out_row + slots,
        word,
        mask=(slots < topk + 1) & (slots != history_count),
    )

    page = tl.load(
        block_table_ptr
        + request * stride_table_row
        + current_region // regions_per_page
    )
    physical = page * regions_per_page + current_region % regions_per_page
    valid_tokens = tl.minimum(
        tl.maximum(q_position + 1 - current_region * region_size, 0), region_size
    )
    packed = physical | (valid_tokens << VALID_SHIFT)
    tl.store(
        out_ptr + row * stride_out_row + history_count,
        tl.where(page >= 0, packed, -1),
    )
    tl.store(counts_ptr + row, history_count + 1)


def prefill_sparse_meta(
    logits: torch.Tensor,
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    region_size: int = REGION_BLOCK_SIZE,
    regions_per_page: int,
    history_lengths: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select history, then unconditionally append the query's region.

    ``history_lengths``/``cu_seqlens`` are step-invariant per tile; callers
    may pass cached copies instead of paying the div + zeros + (1,) kernel
    on every layer.
    """
    rows = int(logits.shape[0])
    device = logits.device
    k = int(topk)
    q_pos = q_positions.to(torch.int32).contiguous()
    if request_indices is None:
        request_indices = torch.zeros((rows,), device=device, dtype=torch.int32)
    req = request_indices.to(torch.int32).contiguous()
    table = block_table.to(torch.int32).contiguous()
    if history_lengths is None:
        history_lengths = torch.div(q_pos, int(region_size), rounding_mode="floor")
    history = region_topk_pack(
        logits,
        history_lengths,
        q_pos,
        table,
        req,
        topk=k,
        cu_seqlens=cu_seqlens,
        workspace=workspace,
    )
    packed = torch.empty((rows, k + 1), device=device, dtype=torch.int32)
    counts = torch.empty((rows,), device=device, dtype=torch.int32)
    if rows == 0:
        return packed, counts
    _append_current_region_kernel[(rows,)](
        history,
        q_pos,
        table,
        req,
        packed,
        counts,
        history.stride(0),
        _shared_table_stride(table),
        packed.stride(0),
        topk=k,
        region_size=int(region_size),
        regions_per_page=int(regions_per_page),
        VALID_SHIFT=PREFILL_REGION_VALID_SHIFT,
        BLOCK_K=_common.next_power_of_2(k + 1),
        num_warps=4,
    )
    return packed, counts


def prefill_sparse_meta_all_regions(
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    region_size: int = REGION_BLOCK_SIZE,
    regions_per_page: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``prefill_sparse_meta`` for rows whose whole history fits in top-k.

    When no request holds more regions than top-k, top-k keeps every region, so
    the indexer scores and the selector cannot change the selection. Only the
    logical-to-physical packing is left; one launch replaces the scoring GEMM,
    the pack and the append. Returns the same ``(packed, counts)`` contract.

    Every row of the batch must satisfy ``q_position // region_size <= topk``;
    callers gate on the step's region count, which bounds that.
    """
    rows = int(q_positions.shape[0])
    device = q_positions.device
    k = int(topk)
    q_pos = q_positions.to(torch.int32).contiguous()
    if request_indices is None:
        request_indices = torch.zeros((rows,), device=device, dtype=torch.int32)
    req = request_indices.to(torch.int32).contiguous()
    table = block_table.to(torch.int32).contiguous()
    packed = torch.empty((rows, k + 1), device=device, dtype=torch.int32)
    counts = torch.empty((rows,), device=device, dtype=torch.int32)
    if rows == 0:
        return packed, counts
    _prefill_all_regions_kernel[(rows,)](
        q_pos,
        table,
        req,
        packed,
        counts,
        _shared_table_stride(table),
        packed.stride(0),
        topk=k,
        region_size=int(region_size),
        regions_per_page=int(regions_per_page),
        VALID_SHIFT=PREFILL_REGION_VALID_SHIFT,
        BLOCK_K=_common.next_power_of_2(k + 1),
        num_warps=4,
    )
    return packed, counts


# ================== prefill meta end ==================


def _convert_decode_meta(
    ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    req_block_offsets: torch.Tensor,
    block_table: torch.Tensor,
    *,
    block_size: int = 8,
    window: int = 0,
    request_indices: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    sort_output: bool = True,
    sort_logical: bool = False,
    block_counts_out: torch.Tensor,
    block_packed_indices_out: torch.Tensor,
    fa_table_out: torch.Tensor | None = None,
    fa_seqlens_out: torch.Tensor | None = None,
    fa_empty_out: torch.Tensor | None = None,
    fa_cu_q_out: torch.Tensor | None = None,
    fa_cu_k_out: torch.Tensor | None = None,
    num_region_pages: int | None = None,
    fa_virtual_page_groups: int = 1,
) -> None:
    if int(window) != 0:
        raise ValueError(f"decode-meta adapter supports window == 0, got {window}")
    if int(block_size) != 8:
        raise ValueError(
            f"decode-meta adapter requires block_size == 8, got {block_size}"
        )
    from .decode_sparse_meta import (
        convert_region_block_topk_to_sparse_meta_step3p5 as convert,
    )

    convert(
        ids,
        query_start_loc,
        seq_lens,
        req_block_offsets,
        block_table,
        block_size=int(block_size),
        window=int(window),
        block_counts_out=block_counts_out,
        block_packed_indices_out=block_packed_indices_out,
        request_indices=request_indices,
        sort_output=bool(sort_output),
        sort_logical=bool(sort_logical),
        valid_rows=valid_rows,
        fa_table_out=fa_table_out,
        fa_seqlens_out=fa_seqlens_out,
        fa_empty_out=fa_empty_out,
        fa_cu_q_out=fa_cu_q_out,
        fa_cu_k_out=fa_cu_k_out,
        num_region_pages=num_region_pages,
        fa_virtual_page_groups=fa_virtual_page_groups,
    )


def decode_sparse_meta(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_counts_out: torch.Tensor,
    block_packed_indices_out: torch.Tensor,
    logical_num_regions: int | None = None,
    valid_rows: torch.Tensor | None = None,
    active_rows: int | None = None,
    fa_table_out: torch.Tensor | None = None,
    fa_seqlens_out: torch.Tensor | None = None,
    fa_empty_out: torch.Tensor | None = None,
    fa_cu_q_out: torch.Tensor | None = None,
    fa_cu_k_out: torch.Tensor | None = None,
    num_region_pages: int | None = None,
    fa_virtual_page_groups: int = 1,
    stable: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select decode top-k and pack ``start_token | phys << 32``.

    Writes into ``block_counts_out`` / ``block_packed_indices_out``.
    History is ``[0, row_ends)`` (decode row-starts are 0).
    ``logical_num_regions`` narrows the score view to the unpadded width;
    ``region_topk_ids`` then clamps each row's ``visible`` to that width.
    ``VLLM_STEP5_DSA_FORCE_STABLE_TOPK`` sorts selected logical ids inside
    the pack kernel so prefix-cache page remaps cannot reorder the packed
    list; otherwise the converter sorts by physical page.
    """

    k = int(topk)
    active = int(scores.shape[0]) if active_rows is None else int(active_rows)
    lengths = row_ends[:active].to(torch.int32)
    active_scores = scores[:active]
    if logical_num_regions is not None:
        logical = int(logical_num_regions)
        if logical <= 0 or logical > int(scores.shape[1]):
            raise ValueError(
                "logical_num_regions must be in (0, scores.shape[1]], got "
                f"logical_num_regions={logical}, seq_len={int(scores.shape[1])}"
            )
        # Decode row_ends are already min(history, num_regions). Narrow the
        # score view so region_topk_ids clamps `visible` to the logical width
        # in-kernel instead of launching a separate aten::clamp.
        active_scores = active_scores[:, :logical]
    raw = region_topk_ids(active_scores, lengths, topk=k)
    # A caller can disable only the metadata ordering pass when prefix cache
    # is off.  The selected logical regions and their values remain identical
    # because paged attention is permutation invariant.  Keep the environment
    # default for standalone callers and for prefix-cache correctness runs.
    stable = (
        bool(step5_envs.VLLM_STEP5_DSA_FORCE_STABLE_TOPK)
        if stable is None
        else bool(stable)
    )
    _convert_decode_meta(
        raw,
        query_start_loc,
        seq_lens,
        row_starts,
        block_table,
        block_size=REGION_BLOCK_SIZE,
        window=0,
        request_indices=request_indices,
        valid_rows=valid_rows,
        sort_output=not stable,
        sort_logical=stable,
        block_counts_out=block_counts_out if stable else block_counts_out[:active],
        block_packed_indices_out=(
            block_packed_indices_out if stable else block_packed_indices_out[:active]
        ),
        fa_table_out=fa_table_out,
        fa_seqlens_out=fa_seqlens_out,
        fa_empty_out=fa_empty_out,
        fa_cu_q_out=fa_cu_q_out,
        fa_cu_k_out=fa_cu_k_out,
        num_region_pages=num_region_pages,
        fa_virtual_page_groups=fa_virtual_page_groups,
    )
    return block_packed_indices_out, block_counts_out


# ---------------------------------------------------------------------------
# Triton prefill top-k backend
#
# ``region_topk_pack`` dispatches here when
# VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND == "triton"; the alternative is
# DeepGEMM's fp32_indexer_topk_selector_region_pack, selected by the same
# switch. Both are complete implementations -- this is not a fallback.
# DeepGEMM's stable arm is the counterpart of ``tie_policy="logical_id"``; its
# unordered arm is the counterpart of ``"atomic"`` and doubles as the tie
# reference below.
#
# C600U sampled-threshold prefill top-k with exact FP32 selection.
#
# Sampling only proposes a pivot. Full-row counts certify a bounded candidate
# set, parallel gather compacts it, and an exact selector packs the result.
# Cutoff ties can prefer smaller logical IDs or compete atomically inside one
# CTA per row, scanning 640-region rounds like DeepGEMM coarse12. An optional
# DeepGEMM reference replaces rows
# with ambiguous cutoff ties for accuracy diagnosis. Atomic/reference modes
# retain DeepGEMM's signed-zero ordering; the logical-ID mode treats signed
# zeros equally and emits selected history regions in ascending logical-ID
# order. Atomic/reference history output order is unspecified; the caller appends
# the current region after the live history. Row-local atomic admission is exact top-k, but
# does not reproduce DeepGEMM's per-thread atomic order or its selected tie IDs.
#
# Scratch is supplied by Step5's model-shared, per-virtual-engine workspace.
# Direct operator callers may omit it; those calls allocate their own scratch.
# There are no host scalar reads, D2H copies, or imports from benchmark code.
# ---------------------------------------------------------------------------


def candidate_capacity(topk: int) -> int:
    """Prefill top-k candidate capacity (rounded up). Not the decode width."""
    if not 0 < topk <= 2048:
        raise ValueError("Step5 Triton prefill top-k requires 1 <= topk <= 2048")
    return max(32, triton.next_power_of_2(2 * topk))


@triton.jit
def _score_keys(value, NORMALIZE_ZERO: tl.constexpr):
    bits = value.to(tl.uint32, bitcast=True)
    if NORMALIZE_ZERO:
        bits = tl.where(value == 0.0, 0, bits).to(tl.uint32)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)


@triton.jit
def _prefix_sum(values):
    size: tl.constexpr = values.shape[0]
    if size < 1024:
        return tl.cumsum(values, 0)
    else:
        matrix = values.reshape((size // 64, 64))
        local = tl.cumsum(matrix, 1)
        totals = tl.sum(matrix, 1)
        offsets = tl.cumsum(totals, 0) - totals
        return (local + offsets[:, None]).reshape((size,))


@triton.jit
def _prefill_topk_threshold(
    Scores,
    Lengths,
    Stats,
    Pairs,
    COLS: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    KEEP: tl.constexpr,
    NORMALIZE_ZERO: tl.constexpr,
    ATOMIC_TIES: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), COLS)
    pivot = tl.full((), 0, tl.uint32)
    count = length
    quota = tl.full((), 0, tl.int32)
    mode = tl.full((), 2, tl.int32)  # 0: refine; 1: exact cutoff; 2: all history.
    rounds = tl.full((), 0, tl.int32)
    # Slot 6 is a row-local tie admission counter in atomic mode and a logical-ID
    # cutoff in the other modes. Both are reset on every invocation.
    last_tie = tl.full((), 0 if ATOMIC_TIES else -1, tl.int32)
    tie_begin = tl.full((), 0, tl.int32)
    ambiguous_tie = tl.full((), False, tl.int1)
    lane = tl.arange(0, BLOCK)
    if length > K:
        sample_slot = tl.arange(0, SAMPLE)
        sample_col = (sample_slot // 64) * (length // (SAMPLE // 64)) + sample_slot % 64
        if K >= 64:
            sample_col = tl.where(sample_col < length, sample_col, sample_col - length)
        else:
            sample_col = sample_col % length
        values = tl.load(Scores + row * STRIDE + sample_col)
        samples = tl.topk(_score_keys(values, NORMALIZE_ZERO), KEEP)
        sample_rank = tl.arange(0, KEEP)
        rank_lo = tl.full((), 0, tl.int32)
        rank_hi = tl.full((), KEEP - 1, tl.int32)
        rank = tl.minimum(KEEP - 1, ((K + CAP) // 2) * SAMPLE // length)
        pivot = tl.max(tl.where(sample_rank == rank, samples, 0), 0)
        low = tl.full((), 0, tl.uint32)
        high = tl.full((), 0xFFFFFFFF, tl.uint32)
        mode = tl.full((), -1, tl.int32)
        # Sample-index search is followed by exact integer-key bisection.
        # Each unsuccessful probe strictly narrows one of these intervals.
        while mode < 0:
            greater_acc = tl.full((BLOCK,), 0, tl.int32)
            equal_acc = tl.full((BLOCK,), 0, tl.int32)
            for begin in range(0, length, BLOCK):
                col = begin + lane
                live = col < length
                if begin + BLOCK <= length:
                    value = tl.load(Scores + row * STRIDE + col)
                else:
                    value = tl.load(Scores + row * STRIDE + col, live, other=0.0)
                key = _score_keys(value, NORMALIZE_ZERO)
                greater_acc += (live & (key > pivot)).to(tl.int32)
                equal_acc += (live & (key == pivot)).to(tl.int32)
            greater = tl.sum(greater_acc, 0)
            equal = tl.sum(equal_acc, 0)
            rounds += 1
            if (greater > K) & (greater <= CAP):
                mode = tl.full((), 0, tl.int32)
                count = greater
            elif (greater <= K) & (greater + equal >= K):
                mode = tl.full((), 1, tl.int32)
                count = tl.full((), K, tl.int32)
                quota = K - greater
                ambiguous_tie = (quota > 0) & (equal > quota)
                if ATOMIC_TIES:
                    # Parallel gather keeps only strict winners for ambiguous
                    # rows with too many candidates. Bounded ties are gathered
                    # in full so finish can locate their last 640-region round.
                    candidates = greater + equal
                    count = tl.where(
                        ambiguous_tie,
                        tl.where(candidates <= CAP, candidates, greater),
                        count,
                    )
            else:
                if greater > CAP:
                    low = tl.maximum(low, pivot + 1)
                    if rank_lo <= rank_hi:
                        rank_hi = tl.minimum(rank_hi, rank - 1)
                else:
                    high = tl.minimum(high, pivot - 1)
                    if rank_lo <= rank_hi:
                        rank_lo = tl.maximum(rank_lo, rank + 1)
                if rank_lo <= rank_hi:
                    rank = (rank_lo + rank_hi) // 2
                    pivot = tl.max(tl.where(sample_rank == rank, samples, 0), 0)
                else:
                    pivot = low + ((high - low) >> 1)
        if (mode == 1) & (quota > 0) & (not ATOMIC_TIES):
            # Find the logical ID of the last admitted equal-score entry.
            # Gather can then run in parallel without using CTA arrival order
            # to decide which ties survive. Equal rows stop after K entries.
            seen = tl.full((), 0, tl.int32)
            begin = tl.full((), 0, tl.int32)
            while (seen < quota) & (begin < length):
                col = begin + lane
                live = col < length
                if begin + BLOCK <= length:
                    value = tl.load(Scores + row * STRIDE + col)
                else:
                    value = tl.load(Scores + row * STRIDE + col, live, other=0.0)
                tie_mask = live & (_score_keys(value, NORMALIZE_ZERO) == pivot)
                tie_rank = seen + _prefix_sum(tie_mask.to(tl.int32))
                last_tie = tl.maximum(
                    last_tie,
                    tl.max(tl.where(tie_mask & (tie_rank == quota), col, -1), 0),
                )
                seen += tl.sum(tie_mask.to(tl.int32), 0)
                begin += BLOCK
        if ATOMIC_TIES:
            if (mode == 1) & ambiguous_tie & (count < K):
                # Large tie sets do not fit Pairs. Locate their last scan round
                # here with one warp, instead of a low-occupancy 1024-thread
                # CTA repeatedly scanning the whole row in the final pass.
                remaining = quota
                searching = tl.full((), True, tl.int1)
                while searching & (tie_begin < length):
                    col = tie_begin + lane
                    live = (lane < 640) & (col < length)
                    value = tl.load(Scores + row * STRIDE + col, live, other=0.0)
                    equal = live & (_score_keys(value, False) == pivot)
                    in_round = tl.sum(equal.to(tl.int32), 0)
                    if in_round >= remaining:
                        searching = tl.full((), False, tl.int1)
                    else:
                        remaining -= in_round
                        tie_begin += 640
                quota = remaining
                count = K - remaining
    tl.store(Stats + row * 8, pivot.to(tl.int32))
    tl.store(Stats + row * 8 + 1, count)
    tl.store(Stats + row * 8 + 2, quota)
    tl.store(Stats + row * 8 + 3, mode)
    tl.store(Stats + row * 8 + 4, rounds)
    tl.store(Stats + row * 8 + 5, 0)  # Gather reservation counter.
    tl.store(Stats + row * 8 + 6, last_tie)
    tie_state = ambiguous_tie.to(tl.int32)
    if ATOMIC_TIES:
        tie_state = tl.where(ambiguous_tie, tie_begin + 1, 0)
    tl.store(Stats + row * 8 + 7, tie_state)
    pad = tl.arange(0, 2 * CAP)
    tl.store(Pairs + row * 2 * CAP + pad, 0)


@triton.jit
def _prefill_topk_gather(
    Scores,
    Lengths,
    Stats,
    Pairs,
    COLS: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    NORMALIZE_ZERO: tl.constexpr,
    ATOMIC_TIES: tl.constexpr,
):
    row = tl.program_id(0) // TILES
    tile = tl.program_id(0) % TILES
    slot = tl.arange(0, BLOCK)
    col = tile * BLOCK + slot
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), COLS)
    live = col < length
    mode = tl.load(Stats + row * 8 + 3)
    pivot = tl.load(Stats + row * 8).to(tl.uint32)
    if (tile + 1) * BLOCK <= length:
        value = tl.load(Scores + row * STRIDE + col)
    else:
        value = tl.load(Scores + row * STRIDE + col, live, other=0.0)
    key = _score_keys(value, NORMALIZE_ZERO)
    selected = live & (key > pivot)
    if mode == 2:
        selected = live
    elif mode == 1:
        if ATOMIC_TIES:
            tie_state = tl.load(Stats + row * 8 + 7)
            equal = live & (key == pivot)
            if tie_state != 0:
                selected |= equal & (
                    (tl.load(Stats + row * 8 + 1) > K) | (col < tie_state - 1)
                )
            elif tl.load(Stats + row * 8 + 2) > 0:
                selected |= equal
        else:
            last_tie = tl.load(Stats + row * 8 + 6)
            selected |= live & (key == pivot) & (col <= last_tie)
    count = tl.sum(selected.to(tl.int32), 0)
    if count > 0:
        base = tl.atomic_add(Stats + row * 8 + 5, count, sem="relaxed")
        destination = base + _prefix_sum(selected.to(tl.int32)) - 1
        tl.store(Pairs + row * 2 * CAP + destination, key.to(tl.int32), selected)
        tl.store(Pairs + row * 2 * CAP + CAP + destination, col, selected)


@triton.jit
def _row_tie_prefix(equal, logical, slot, quota):
    # All ties in earlier coarse12 scan rounds are unconditionally admitted.
    # Sorting only finds the last round; competition inside it stays atomic.
    ids = tl.sort(tl.where(equal, logical, 0x7FFFFFFF), descending=False)
    last = tl.max(tl.where(slot == quota - 1, ids, -1), 0)
    begin = (last // 640) * 640
    earlier = equal & (logical < begin)
    return earlier, quota - tl.sum(earlier.to(tl.int32), 0), begin


@triton.jit
def _prefill_topk_finish(
    Pairs,
    Stats,
    Positions,
    Table,
    Owners,
    Output,
    TieReference,
    TABLE_STRIDE: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    USE_DEEP_GEMM_TIES: tl.constexpr,
    ATOMIC_TIES: tl.constexpr,
    SORT_LOGICAL: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, CAP)
    key = tl.load(Pairs + row * 2 * CAP + slot).to(tl.uint32)
    logical = tl.load(Pairs + row * 2 * CAP + CAP + slot)
    count = tl.load(Stats + row * 8 + 1)
    live = slot < count
    selected = live
    tie_state = tl.load(Stats + row * 8 + 7)
    ambiguous_tie = tie_state != 0
    tie_begin = tl.full((), 0, tl.int32)
    if ATOMIC_TIES:
        tie_begin = tl.maximum(tie_state - 1, 0)
    use_reference = tl.full((), False, tl.int1)
    if USE_DEEP_GEMM_TIES:
        use_reference = ambiguous_tie
    if tl.load(Stats + row * 8 + 3) == 0:
        low = tl.min(tl.where(live, key, 0xFFFFFFFF), 0).to(tl.uint32)
        high = tl.max(tl.where(live, key, 0), 0).to(tl.uint32)
        while low < high:
            middle = low + ((high - low) >> 1) + ((high - low) & 1)
            above = tl.sum((live & (key >= middle)).to(tl.int32), 0)
            if above == K:
                low, high = middle, middle
            elif above > K:
                low = middle
            else:
                high = middle - 1
        greater = live & (key > low)
        equal = live & (key == low)
        needed = K - tl.sum(greater.to(tl.int32), 0)
        equal_count = tl.sum(equal.to(tl.int32), 0)
        selected = greater | equal
        if equal_count > needed:
            ambiguous_tie = tl.full((), True, tl.int1)
            if USE_DEEP_GEMM_TIES:
                use_reference = tl.full((), True, tl.int1)
            elif ATOMIC_TIES:
                earlier, remaining, tie_begin = _row_tie_prefix(
                    equal,
                    logical,
                    slot,
                    needed,
                )
                selected = greater | earlier
                # Publish the refined cutoff for the row-local tie pass.
                tl.store(Stats + row * 8, low.to(tl.int32))
                tl.store(Stats + row * 8 + 2, remaining)
            else:
                # Candidate slots are atomic reservations, not logical order.
                ids = tl.sort(tl.where(equal, logical, 0x7FFFFFFF), descending=False)
                cutoff = tl.max(tl.where(slot == needed - 1, ids, -1), 0)
                selected = greater | (equal & (logical <= cutoff))
    elif ATOMIC_TIES:
        if ambiguous_tie & (count > K):
            cutoff = tl.load(Stats + row * 8).to(tl.uint32)
            greater = live & (key > cutoff)
            equal = live & (key == cutoff)
            quota = tl.load(Stats + row * 8 + 2)
            earlier, remaining, tie_begin = _row_tie_prefix(
                equal,
                logical,
                slot,
                quota,
            )
            selected = greater | earlier
            tl.store(Stats + row * 8 + 2, remaining)
    # Suppress all candidate stores for a replaced row, including when the
    # equal-score candidate group is larger than K. Copy the full reference
    # history so its exact atomic choices and output order survive unchanged.
    selected &= ~use_reference
    if SORT_LOGICAL:
        sentinel = tl.full((CAP,), 0x7FFFFFFF, tl.int32)
        sorted_logical = tl.sort(
            tl.where(selected, logical, sentinel), descending=False
        )
        selected = sorted_logical != sentinel
        logical = tl.where(selected, sorted_logical, 0)
        destination = slot
    else:
        destination = _prefix_sum(selected.to(tl.int32)) - 1
    owner = tl.load(Owners + row)
    position = tl.load(Positions + row)
    page = tl.load(Table + owner * TABLE_STRIDE + logical // 2, selected, other=-1)
    physical = page * 2 + logical % 2
    valid = tl.minimum(tl.maximum(position + 1 - logical * 8, 0), 8)
    word = tl.where(page >= 0, physical | (valid << 24), -1)
    tl.store(Output + row * K + destination, word, selected)
    if SORT_LOGICAL:
        tl.store(Output + row * K + slot, -1, (slot < K) & (~selected))
    else:
        tl.store(
            Output + row * K + slot, -1, (slot < K) & (slot >= count) & ~use_reference
        )
    # Zero means no ambiguous tie. Atomic rows encode 1 + the first logical
    # index still to scan, retaining the existing boolean interpretation.
    tie_state = ambiguous_tie.to(tl.int32)
    if ATOMIC_TIES:
        tie_state = tl.where(ambiguous_tie, tie_begin + 1, 0)
    tl.store(Stats + row * 8 + 7, tie_state)
    if USE_DEEP_GEMM_TIES:
        reference = tl.load(
            TieReference + row * K + slot, (slot < K) & use_reference, other=-1
        )
        tl.store(Output + row * K + slot, reference, (slot < K) & use_reference)


@triton.jit
def _prefill_topk_row_ties(
    Scores,
    Lengths,
    Stats,
    Positions,
    Table,
    Owners,
    Output,
    COLS: tl.constexpr,
    STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tie_state = tl.load(Stats + row * 8 + 7)
    if tie_state == 0:
        return
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), COLS)
    cutoff = tl.load(Stats + row * 8).to(tl.uint32)
    quota = tl.load(Stats + row * 8 + 2)
    owner = tl.load(Owners + row)
    position = tl.load(Positions + row)
    lane = tl.arange(0, BLOCK)
    begin = tie_state - 1
    # DeepGEMM coarse12 scans with 640 threads. All competitors from a row
    # stay in one CTA and finish a round before visiting later logical IDs.
    # 16 native 64-lane warps give one physical thread per active index;
    # the remaining 384 lanes are masked off. Cross-CTA arrival order can
    # no longer choose a distant tile and inflate the attention union.
    logical = begin + lane
    live = (lane < 640) & (logical < length)
    value = tl.load(Scores + row * STRIDE + logical, live, other=0.0)
    equal = live & (_score_keys(value, False) == cutoff)
    counters = Stats + row * 8 + 6 + tl.full((BLOCK,), 0, tl.int32)
    ticket = tl.atomic_add(counters, 1, mask=equal, sem="relaxed")
    selected = equal & (ticket < quota)
    page = tl.load(Table + owner * TABLE_STRIDE + logical // 2, selected, other=-1)
    physical = page * 2 + logical % 2
    valid = tl.minimum(tl.maximum(position + 1 - logical * 8, 0), 8)
    word = tl.where(page >= 0, physical | (valid << 24), -1)
    tl.store(Output + row * K + (K - quota) + ticket, word, selected)


def region_topk_pack_triton(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    *,
    topk: int,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    tie_reference: torch.Tensor | None = None,
    tie_policy: str = "logical_id",
) -> torch.Tensor:
    """Select history and return ``phys | valid<<24`` int32 ``[rows, topk]``.

    Metadata uses contiguous int32 rows. Scores can be a row slice of a
    larger logits buffer. ``workspace`` is ``(stats [rows,8], pairs [rows,2*cap])``;
    calls on the same workspace must be ordered on the same compute stream.
    ``tie_policy="logical_id"`` emits selected history regions sorted in
    ascending logical-ID order. An optional packed DeepGEMM
    ``tie_reference [rows,topk]`` is copied only for ambiguous boundary-tie
    rows; Stats column 7 reports those rows.
    ``tie_policy="atomic"`` uses Triton alone with row-local atomic admission
    in 640-region rounds; it does not reproduce DeepGEMM's exact tie IDs.
    Supplying ``tie_reference`` retains the reference diagnostic behavior.
    """
    rows, cols = logits.shape
    cap = candidate_capacity(topk)
    if tie_policy not in ("logical_id", "atomic", "deep_gemm"):
        raise ValueError(
            "Triton prefill tie policy must be logical_id, atomic or deep_gemm"
        )
    if tie_policy == "deep_gemm" and tie_reference is None:
        raise ValueError("deep_gemm tie policy requires a packed reference")
    if tie_policy == "atomic" and tie_reference is not None:
        raise ValueError(
            "atomic tie policy runs entirely in Triton without a reference"
        )
    atomic_ties = tie_policy == "atomic"
    normalize_zero = not atomic_ties and tie_reference is None
    if logits.dtype != torch.float32 or not logits.is_cuda or logits.stride(1) != 1:
        raise ValueError("Triton prefill top-k needs GPU row-contiguous FP32 logits")
    lengths = lengths.to(dtype=torch.int32).contiguous()
    q_positions = q_positions.to(dtype=torch.int32).contiguous()
    request_indices = request_indices.to(dtype=torch.int32).contiguous()
    for tensor in (lengths, q_positions, request_indices):
        if tensor.shape != (rows,) or tensor.device != logits.device:
            raise ValueError(
                "prefill top-k metadata must have one value per logits row"
            )
    if (
        block_table.dtype != torch.int32
        or block_table.device != logits.device
        or block_table.stride(1) != 1
    ):
        raise ValueError("prefill top-k block table must be GPU row-contiguous int32")
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    if not rows:
        return out
    if not cols:
        return out.fill_(-1)
    if tie_reference is not None and (
        tie_reference.shape != (rows, topk)
        or tie_reference.dtype != torch.int32
        or tie_reference.device != logits.device
        or not tie_reference.is_contiguous()
    ):
        raise ValueError(
            "DeepGEMM tie reference must be contiguous GPU int32 [rows,topk]"
        )
    if workspace is None:
        stats = torch.empty((rows, 8), dtype=torch.int32, device=logits.device)
        pairs = torch.empty((rows, 2 * cap), dtype=torch.int32, device=logits.device)
    else:
        stats, pairs = workspace
        for tensor, shape in ((stats, (rows, 8)), (pairs, (rows, 2 * cap))):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.int32
                or tensor.device != logits.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("prefill top-k scratch does not match this launch")
    _prefill_topk_threshold[(rows,)](
        logits,
        lengths,
        stats,
        pairs,
        COLS=cols,
        STRIDE=logits.stride(0),
        K=topk,
        CAP=cap,
        BLOCK=1024,
        SAMPLE=1024,
        KEEP=64,
        NORMALIZE_ZERO=normalize_zero,
        ATOMIC_TIES=atomic_ties,
        num_warps=1,
        num_stages=1,
    )
    tiles = triton.cdiv(cols, 1024)
    _prefill_topk_gather[(rows * tiles,)](
        logits,
        lengths,
        stats,
        pairs,
        COLS=cols,
        STRIDE=logits.stride(0),
        K=topk,
        CAP=cap,
        BLOCK=1024,
        TILES=tiles,
        num_warps=1,
        num_stages=1,
        NORMALIZE_ZERO=normalize_zero,
        ATOMIC_TIES=atomic_ties,
    )
    _prefill_topk_finish[(rows,)](
        pairs,
        stats,
        q_positions,
        block_table,
        request_indices,
        out,
        tie_reference if tie_reference is not None else out,
        TABLE_STRIDE=block_table.stride(0),
        K=topk,
        CAP=cap,
        USE_DEEP_GEMM_TIES=tie_reference is not None,
        ATOMIC_TIES=atomic_ties,
        SORT_LOGICAL=not atomic_ties and tie_reference is None,
        num_warps=1,
        num_stages=1,
    )
    if atomic_ties:
        _prefill_topk_row_ties[(rows,)](
            logits,
            lengths,
            stats,
            q_positions,
            block_table,
            request_indices,
            out,
            COLS=cols,
            STRIDE=logits.stride(0),
            TABLE_STRIDE=block_table.stride(0),
            K=topk,
            BLOCK=1024,
            num_warps=16,
            num_stages=1,
        )
    return out
