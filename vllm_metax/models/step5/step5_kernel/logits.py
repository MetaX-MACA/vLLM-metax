# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Indexer logits: per-head ReLU then weighted sum (MetaX portable).

Formula matches ``kernel.py::indexer_logits`` / ``operator_parity.torch_ref``:

    score[q, r] = sum_h relu(q[q,h] · k[r]) * w[q,h]

Heads cannot be fused into one matmul: ReLU is inside the sum and ``w`` is
signed, so the final score may be negative. Exact zeros are common (~6.25%
with 4 heads) and are load-bearing for top-k tie-break.

Production vLLM calls the paged GQA entry points. This module keeps those
signatures but reads CSA's logical ``mean_cache[page, fragment, head, dim]``
— no Hopper WGMMA XOR-swizzle. Prefill paged logits gather that cache
then call DeepGEMM ``fp8_mqa_logits`` (identity K scale). Decode scores
the same pages with ``deep_gemm.fp8_paged_region_indexer_logits``, which is
specialized on H=4, D=256 and ``q_len`` of 1 or 4; any other geometry is
rejected rather than re-routed.
Decode has two entries: ``decode_paged_logits_q1`` scores one row per
token, and ``decode_paged_logits_q4`` packs each MTP request into a
``q_len=4`` band, then scatters scores back onto token rows. Both pass
``q``, ``weights`` and ``out`` through as ``[tokens, groups, ...]`` in
one ``fp8_paged_region_indexer_logits`` call. A token's window is shared
by every group; ``groups`` is ``q``'s group axis, including ``groups=1``.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch
from vllm.logger import init_logger

from . import _common

from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_fp8_region_indexer_logits_impl: Optional[Callable[..., None]] = None
_fp8_region_indexer_logits_resolved = False


def _to_e4m3(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.uint8:
        tensor = tensor.view(torch.float8_e4m3fn)
    if tensor.dtype != torch.float8_e4m3fn:
        tensor = tensor.to(torch.float8_e4m3fn)
    return tensor


_region_indexer_maca: Optional[Callable[..., None]] = None
_region_indexer_mma: Optional[Callable[[], bool]] = None
_region_indexer_unavailable: Optional[str] = None


def _region_indexer_maca_impl() -> tuple[Optional[Callable[..., None]], Optional[str]]:
    """Return the maca_c entry, or ``(None, reason)`` when it cannot be used."""
    global _region_indexer_maca, _region_indexer_mma, _region_indexer_unavailable
    if _region_indexer_unavailable is not None:
        return None, _region_indexer_unavailable
    if _region_indexer_maca is None:
        try:
            from .region_deep_gemm import (
                fp8_paged_region_indexer_logits,
                has_fp8_paged_region_indexer_logits,
                support_fp8_mma,
            )
        except ImportError as exc:
            _region_indexer_unavailable = (
                "vllm_metax.utils.deep_gemm does not export "
                "fp8_paged_region_indexer_logits / "
                f"has_fp8_paged_region_indexer_logits / support_fp8_mma: {exc}"
            )
            return None, _region_indexer_unavailable
        if not has_fp8_paged_region_indexer_logits():
            _region_indexer_unavailable = (
                "vllm_metax.utils.deep_gemm.has_fp8_paged_region_indexer_logits() "
                "returned False: the installed deep_gemm build exposes no "
                'fp8_paged_region_indexer_logits. Check with: python -c "'
                "import vllm_metax.models.step5.step5_kernel.region_deep_gemm as d; "
                'print(d.__file__, d.has_fp8_paged_region_indexer_logits())"'
            )
            return None, _region_indexer_unavailable
        _region_indexer_maca = fp8_paged_region_indexer_logits
        _region_indexer_mma = support_fp8_mma
    assert _region_indexer_mma is not None
    if not _region_indexer_mma():
        try:
            device_name = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception as exc:  # pragma: no cover - no visible device
            device_name = f"<unavailable: {exc}>"
        _region_indexer_unavailable = (
            "support_fp8_mma() returned False: this device has no native FP8 "
            f"MMA, which deep_gemm.fp8_paged_region_indexer_logits requires. "
            f"Device: {device_name}."
        )
        return None, _region_indexer_unavailable
    return _region_indexer_maca, None


def _require_region_indexer_maca(*, where: str, detail: str) -> Callable[..., None]:
    """Return the maca_c region-indexer entry, or raise with the call context."""
    impl, reason = _region_indexer_maca_impl()
    if impl is None:
        raise RuntimeError(
            f"Step5 paged region indexer: {where} has no scorer available, so "
            "this decode step cannot produce indexer logits.\n"
            f"  probe: {reason}\n"
            f"  call: {detail}\n"
            "  The path uses deep_gemm.fp8_paged_region_indexer_logits with "
            'backend="maca_c" only; no Triton fallback is compiled in.'
        )
    return impl


def _as_region_indexer_q(q: torch.Tensor) -> torch.Tensor:
    q_fp8 = _to_e4m3(q)
    if q_fp8.is_contiguous():
        return q_fp8
    return q_fp8.contiguous()


def _as_region_indexer_weights(weights: torch.Tensor) -> torch.Tensor:
    if weights.dtype == torch.float32 and int(weights.stride(-1)) == 1:
        return weights
    if weights.dtype != torch.float32:
        weights = weights.to(dtype=torch.float32)
    if int(weights.stride(-1)) == 1:
        return weights
    return weights.contiguous()


def _as_region_indexer_cache(mean_cache: torch.Tensor) -> torch.Tensor:
    if mean_cache.dtype == torch.uint8:
        return mean_cache.view(torch.float8_e4m3fn)
    return mean_cache


def _score_paged_region_indexer_maca(
    impl: Callable[..., None],
    q: torch.Tensor,
    weights: torch.Tensor,
    mean_cache: torch.Tensor,
    block_table: torch.Tensor,
    table_idx: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    *,
    q_len: int,
    valid_tokens: torch.Tensor | None,
) -> None:
    impl(
        _as_region_indexer_q(q),
        _as_region_indexer_weights(weights),
        _as_region_indexer_cache(mean_cache),
        block_table,
        table_idx.reshape(-1),
        row_ends.reshape(-1),
        out,
        row_starts=row_starts.reshape(-1),
        q_len=int(q_len),
        valid_tokens=(None if valid_tokens is None else valid_tokens.reshape(-1)),
        backend="maca_c",
    )


def _prefill_q_as_fp8(index_q: torch.Tensor) -> torch.Tensor:
    """``[Q, 1, H, D]`` → contiguous ``[Q, H, D]`` e4m3 without a copy when possible."""
    q = index_q[:, 0]
    if q.dtype == torch.float8_e4m3fn:
        return q if q.is_contiguous() else q.contiguous()
    return _to_e4m3(q.contiguous())


def _resolve_fp8_region_indexer_logits() -> Optional[Callable[..., None]]:
    """The non-paged maca_c band the per-request prefill route scores with.

    It honours ``cu_seq_len_k_start/ke`` unconditionally (the Triton band does
    not), and its stores are ``block_kv``-tile wide, so the caller's row stride
    must cover ``align(k_len, 128)``.
    """
    global _fp8_region_indexer_logits_impl, _fp8_region_indexer_logits_resolved
    if _fp8_region_indexer_logits_resolved:
        return _fp8_region_indexer_logits_impl
    _fp8_region_indexer_logits_resolved = True
    try:
        from .region_deep_gemm import fp8_region_indexer_logits
    except ImportError:
        _fp8_region_indexer_logits_impl = None
        return None
    _fp8_region_indexer_logits_impl = fp8_region_indexer_logits
    return _fp8_region_indexer_logits_impl


def _workspace_1d(
    buf: Optional[torch.Tensor],
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reuse a caller-owned 1-D scratch row when it is large enough."""
    if (
        buf is not None
        and buf.device == device
        and buf.dtype == dtype
        and int(buf.numel()) >= n
    ):
        return buf.reshape(-1)[:n]
    return torch.empty((n,), device=device, dtype=dtype)


@triton.jit
def _decode_kv_windows_kernel(
    row_req_idx_ptr,
    row_table_idx_ptr,
    valid_requests_ptr,
    valid_tokens_ptr,
    row_starts_ptr,
    row_ends_ptr,
    ks_ptr,
    ke_ptr,
    starts_ptr,
    ends_ptr,
    req_ptr,
    stride_req_idx,
    stride_table_idx,
    stride_starts_b,
    stride_starts_q,
    stride_ends_b,
    stride_ends_q,
    batch_size,
    q_len,
    max_regions,
    table_rows,
    HAS_STARTS: tl.constexpr,
    HAS_ENDS: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Fused decode row-valid + slot-ok + per-row ks/ke windows."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n_rows = batch_size * q_len
    row_ok = rows < n_rows
    b = rows // q_len
    q = rows - b * q_len
    n_req = tl.load(valid_requests_ptr).to(tl.int64)
    n_tok = tl.load(valid_tokens_ptr).to(tl.int64)
    row_req = tl.load(
        row_req_idx_ptr + b * stride_req_idx,
        mask=row_ok,
        other=0,
    ).to(tl.int64)
    row_table = tl.load(
        row_table_idx_ptr + b * stride_table_idx,
        mask=row_ok,
        other=0,
    ).to(tl.int64)
    b_i64 = b.to(tl.int64)
    q_i64 = q.to(tl.int64)
    # Specialized integer kernel args are Python ints (q_len=1 on the
    # production decode path) and have no `.to()`.
    q_len_i64 = tl.full((), q_len, tl.int64)
    table_rows_i64 = tl.full((), table_rows, tl.int64)
    max_regions_i64 = tl.full((), max_regions, tl.int64)
    row_valid = (
        row_ok
        & (b_i64 < n_tok)
        & (row_req >= 0)
        & (row_req < n_req)
        & (row_table >= 0)
        & (row_table < table_rows_i64)
    )
    slot_ok = (b_i64 * q_len_i64 + q_i64) < n_tok
    valid = row_valid & slot_ok

    start = tl.zeros((BLOCK,), dtype=tl.int64)
    if HAS_STARTS:
        start = tl.load(
            row_starts_ptr + b * stride_starts_b + q * stride_starts_q,
            mask=row_ok,
            other=0,
        ).to(tl.int64)
    end = tl.full((BLOCK,), 0, dtype=tl.int64) + max_regions_i64
    if HAS_ENDS:
        end = tl.load(
            row_ends_ptr + b * stride_ends_b + q * stride_ends_q,
            mask=row_ok,
            other=0,
        ).to(tl.int64)
    start = tl.maximum(start, 0)
    start = tl.minimum(start, max_regions_i64)
    end = tl.maximum(end, 0)
    end = tl.minimum(end, max_regions_i64)
    end = tl.maximum(end, start)
    start = tl.where(valid, start, 0)
    end = tl.where(valid, end, 0)
    window = b_i64 * max_regions_i64
    tl.store(ks_ptr + rows, (window + start).to(tl.int32), mask=row_ok)
    tl.store(ke_ptr + rows, (window + end).to(tl.int32), mask=row_ok)
    tl.store(starts_ptr + rows, start.to(tl.int32), mask=row_ok)
    tl.store(ends_ptr + rows, end.to(tl.int32), mask=row_ok)
    tl.store(req_ptr + rows, b_i64.to(tl.int32), mask=row_ok)


def _decode_window_in_strides(
    values: Optional[torch.Tensor],
    batch_size: int,
    q_len: int,
) -> tuple[int, int]:
    if values is None:
        return 0, 0
    if values.dim() == 1:
        if int(values.numel()) < batch_size:
            raise ValueError(
                "decode window vector must cover every batch row, "
                f"got {int(values.numel())} < {batch_size}"
            )
        return int(values.stride(0)), 0
    if int(values.shape[0]) != batch_size or int(values.shape[1]) != q_len:
        raise ValueError(
            "decode window tensor must be [B] or [B, Q], "
            f"got {tuple(values.shape)} vs ({batch_size}, {q_len})"
        )
    return int(values.stride(0)), int(values.stride(1))


def _decode_kv_windows_fused(
    *,
    batch_size: int,
    q_len: int,
    max_regions: int,
    row_req_idx: torch.Tensor,
    row_table_idx: torch.Tensor,
    valid_requests: torch.Tensor,
    valid_tokens: torch.Tensor,
    table_rows: int,
    device: torch.device,
    row_starts: Optional[torch.Tensor] = None,
    row_ends: Optional[torch.Tensor] = None,
    ks: Optional[torch.Tensor] = None,
    ke: Optional[torch.Tensor] = None,
    starts: Optional[torch.Tensor] = None,
    ends: Optional[torch.Tensor] = None,
    req: Optional[torch.Tensor] = None,
    block: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One Triton launch for the decode row mask, slot mask and K/V windows.

    Replaces the former arange/compare/where/clamp/add chain. Scratch buffers
    are reused when the caller passes CUDA-graph workspaces.
    """
    n_rows = int(batch_size) * int(q_len)
    ks = _workspace_1d(ks, n_rows, device, torch.int32)
    ke = _workspace_1d(ke, n_rows, device, torch.int32)
    starts = _workspace_1d(starts, n_rows, device, torch.int32)
    ends = _workspace_1d(ends, n_rows, device, torch.int32)
    req = _workspace_1d(req, n_rows, device, torch.int32)
    stride_starts_b, stride_starts_q = _decode_window_in_strides(
        row_starts, batch_size, q_len
    )
    stride_ends_b, stride_ends_q = _decode_window_in_strides(
        row_ends, batch_size, q_len
    )
    starts_in = row_starts if row_starts is not None else ks
    ends_in = row_ends if row_ends is not None else ke
    _decode_kv_windows_kernel[(triton.cdiv(n_rows, block),)](
        row_req_idx.reshape(-1),
        row_table_idx.reshape(-1),
        valid_requests.reshape(-1),
        valid_tokens.reshape(-1),
        starts_in,
        ends_in,
        ks,
        ke,
        starts,
        ends,
        req,
        int(row_req_idx.reshape(-1).stride(0)),
        int(row_table_idx.reshape(-1).stride(0)),
        stride_starts_b,
        stride_starts_q,
        stride_ends_b,
        stride_ends_q,
        batch_size,
        q_len,
        max_regions,
        table_rows,
        HAS_STARTS=row_starts is not None,
        HAS_ENDS=row_ends is not None,
        BLOCK=block,
    )
    return ks, ke, starts, ends, req


@triton.jit
def _prefill_gather_logical_keys_fp8_kernel(
    cache_ptr,
    block_table_ptr,
    table_idx_ptr,
    output_ptr,
    stride_cache_page,
    stride_cache_slot,
    stride_cache_dim,
    stride_table_row,
    stride_table_col,
    summaries_per_page,
    num_pages,
    table_cols,
    table_rows,
    num_regions,
    head_dim,
    k_lens_ptr,
    HAS_TABLE_IDX: tl.constexpr,
    HAS_K_LENS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Gather paged FP8 summaries directly into request-major FP8 keys."""
    request = tl.program_id(0)
    regions = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    dims = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)

    region_ok = regions < num_regions
    if HAS_K_LENS:
        # A per-request live-window bound: rows past it sit in the band's
        # padding columns, which the consumer clamps its reads away. Skip
        # them so one long request's band does not drag every other
        # request's full slab through DRAM.
        k_len = tl.load(k_lens_ptr + request)
        region_ok = region_ok & (regions < k_len)
    page_col = regions // summaries_per_page
    slot = regions - page_col * summaries_per_page
    page_col_safe = tl.minimum(page_col, table_cols - 1)
    if HAS_TABLE_IDX:
        table_row = tl.load(table_idx_ptr + request).to(tl.int64)
        table_row = tl.maximum(tl.minimum(table_row, table_rows - 1), 0)
    else:
        table_row = request.to(tl.int64)

    phys = tl.load(
        block_table_ptr
        + table_row * stride_table_row
        + page_col_safe * stride_table_col,
        mask=region_ok,
        other=-1,
    ).to(tl.int64)
    page_ok = region_ok & (page_col < table_cols) & (phys >= 0) & (phys < num_pages)
    phys_safe = tl.maximum(tl.minimum(phys, num_pages - 1), 0)

    values = tl.load(
        cache_ptr
        + phys_safe[:, None] * stride_cache_page
        + slot[:, None] * stride_cache_slot
        + dims[None, :] * stride_cache_dim,
        mask=page_ok[:, None] & (dims[None, :] < head_dim),
        other=0.0,
    )
    output_offsets = (
        request.to(tl.int64) * num_regions + regions[:, None].to(tl.int64)
    ) * head_dim + dims[None, :].to(tl.int64)
    tl.store(
        output_ptr + output_offsets,
        values,
        mask=region_ok[:, None] & (dims[None, :] < head_dim),
    )


def _prefill_gather_logical_keys_fp8(
    mean_cache: torch.Tensor,
    block_table: torch.Tensor,
    num_regions: int,
    *,
    out: Optional[torch.Tensor] = None,
    table_idx: Optional[torch.Tensor] = None,
    k_lens: Optional[torch.Tensor] = None,
    region_bound: Optional[int] = None,
) -> torch.Tensor:
    """Paged gather into the layout consumed by FP8 MQA logits.

    The FP8 fast path replaces the request table arange, page/slot tensors,
    index/index_select, FP8-to-BF16 widening, invalid-page where, and the
    subsequent BF16-to-FP8 copy. Prefill uses identity table rows
    (``table_idx is None``). Decode passes ``row_table_idx`` when the
    block-table row is not the output row.

    ``k_lens`` (device int32, one live-region count per output band) bounds the
    gather per request: band rows past ``k_lens[b]`` are left untouched, and
    ``region_bound`` (a host-known upper bound on every ``k_lens[b]``) shrinks
    the grid so whole tiles of programs disappear rather than launch empty.
    Bands past ``k_lens[b]`` are left untouched, so ``out`` may arrive holding a
    previous step's bytes; the consumer clamps its reads to the same bound.
    """
    table_rows = int(block_table.shape[0])
    batch = int(table_idx.shape[0]) if table_idx is not None else table_rows
    num_pages = int(mean_cache.shape[0])
    summaries_per_page = int(mean_cache.shape[1])
    head_dim = int(mean_cache.shape[-1])
    table_cols = int(block_table.shape[1])

    # The source's uint8 storage is interpreted as E4M3 bits by _to_e4m3.
    cache_fp8 = (
        mean_cache.view(torch.float8_e4m3fn)
        if mean_cache.dtype == torch.uint8
        else mean_cache
    )
    has_table_idx = (
        table_idx is not None
        and table_idx.dim() == 1
        and table_idx.dtype in (torch.int32, torch.int64)
        and table_idx.is_cuda
        and table_idx.device == block_table.device
        and int(table_idx.numel()) >= batch
    )
    has_k_lens = (
        k_lens is not None
        and k_lens.dim() == 1
        and k_lens.dtype == torch.int32
        and k_lens.is_cuda
        and k_lens.device == block_table.device
        and int(k_lens.numel()) >= batch
    )
    # The gather is a single Triton kernel; every layout it depends on is
    # checked here rather than silently re-routed, because a wrong stride
    # would read plausible-looking garbage out of the paged cache.
    if cache_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "_prefill_gather_logical_keys_fp8 needs an E4M3 summary cache "
            f"(uint8 storage is re-viewed), got {cache_fp8.dtype}"
        )
    if mean_cache.dim() != 4:
        raise ValueError(
            "mean_cache must be [pages, summaries_per_page, heads, dim], got "
            f"{tuple(mean_cache.shape)}"
        )
    if int(mean_cache.shape[2]) != 1:
        raise ValueError(
            "_prefill_gather_logical_keys_fp8 requires one local summary head, "
            f"got {int(mean_cache.shape[2])}"
        )
    if table_idx is not None and not has_table_idx:
        raise ValueError(
            "_prefill_gather_logical_keys_fp8 table_idx must be a device "
            f"int32/int64 vector covering {batch} bands, got "
            f"dtype={table_idx.dtype} dim={table_idx.dim()} "
            f"device={table_idx.device} numel={int(table_idx.numel())}"
        )
    if k_lens is not None and not has_k_lens:
        raise ValueError(
            "_prefill_gather_logical_keys_fp8 k_lens must be a device int32 "
            f"vector covering {batch} bands, got dtype={k_lens.dtype} "
            f"dim={k_lens.dim()} device={k_lens.device} "
            f"numel={int(k_lens.numel())}"
        )

    needed = batch * num_regions * head_dim
    if (
        out is not None
        and out.dtype == torch.float8_e4m3fn
        and out.device == cache_fp8.device
        and int(out.numel()) >= needed
    ):
        output = out.reshape(-1)[:needed].view(batch * num_regions, head_dim)
    else:
        output = torch.empty(
            (batch * num_regions, head_dim),
            device=cache_fp8.device,
            dtype=torch.float8_e4m3fn,
        )
    block_r = 16
    block_d = 128
    columns = num_regions
    if has_k_lens:
        assert k_lens is not None
        # ``region_bound`` is only a grid shrink; the kernel still honours the
        # per-request bound exactly, so a missing or oversized hint is safe.
        if region_bound is not None:
            bound = int(region_bound)
            if 0 < bound < columns:
                columns = bound
        k_lens_arg = k_lens.reshape(-1)
        if int(k_lens_arg.stride(0)) != 1:
            k_lens_arg = k_lens_arg.contiguous()
    else:
        k_lens_arg = output
    grid = (
        batch,
        triton.cdiv(columns, block_r),
        triton.cdiv(head_dim, block_d),
    )
    if has_table_idx:
        assert table_idx is not None
        table_idx_arg = table_idx.reshape(-1)
        if int(table_idx_arg.stride(0)) != 1:
            table_idx_arg = table_idx_arg.contiguous()
    else:
        table_idx_arg = block_table
    _prefill_gather_logical_keys_fp8_kernel[grid](
        cache_fp8,
        block_table,
        table_idx_arg,
        output,
        cache_fp8.stride(0),
        cache_fp8.stride(1),
        cache_fp8.stride(3),
        block_table.stride(0),
        block_table.stride(1),
        summaries_per_page,
        num_pages,
        table_cols,
        table_rows,
        num_regions,
        head_dim,
        k_lens_arg,
        HAS_TABLE_IDX=bool(has_table_idx),
        HAS_K_LENS=bool(has_k_lens),
        BLOCK_R=block_r,
        BLOCK_D=block_d,
    )
    return output


_PER_REQ_UNUSED_WINDOWS: dict[torch.device, torch.Tensor] = {}
_PER_REQ_BAND_ENDS: dict[torch.device, torch.Tensor] = {}


def _per_req_band_end(rows: int, k_len: int, device: torch.device) -> torch.Tensor:
    """Persistent int32 ``cu_seq_len_k_end`` for one per-request band.

    The non-paged kernel reads the window on every launch, so the band's end is
    materialised here; grow-on-demand like the zeros buffer it pairs with.
    """
    buf = _PER_REQ_BAND_ENDS.get(device)
    if buf is None or int(buf.numel()) < rows:
        buf = torch.zeros((max(int(rows), 8192),), device=device, dtype=torch.int32)
        _PER_REQ_BAND_ENDS[device] = buf
    buf[:rows].fill_(int(k_len))
    return buf


def _per_req_unused_window(rows: int, device: torch.device) -> torch.Tensor:
    """Persistent int32 zeros for the per-request route.

    ``fp8_mqa_logits`` only consults these windows with ``apply_mask`` on,
    and every column of a per-request launch is inside the request window by
    construction, so the kernel never reads (or writes) this buffer.  Grow on
    demand instead of re-allocating + memsetting per layer and per tile.
    """
    buf = _PER_REQ_UNUSED_WINDOWS.get(device)
    if buf is None or int(buf.numel()) < rows:
        buf = torch.zeros((max(int(rows), 8192),), device=device, dtype=torch.int32)
        _PER_REQ_UNUSED_WINDOWS[device] = buf
    return buf


def prefill_paged_logits_per_request(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    summary: torch.Tensor,
    block_table: torch.Tensor,
    requests: "Sequence[tuple[int, int, int, int, int]]",
    *,
    out: torch.Tensor,
    k_fp8: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    k_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Score each prefill request against only its own summary regions.

    ``requests`` holds ``(packed_row, tile_row, kv_base, q_len, k_len)`` per
    request, in the order that packed ``index_q``. Each entry is one launch over
    ``[q_len, k_len]``: its output rows are that request's tile rows (``out`` is
    row-sliced, so its row stride stays ``max_regions``) and its columns are
    already request-local region ids. That drops both the
    ``[padded_rows, num_reqs * max_regions]`` slab and the scatter pass that used
    to dig each request's band back out of it.

    The flat call is not merely wider, it is proportionally wasted: the triton
    kernel computes every column tile and only consults ``cu_seqlen_ks/ke`` as an
    optional post-mask, so a step of ``B`` requests pays ``B`` times the MACs and
    discards ``(B-1)/B`` of them.

    The K gather is bounded the same way. A band only needs ``max(q_len,
    k_len)`` rows -- the kernel's BLOCK_N column tile cannot exceed that without
    reading dead rows -- so gather writes request bands, not a contiguous
    ``[B * max_regions, D]`` slab, and a request with no rows in this tile
    touches nothing. ``k_lens``, when passed, is a caller-filled device int32
    vector of that bound per request. This function does not copy it: a host
    refresh is a synchronizing H2D. Omit it and every request is gathered out
    to ``max(needs)``; scoring still reads only that request's ``k_len`` columns.
    """
    query_rows = int(index_q.shape[0])
    max_regions = int(out.shape[1])
    if query_rows <= 0 or max_regions <= 0 or not requests:
        return out
    impl = _resolve_fp8_region_indexer_logits()
    if impl is None:
        raise RuntimeError(
            "prefill logits require deep_gemm's non-paged "
            "fp8_region_indexer_logits; install a deep_gemm build that exports it"
        )

    num_reqs = len(requests)
    # Rows a band must hold: the column tile a launch reads is at most its own
    # BLOCK_N-wide window, and out-of-band rows are never gathered or scored.
    needs = [
        max(min(q_len, max_regions), min(k_len, max_regions))
        for _, _, _, q_len, k_len in requests
    ]
    max_need = max(needs, default=0)
    if max_need <= 0:
        return out

    if k_lens is not None and (
        k_lens.dtype != torch.int32
        or k_lens.device != index_q.device
        or int(k_lens.numel()) < num_reqs
    ):
        k_lens = None
    # ``needs`` stays on the host: max_need only shrinks the gather grid.
    # The per-request mask is the device vector the cu kernel already wrote.
    gathered = _prefill_gather_logical_keys_fp8(
        summary,
        block_table,
        max_regions,
        out=k_fp8,
        k_lens=None if k_lens is None else k_lens[:num_reqs],
        region_bound=max_need,
    ).view(num_reqs, max_regions, -1)
    if (
        k_scale is None
        or k_scale.dtype != torch.float32
        or int(k_scale.numel()) < max_need
    ):
        kv_scale = torch.ones((max_need,), device=gathered.device, dtype=torch.float32)
    else:
        kv_scale = k_scale.reshape(-1)[:max_need]
    q_fp8 = _prefill_q_as_fp8(index_q)
    w = weights[:, 0]
    if w.dtype != torch.float32 or not w.is_contiguous():
        w = w.to(dtype=torch.float32).contiguous()

    # The kernel only reads a row's window under apply_mask, which stays off
    # here because every column of a per-request launch is inside that request's
    # window by construction.
    window = _per_req_unused_window(query_rows, index_q.device)
    for request, (
        packed_row,
        tile_row,
        _kv_base,
        q_len,
        k_len,
    ) in enumerate(requests):
        if q_len <= 0 or k_len <= 0:
            continue
        packed_end = packed_row + q_len
        out_end = tile_row + q_len
        impl(
            q_fp8[packed_row:packed_end],
            (gathered[request, :k_len], kv_scale[:k_len]),
            w[packed_row:packed_end],
            window[:q_len],
            _per_req_band_end(q_len, k_len, index_q.device)[:q_len],
            out[tile_row:out_end, :k_len],
        )
    return out


def decode_paged_logits_q1(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    summary: torch.Tensor,
    block_table: torch.Tensor,
    row_req_idx: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    valid_requests: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    row_table_idx: Optional[torch.Tensor] = None,
    ks: Optional[torch.Tensor] = None,
    ke: Optional[torch.Tensor] = None,
    starts: Optional[torch.Tensor] = None,
    ends: Optional[torch.Tensor] = None,
    req: Optional[torch.Tensor] = None,
    k_fp8: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    window_q_len: Optional[int] = None,
    windows_ready: bool = False,
) -> torch.Tensor:
    """Decode paged logits, one query row per token (``q_len`` of 1 or 4).

    Pair of ``decode_paged_logits_q4``. ``q_len`` of 1 or 4 is supported:
    one row per token for plain decode, a packed band for the verify step.

    ``index_q`` is ``[B, Q, groups, H, D]``. ``groups`` stays on that axis,
    including ``groups=1``; it is not folded into the token rows. ``weights``
    covers ``[B, Q, groups, H]`` and ``out`` is stored as
    ``[B * Q, groups, regions]``. One token's window is shared by its groups.
    Scores are written for regions in ``[row_starts[b], row_ends[b, q])``.
    H=4, D=256 and ``q_len`` of 1 or 4 go through
    ``deep_gemm.fp8_paged_region_indexer_logits`` (``backend="maca_c"``). Any
    other shape, a missing symbol, or a device without FP8 MMA raises.
    The flat ``fp8_mqa_logits`` gather and the request-local scatter are not used.
    ``windows_ready=True`` means the caller already filled the five window
    tensors for these inputs (step-cached metadata) and the windows kernel
    is skipped. ``k_fp8`` and ``k_scale`` are accepted so existing callers
    keep working; this path does not read them.
    """
    if index_q.dim() != 5:
        raise ValueError(
            "batch decode index_q must be [B, Q, groups, H, D], "
            f"got {tuple(index_q.shape)}"
        )
    batch_size = int(index_q.shape[0])
    q_len = int(index_q.shape[1])
    if out is None:
        raise ValueError(
            "paged batch-decode logits requires caller-owned out with padded "
            "logical region length; allocate it before CUDA Graph capture. "
            f"Got out=None for q_len={q_len}, "
            f"index_q shape={tuple(index_q.shape)}, "
            f"device={index_q.device}."
        )
    if valid_requests is None:
        valid_requests = torch.full(
            (1,), batch_size, dtype=torch.int32, device=index_q.device
        )
    if valid_tokens is None:
        valid_tokens = torch.full(
            (1,),
            batch_size * q_len,
            dtype=torch.int32,
            device=index_q.device,
        )
    if row_table_idx is None:
        row_table_idx = row_req_idx
    max_regions = int(out.shape[-1])
    if batch_size <= 0 or q_len <= 0 or max_regions <= 0:
        return out

    n_rows = batch_size * q_len
    if windows_ready:
        if ks is None or ke is None or starts is None or ends is None or req is None:
            missing = [
                name
                for name, value in (
                    ("ks", ks),
                    ("ke", ke),
                    ("starts", starts),
                    ("ends", ends),
                    ("req", req),
                )
                if value is None
            ]
            raise ValueError(
                "windows_ready requires caller-filled window tensors; got "
                f"{missing} as None (groups={int(index_q.shape[2])}, "
                f"max_regions={int(max_regions)})."
            )
        # FIX(D1): the five window arrays are keyed by (request, q-position)
        # with the rows-per-request the BUILDER used.  The consumer must
        # index them with the SAME step value.  A declared window_q_len
        # must agree with the query shape (loud contract check); an
        # undeclared array reports its rows-per-request via
        # numel/batch_size.  The shipped code instead head-truncated a
        # 2-rows-per-request build to 1 row per request, so every decode
        # row >= 1 scored request row//2's region band (top-512 recall
        # 0.47..0.52 = pure chance 512/1023) -- and half of the array was
        # already zeroed by the builder slot mask, so such an array is
        # rebuilt from this consumer's row parameters, not consumed.
        win_numel = int(ks.numel())
        if window_q_len is not None:
            q_win = int(window_q_len)
            if q_win != q_len:
                raise ValueError(
                    "window rows-per-request disagrees with the step's "
                    "consumed rows-per-request: window_q_len="
                    + str(q_win)
                    + " vs q_len="
                    + str(q_len)
                    + "; both must use the "
                    "step's real rows-per-request (plain decode 1, "
                    "verifier step 1+k)"
                )
        else:
            q_win = win_numel // batch_size if batch_size > 0 else q_len
            if q_win <= 0 or q_win * batch_size != win_numel:
                q_win = q_len
        if q_win == q_len:
            if win_numel < n_rows:
                raise ValueError(
                    "decode window arrays are shorter than the consumed "
                    f"rows: numel={win_numel} < n_rows={n_rows}"
                )
            ks = ks.reshape(-1)[:n_rows]
            ke = ke.reshape(-1)[:n_rows]
            starts = starts.reshape(-1)[:n_rows]
            ends = ends.reshape(-1)[:n_rows]
            req = req.reshape(-1)[:n_rows]
        else:
            ks, ke, starts, ends, req = _decode_kv_windows_fused(
                batch_size=batch_size,
                q_len=q_len,
                max_regions=max_regions,
                row_req_idx=row_req_idx,
                row_table_idx=row_table_idx,
                valid_requests=valid_requests,
                valid_tokens=valid_tokens,
                table_rows=int(block_table.shape[0]),
                device=index_q.device,
                row_starts=row_starts,
                row_ends=row_ends,
            )
    else:
        ks, ke, starts, ends, req = _decode_kv_windows_fused(
            batch_size=batch_size,
            q_len=q_len,
            max_regions=max_regions,
            row_req_idx=row_req_idx,
            row_table_idx=row_table_idx,
            valid_requests=valid_requests,
            valid_tokens=valid_tokens,
            table_rows=int(block_table.shape[0]),
            device=index_q.device,
            row_starts=row_starts,
            row_ends=row_ends,
            ks=ks,
            ke=ke,
            starts=starts,
            ends=ends,
            req=req,
        )
    groups = int(index_q.shape[2])
    heads = int(index_q.shape[3])
    head_dim = int(index_q.shape[4])
    # Windows and valid_tokens stay one entry per token. The group axis is
    # only a layout on q / weights / out; the kernel broadcasts the window.
    q_rows = index_q.reshape(n_rows, groups, heads, head_dim)
    weight_count = n_rows * groups * heads
    if int(weights.numel()) != weight_count:
        raise ValueError(
            "decode_paged_logits_q1 weights must cover "
            f"[tokens, groups, heads]=[{n_rows}, {groups}, {heads}], "
            f"got {tuple(weights.shape)}"
        )
    w_rows = weights.reshape(n_rows, groups, heads)
    scored = n_rows * groups * max_regions
    if int(out.numel()) < scored or not out.is_contiguous():
        raise ValueError(
            "decode_paged_logits_q1 out must be a contiguous buffer covering "
            f"[tokens, groups, regions]=[{n_rows}, {groups}, {max_regions}], "
            f"got {tuple(out.shape)} contiguous={bool(out.is_contiguous())}"
        )
    out_rows = out.view(-1, groups, max_regions)[:n_rows]
    if not (q_len in (1, 4) and heads == 4 and head_dim == 256):
        raise ValueError(
            "Step5 paged region indexer is specialized on q_len of 1 or 4, "
            f"heads=4 and head_dim=256; got q_len={q_len} heads={heads} "
            f"head_dim={head_dim}. This geometry has no other scorer."
        )
    _score_paged_region_indexer_maca(
        _require_region_indexer_maca(
            where="decode_paged_logits_q1",
            detail=(
                f"batch={batch_size} q_len={q_len} groups={groups} "
                f"heads={heads} head_dim={head_dim} rows={n_rows} "
                f"max_regions={max_regions} "
                f"summary={tuple(summary.shape)} {summary.dtype} "
                f"on {summary.device}"
            ),
        ),
        q_rows,
        w_rows,
        summary,
        block_table,
        row_table_idx,
        starts,
        ends,
        out_rows,
        q_len=q_len,
        valid_tokens=valid_tokens,
    )
    return out


# Flattened MTP verify: pack each request's 1..4 token rows into one
# q_len=4 band, score once, scatter back onto the token rows.
_GROUP = 4
_HEADS = 4
_DIM = 256
_PACKED_Q = _GROUP * _HEADS * _DIM


@triton.jit(
    do_not_specialize=("rows",),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "w_ptr",
        "query_start_ptr",
        "table_rows_ptr",
        "starts_ptr",
        "ends_ptr",
        "valid_tokens_ptr",
        "valid_requests_ptr",
        "packed_q_ptr",
        "packed_w_ptr",
        "packed_table_ptr",
        "packed_starts_ptr",
        "packed_ends_ptr",
        "rows",
    ),
)
def _pack_q4_kernel(
    q_ptr,
    w_ptr,
    query_start_ptr,
    table_rows_ptr,
    starts_ptr,
    ends_ptr,
    valid_tokens_ptr,
    valid_requests_ptr,
    packed_q_ptr,
    packed_w_ptr,
    packed_table_ptr,
    packed_starts_ptr,
    packed_ends_ptr,
    rows,
    q_stride0,
    q_stride1,
    q_stride2,
    w_stride0,
    w_stride1,
    w_stride2,
    packed_q_stride0,
    packed_q_stride1,
    packed_q_stride2,
    packed_w_stride0,
    packed_w_stride1,
    packed_w_stride2,
    HAS_VALID_TOKENS: tl.constexpr,
    HAS_VALID_REQUESTS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
) -> None:
    request = tl.program_id(0)
    kv_group = tl.program_id(2)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = x // (HEADS * DIM)
    head = (x // DIM) % HEADS
    dim = x % DIM
    begin = tl.load(query_start_ptr + request)
    finish = tl.load(query_start_ptr + request + 1)
    n_tok = rows
    if HAS_VALID_TOKENS:
        n_tok = tl.load(valid_tokens_ptr)
    req_ok = request >= 0
    if HAS_VALID_REQUESTS:
        req_ok = request < tl.load(valid_requests_ptr)
    source = begin + slot
    in_tile = x < GROUP * HEADS * DIM
    live = in_tile & req_ok & (source < finish) & (source < rows) & (source < n_tok)
    values = tl.load(
        q_ptr + source * q_stride0 + kv_group * q_stride1 + head * q_stride2 + dim,
        mask=live,
        other=0,
    )
    tl.store(
        packed_q_ptr
        + (request * GROUP + slot) * packed_q_stride0
        + kv_group * packed_q_stride1
        + head * packed_q_stride2
        + dim,
        values.to(packed_q_ptr.dtype.element_ty),
        mask=in_tile,
    )
    if tl.program_id(1) == 0:
        pos = tl.arange(0, GROUP * HEADS)
        w_slot = pos // HEADS
        w_head = pos % HEADS
        w_row = begin + w_slot
        w_live = req_ok & (w_row < finish) & (w_row < rows) & (w_row < n_tok)
        weights = tl.load(
            w_ptr + w_row * w_stride0 + kv_group * w_stride1 + w_head * w_stride2,
            mask=w_live,
            other=0,
        ).to(tl.float32)
        tl.store(
            packed_w_ptr
            + (request * GROUP + w_slot) * packed_w_stride0
            + kv_group * packed_w_stride1
            + w_head * packed_w_stride2,
            weights,
        )
        # One window per packed token, shared by every group. Group 0 writes it.
        if kv_group == 0:
            slots = tl.arange(0, GROUP)
            slot_row = begin + slots
            slot_live = (
                req_ok & (slot_row < finish) & (slot_row < rows) & (slot_row < n_tok)
            )
            packed_starts = tl.load(starts_ptr + slot_row, mask=slot_live, other=0)
            packed_ends = tl.load(ends_ptr + slot_row, mask=slot_live, other=0)
            tl.store(packed_starts_ptr + request * GROUP + slots, packed_starts)
            tl.store(packed_ends_ptr + request * GROUP + slots, packed_ends)
            # Empty and padding requests store a safe row. Their windows are
            # empty, so the indexer does not publish scores for them.
            table_live = req_ok & (begin < finish) & (begin < rows)
            table = tl.load(table_rows_ptr + begin, mask=table_live, other=0)
            tl.store(packed_table_ptr + request, table)


@triton.jit(
    do_not_specialize=("rows", "regions"),
    do_not_specialize_on_alignment=(
        "scores_ptr",
        "out_ptr",
        "query_start_ptr",
        "starts_ptr",
        "ends_ptr",
        "valid_tokens_ptr",
        "valid_requests_ptr",
        "rows",
        "regions",
    ),
)
def _scatter_q4_kernel(
    scores_ptr,
    out_ptr,
    query_start_ptr,
    starts_ptr,
    ends_ptr,
    valid_tokens_ptr,
    valid_requests_ptr,
    rows,
    regions,
    score_stride0,
    score_stride1,
    out_stride,
    out_group_stride,
    HAS_VALID_TOKENS: tl.constexpr,
    HAS_VALID_REQUESTS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    kv_group = tl.program_id(2)
    request = group // GROUP
    offset = group - request * GROUP
    begin = tl.load(query_start_ptr + request)
    finish = tl.load(query_start_ptr + request + 1)
    row = begin + offset
    mapped = (offset < GROUP) & (row < finish) & (row < rows)
    if not mapped:
        return
    n_tok = rows
    if HAS_VALID_TOKENS:
        n_tok = tl.load(valid_tokens_ptr)
    start = tl.load(starts_ptr + row)
    end = tl.load(ends_ptr + row)
    dead = (row >= n_tok) | (end <= start)
    if HAS_VALID_REQUESTS:
        dead = dead | (request >= tl.load(valid_requests_ptr))
    if dead:
        return
    tile_start = tl.program_id(1) * BLOCK
    if (tile_start >= end) or (tile_start + BLOCK <= start):
        return
    cols = tile_start + tl.arange(0, BLOCK)
    mask = (cols < regions) & (cols >= start) & (cols < end)
    values = tl.load(
        scores_ptr + group * score_stride0 + kv_group * score_stride1 + cols,
        mask=mask,
        other=0,
    )
    tl.store(
        out_ptr + row * out_stride + kv_group * out_group_stride + cols,
        values,
        mask=mask,
    )


def _launch_region_indexer(
    q: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    table_idx: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    *,
    q_len: int,
) -> None:
    """Score packed rows. Dead slots are ``start == end``; no valid_tokens."""
    heads = int(q.shape[-2])
    head_dim = int(q.shape[-1])
    if not (q_len in (1, 4) and heads == _HEADS and head_dim == _DIM):
        raise ValueError(
            "Step5 paged region indexer is specialized on q_len of 1 or 4, "
            f"heads={_HEADS} and head_dim={_DIM}; got q_len={q_len} "
            f"heads={heads} head_dim={head_dim}. This geometry has no other "
            "scorer."
        )
    _score_paged_region_indexer_maca(
        _require_region_indexer_maca(
            where="decode_paged_logits_q4_packed",
            detail=(
                f"q={tuple(q.shape)} {q.dtype} weights={tuple(weights.shape)} "
                f"cache={tuple(cache.shape)} {cache.dtype} on {cache.device} "
                f"q_len={q_len} heads={heads} head_dim={head_dim} "
                f"rows={int(out.shape[0])}"
            ),
        ),
        q,
        weights,
        cache,
        block_table,
        table_idx,
        row_starts,
        row_ends,
        out,
        q_len=int(q_len),
        valid_tokens=None,
    )


def decode_paged_logits_q4(
    q: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    table_rows: torch.Tensor,
    query_start: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    valid_requests: torch.Tensor | None,
    out: torch.Tensor,
    workspace: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
) -> torch.Tensor:
    """Decode paged logits, one ``q_len=4`` band per request, every KV group.

    ``q`` is ``[rows, groups, 4, 256]`` and ``weights`` is ``[rows, groups, 4]``.
    ``out`` is ``[rows, groups, regions]``, or ``[rows, regions]`` when
    ``groups`` is 1. Pack, score and scatter keep the group axis. One
    ``fp8_paged_region_indexer_logits`` call scores every group; a packed
    token's window is shared.

    ``workspace`` is ``(packed_q, packed_w, packed_table, packed_starts,
    packed_ends, packed_scores)`` with ``packed_q`` ``[slots, groups, 4, 256]``,
    ``packed_w`` ``[slots, groups, 4]`` and ``packed_scores``
    ``[slots, groups, regions]``. The window and table tensors stay one entry
    per packed token. Allocate the workspace before CUDA-graph capture.
    ``query_start`` is the pre-flatten request boundaries.
    """
    if (
        q.dim() != 4
        or int(q.shape[1]) < 1
        or int(q.shape[2]) != _HEADS
        or int(q.shape[3]) != _DIM
    ):
        raise ValueError(
            "decode_paged_logits_q4 q must be [rows, groups, 4, 256], "
            f"got {tuple(q.shape)}"
        )
    groups = int(q.shape[1])
    if (
        weights.dim() != 3
        or int(weights.shape[1]) != groups
        or int(weights.shape[2]) != _HEADS
    ):
        raise ValueError(
            "decode_paged_logits_q4 weights must be [rows, groups, 4], "
            f"got {tuple(weights.shape)}"
        )
    rows = int(q.shape[0])
    requests = int(query_start.shape[0]) - 1
    if out.dim() == 3:
        if int(out.shape[0]) < rows or int(out.shape[1]) < groups:
            raise ValueError(
                "decode_paged_logits_q4 out must cover "
                f"[rows, groups, regions], got {tuple(out.shape)} "
                f"for rows={rows} groups={groups}"
            )
        regions = int(out.shape[2])
        out_view = out
    elif out.dim() == 2 and groups == 1:
        if int(out.shape[0]) < rows:
            raise ValueError(
                "decode_paged_logits_q4 out must cover "
                f"[rows, regions], got {tuple(out.shape)} for rows={rows}"
            )
        regions = int(out.shape[1])
        out_view = out.view(int(out.shape[0]), 1, regions)
    else:
        raise ValueError(
            "decode_paged_logits_q4 out must be [rows, groups, regions] "
            f"or [rows, regions] when groups is 1, got {tuple(out.shape)}"
        )
    if requests <= 0 or rows <= 0 or regions <= 0:
        return out
    packed_q, packed_w, packed_table, packed_starts, packed_ends, packed_scores = (
        workspace
    )
    group_rows = requests * _GROUP
    packed_q = packed_q[:group_rows, :groups]
    packed_w = packed_w[:group_rows, :groups]
    packed_table = packed_table[:requests]
    packed_starts = packed_starts[:group_rows]
    packed_ends = packed_ends[:group_rows]
    packed_scores = packed_scores[:group_rows, :groups, :regions]
    block = 1024
    # Unused pointers stay in the signature so the two specializations share
    # a launch. The constexpr skips the load.
    valid_tokens_arg = starts if valid_tokens is None else valid_tokens
    valid_requests_arg = query_start if valid_requests is None else valid_requests
    _pack_q4_kernel[(requests, triton.cdiv(_PACKED_Q, block), groups)](
        q,
        weights,
        query_start,
        table_rows,
        starts,
        ends,
        valid_tokens_arg,
        valid_requests_arg,
        packed_q,
        packed_w,
        packed_table,
        packed_starts,
        packed_ends,
        rows,
        int(q.stride(0)),
        int(q.stride(1)),
        int(q.stride(2)),
        int(weights.stride(0)),
        int(weights.stride(1)),
        int(weights.stride(2)),
        int(packed_q.stride(0)),
        int(packed_q.stride(1)),
        int(packed_q.stride(2)),
        int(packed_w.stride(0)),
        int(packed_w.stride(1)),
        int(packed_w.stride(2)),
        HAS_VALID_TOKENS=valid_tokens is not None,
        HAS_VALID_REQUESTS=valid_requests is not None,
        BLOCK=block,
        GROUP=_GROUP,
        HEADS=_HEADS,
        DIM=int(q.shape[3]),
        num_warps=4,
    )
    # A batch whose every request carries exactly ``_GROUP`` tokens makes the
    # packed band the identity map onto the token rows (``requests * _GROUP ==
    # rows``, and no request can exceed ``_GROUP``). The indexer can then score
    # straight into the caller's buffer and the scatter degenerates into a
    # self-copy of the same layout, so it is skipped. Rows past ``valid_tokens``
    # stay the pack's business: it zeroes their band and leaves their window
    # empty, which is exactly why the scatter used to skip them.
    identity = rows == requests * _GROUP
    scores_dest = out_view if identity else packed_scores
    _launch_region_indexer(
        packed_q,
        packed_w,
        cache,
        block_table,
        packed_table,
        packed_starts,
        packed_ends,
        scores_dest,
        q_len=_GROUP,
    )
    if not identity:
        _scatter_q4_kernel[(group_rows, triton.cdiv(regions, block), groups)](
            packed_scores,
            out_view,
            query_start,
            starts,
            ends,
            valid_tokens_arg,
            valid_requests_arg,
            rows,
            regions,
            int(packed_scores.stride(0)),
            int(packed_scores.stride(1)),
            int(out_view.stride(0)),
            int(out_view.stride(1)),
            HAS_VALID_TOKENS=valid_tokens is not None,
            HAS_VALID_REQUESTS=valid_requests is not None,
            BLOCK=block,
            GROUP=_GROUP,
            num_warps=4,
        )
    return out
