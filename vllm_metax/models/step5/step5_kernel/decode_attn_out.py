# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Write the FA output of a decode call back into the caller's buffer.

One kernel over rows: live rows copy ``src`` -> ``dst``, rows with no selected
region become zeros, and padded rows (``>= valid_rows``) either keep whatever
``dst`` held or are zeroed, depending on whether the caller supplied ``out``.

``groups`` folds the per-KV-head calls of the grouped decode path into one
launch: a row then means ``(token, KV group)`` and owns the head slice
``[group * heads, (group + 1) * heads)`` of that token. Row ``token * groups +
group`` is exactly the ``empty`` entry that head already used, so the folds
leave every write where the per-head calls put it.

This is the decode counterpart of ``sparse_attn._commit_attn_out``. It lives
apart from ``prepare_fa_meta`` so that module stays about building metadata,
and this one stays about the output layout.
"""

from __future__ import annotations

import torch

from . import _common

from vllm.triton_utils import tl, triton

_SCATTER_DYNAMIC = (
    "rows",
    "heads",
    "dim",
    "stride_dst_row",
    "stride_dst_head",
    "stride_src_row",
    "stride_src_head",
)
_SCATTER_ALIGN = (
    "dst_out_ptr",
    "src_out_ptr",
    "empty_ptr",
    "valid_rows_ptr",
)


@triton.jit(
    do_not_specialize=_SCATTER_DYNAMIC,
    do_not_specialize_on_alignment=(_SCATTER_DYNAMIC + _SCATTER_ALIGN),
)
def _scatter_decode_attn_kernel(
    dst_out_ptr,
    src_out_ptr,
    empty_ptr,
    valid_rows_ptr,
    rows,
    heads,
    dim,
    stride_dst_row,
    stride_dst_head,
    stride_src_row,
    stride_src_head,
    HAS_VALID: tl.constexpr,
    KEEP_PADDED: tl.constexpr,
    SAME_OUT: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # ``rows`` counts ``(token, KV group)`` pairs; ``heads`` counts the heads of
    # one group. GROUPS == 1 keeps the plain one-row-per-token layout.
    row = tl.program_id(0)
    if row >= rows:
        return
    token = row // GROUPS
    group = row % GROUPS
    n_tok = rows // GROUPS
    if HAS_VALID:
        n_tok = tl.load(valid_rows_ptr).to(tl.int32)
    padded = token >= n_tok
    if padded & KEEP_PADDED:
        return
    empty = tl.load(empty_ptr + row) != 0
    zero_row = empty | padded
    row_dst = token * stride_dst_row + group * heads * stride_dst_head
    row_src = token * stride_src_row + group * heads * stride_src_head
    h = tl.full((), 0, tl.int32)
    while h < heads:
        if zero_row:
            off = 0
            while off < dim:
                d = off + tl.arange(0, BLOCK)
                mask = d < dim
                tl.store(
                    dst_out_ptr + row_dst + h * stride_dst_head + d,
                    tl.zeros([BLOCK], tl.float32),
                    mask=mask,
                )
                off += BLOCK
        elif not SAME_OUT:
            off = 0
            while off < dim:
                d = off + tl.arange(0, BLOCK)
                mask = d < dim
                val = tl.load(
                    src_out_ptr + row_src + h * stride_src_head + d,
                    mask=mask,
                )
                tl.store(
                    dst_out_ptr + row_dst + h * stride_dst_head + d,
                    val,
                    mask=mask,
                )
                off += BLOCK
        h += 1


def scatter_decode_attn_out(
    dst_out: torch.Tensor,
    src_out: torch.Tensor,
    empty: torch.Tensor,
    *,
    valid_rows: torch.Tensor | None = None,
    keep_padded: bool | None = None,
    groups: int = 1,
) -> None:
    """Write FA output into ``dst_out``.

    Live rows copy ``src`` → ``dst``. Empty rows (no selected regions)
    become zeros. Rows ``>= valid_rows`` keep ``dst`` when
    ``keep_padded`` (caller-supplied ``out``), otherwise they are
    zeroed (the ``out is None`` return path).

    ``groups`` is the KV-head count of the grouped decode path. Each token
    owns ``groups`` consecutive ``empty`` rows and its ``g``-th slice of
    ``heads = dst_out.shape[1] // groups`` heads, so one launch covers what
    used to be one launch per KV head. ``valid_rows`` stays a token count.
    """
    groups = int(groups)
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if dst_out.ndim != 3 or src_out.shape != dst_out.shape:
        raise ValueError(
            "decode attention outputs must have matching [tokens, heads, dim] "
            f"shapes, got dst={tuple(dst_out.shape)} src={tuple(src_out.shape)}"
        )
    if src_out.device != dst_out.device or src_out.dtype != dst_out.dtype:
        raise ValueError(
            "decode attention outputs must share device and dtype, got "
            f"dst=({dst_out.device}, {dst_out.dtype}) "
            f"src=({src_out.device}, {src_out.dtype})"
        )
    tokens = int(dst_out.shape[0])
    total_heads = int(dst_out.shape[1])
    if total_heads % groups:
        raise ValueError(
            f"output heads {total_heads} do not divide into {groups} KV groups"
        )
    heads = total_heads // groups
    rows = tokens * groups
    if empty.device != dst_out.device:
        raise ValueError(f"empty must be on {dst_out.device}, got {empty.device}")
    if int(empty.numel()) < rows:
        raise ValueError(
            "empty must hold one entry per (token, KV group): expected "
            f"{rows}, got {int(empty.numel())}"
        )
    if valid_rows is not None:
        if valid_rows.device != dst_out.device or valid_rows.numel() != 1:
            raise ValueError(
                "valid_rows must contain one value on the output device, got "
                f"shape={tuple(valid_rows.shape)} device={valid_rows.device}"
            )
    if tokens == 0:
        return
    if keep_padded is None:
        keep_padded = dst_out.data_ptr() != src_out.data_ptr()
    dim = int(dst_out.shape[2])
    empty_i = empty.reshape(-1).to(dtype=torch.int32).contiguous()
    valid_ptr = empty_i
    if valid_rows is not None:
        valid_ptr = valid_rows.reshape(-1).to(dtype=torch.int32)
    _scatter_decode_attn_kernel[(rows,)](
        dst_out,
        src_out,
        empty_i,
        valid_ptr,
        rows,
        heads,
        dim,
        int(dst_out.stride(0)),
        int(dst_out.stride(1)),
        int(src_out.stride(0)),
        int(src_out.stride(1)),
        HAS_VALID=1 if valid_rows is not None else 0,
        KEEP_PADDED=1 if keep_padded else 0,
        SAME_OUT=1 if dst_out.data_ptr() == src_out.data_ptr() else 0,
        GROUPS=groups,
        BLOCK=64,
        num_warps=1,
    )
