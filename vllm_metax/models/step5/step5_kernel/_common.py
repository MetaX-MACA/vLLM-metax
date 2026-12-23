# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Shared helpers for MetaX Step5 Norm+RoPE kernels.

Semantics follow ``kernel.py``: NeoX partial RoPE after a BF16 materialization
boundary. Hopper WGMMA / TMA layouts are intentionally not reproduced.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm.logger import init_logger

logger = init_logger(__name__)


def _warn_gate_fallback(
    attn_output: torch.Tensor,
    extra_dims: torch.Tensor,
    head_dim: int,
    failed: tuple[str, ...],
) -> None:
    """Say once *why* ``gate_materialize`` fell back -- and stay quiet when it fuses.

    The fused kernel needs same-dtype operands whose head counts agree and whose
    last dim is unit stride; anything else falls back to the fp32
    upcast/sigmoid/multiply/downcast chain, which costs ~2x the fused kernel and
    a full fp32 copy of ``attn_output``.  Only the fallback is worth a line, so
    a healthy run prints nothing.  ``warning`` (not ``info``) because
    ``vllm_metax.*`` INFO is filtered out.
    """
    if isinstance(attn_output.shape[0], torch.SymInt) or isinstance(
        extra_dims.shape[0], torch.SymInt
    ):
        # Traced (symbolic) call: the real execution reports the geometry.
        return
    heads = attn_output.numel() // max(head_dim, 1)
    # ``warning_once`` keys on the formatted args, so each distinct geometry
    # prints exactly once while the per-layer repeat stays silent.
    logger.warning_once(
        "step5 gate_materialize FALLBACK: attn_output shape=%s dtype=%s "
        "contiguous=%s | extra_dims shape=%s dtype=%s contiguous=%s "
        "stride(0)=%d | head_dim=%d numel/hd=%d extra_dims.numel=%d | failed=%s",
        tuple(attn_output.shape),
        attn_output.dtype,
        attn_output.is_contiguous(),
        tuple(extra_dims.shape),
        extra_dims.dtype,
        extra_dims.is_contiguous(),
        int(extra_dims.stride(0)) if extra_dims.dim() > 1 else 1,
        head_dim,
        heads,
        extra_dims.numel(),
        ",".join(failed),
    )


def next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@triton.jit(do_not_specialize=["numel"])
def _copy_flat_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=m), mask=m)


@triton.jit(do_not_specialize=["numel"])
def _copy_wide_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    """Four contiguous BLOCK-sized copies per program.

    The flat kernel is one 1024-wide load/store. At tens of MiB that
    underfills the memory pipes (measured slower than the copy engine
    on a 48 MiB buffer). Unrolling four adjacent tiles keeps the same
    vectorized load the backend already emits, with 4x fewer programs
    and more bytes in flight per thread. Masked so a partial last tile
    does not write past ``numel``.
    """
    base = tl.program_id(0) * (BLOCK * 4)
    offs0 = base + tl.arange(0, BLOCK)
    offs1 = offs0 + BLOCK
    offs2 = offs1 + BLOCK
    offs3 = offs2 + BLOCK
    m0 = offs0 < numel
    m1 = offs1 < numel
    m2 = offs2 < numel
    m3 = offs3 < numel
    tl.store(dst_ptr + offs0, tl.load(src_ptr + offs0, mask=m0), mask=m0)
    tl.store(dst_ptr + offs1, tl.load(src_ptr + offs1, mask=m1), mask=m1)
    tl.store(dst_ptr + offs2, tl.load(src_ptr + offs2, mask=m2), mask=m2)
    tl.store(dst_ptr + offs3, tl.load(src_ptr + offs3, mask=m3), mask=m3)


@triton.jit(do_not_specialize=["n_segs", "gate_stride"])
def _gate_materialize_kernel(
    attn_ptr,
    gate_ptr,
    out_ptr,
    n_segs,
    gate_stride,
    HD: tl.constexpr,
    GATE_HEADS: tl.constexpr,
    SEG_TILE: tl.constexpr,
    D: tl.constexpr,
    D_STEPS: tl.constexpr,
    EVEN_SEG: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """out = attn * sigmoid(gate[row, col//HD]) in fp32 math, stored like aten.

    One pass: no materialization copies and no separate multiply kernel.
    Arithmetic order matches the aten chain (fp32 sigmoid, fp32 multiply,
    one round to the storage dtype); parity with the Inductor node is a
    machine gate, not an assumption (see the .201 parity probe).

    Tiled by head *segment*, not by flat element.  One program owns
    ``SEG_TILE`` whole ``HD``-wide segments, so the gate is loaded and
    sigmoid'ed once per segment instead of once per element: the flat form
    paid one fp32 sigmoid, one ``offs // HD`` plus three index ops and an
    un-vectorizable gather on every element, which at the prefill shape
    (8192x3072, HD=192) made it 3.8x slower than a bare copy of the same
    buffer.  The multiply is
    still ``fp32 * fp32`` on the same operands in the same order, so the bytes
    written are identical to the flat kernel's.

    ``gate_stride`` is the gate's row stride in elements, so the DSA path reads
    the gate straight out of the packed indexer GEMM output
    (``qkzg.split(sections, dim=-1)[-1]``) instead of materializing it first;
    only its last dim has to be unit stride.  A contiguous gate passes
    ``GATE_HEADS`` and the address folds back to the flat index.

    ``EVEN_SEG``/``EVEN_D`` are shape-divisibility constexprs: when the launch
    covers the buffer exactly, the masks and their selects disappear.
    """
    pid = tl.program_id(0)
    seg = pid * SEG_TILE + tl.arange(0, SEG_TILE)
    seg_ok = seg < n_segs
    gate_addr = (seg // GATE_HEADS) * gate_stride + seg % GATE_HEADS
    if EVEN_SEG:
        scale = tl.load(gate_ptr + gate_addr).to(tl.float32)
    else:
        scale = tl.load(gate_ptr + gate_addr, mask=seg_ok, other=0.0)
        scale = scale.to(tl.float32)
    scale = tl.sigmoid(scale)[:, None]
    base = seg[:, None] * HD
    for step in tl.static_range(D_STEPS):
        col = step * D + tl.arange(0, D)
        off = base + col[None, :]
        if EVEN_SEG and EVEN_D:
            a = tl.load(attn_ptr + off).to(tl.float32)
            tl.store(out_ptr + off, (a * scale).to(out_ptr.dtype.element_ty))
        else:
            m = col[None, :] < HD
            if not EVEN_SEG:
                m = m & seg_ok[:, None]
            a = tl.load(attn_ptr + off, mask=m, other=0.0).to(tl.float32)
            tl.store(out_ptr + off, (a * scale).to(out_ptr.dtype.element_ty), mask=m)


def _byte_view(t: torch.Tensor, width: int) -> torch.Tensor:
    itype = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[width]
    # view() silently splits the last dim when it doesn't divide; flatten first.
    return t.reshape(-1).view(itype)


# Measured on C600-UL (.201, maca 3.9.0.5, 2026-10-13): inside a captured
# graph a clone() is a memcpy node at 10-11 us for 24-192 KiB while this copy
# kernel node is 2.1-2.2 us; above a few MiB the copy engine's bandwidth wins
# (48 MiB: eager clone 530 us vs kernel 660 us; and an eager kernel launch
# costs ~10 us of CPU against ~4 us for clone).  Gate materializations are
# 24-192 KiB in the decode graph and multi-MiB in eager prefill, so only the
# small side switches to the kernel.
_COPY_KERNEL_MAX_BYTES = 2 * 1024 * 1024


def copy_contiguous(src: torch.Tensor) -> torch.Tensor:
    """Byte-for-byte clone of a contiguous tensor.

    Small buffers copy through one Triton kernel node (5x cheaper than a
    memcpy node inside a captured CUDA graph); large buffers keep ``clone()``
    (copy-engine bandwidth).  The copy runs over raw bytes (int64 units,
    degrading to int32/int8) so no dtype ever hits a Triton cast that could
    change bits (float8_e4m3fn saturating ``inf`` being the real case).
    """
    nbytes = src.numel() * src.element_size()
    if not src.is_contiguous() or nbytes == 0 or nbytes > _COPY_KERNEL_MAX_BYTES:
        return src.clone()
    dst = torch.empty_like(src)
    if not src.is_cuda:
        _byte_view(dst, 1).copy_(_byte_view(src, 1))
        return dst
    if src.data_ptr() % 8 == 0 and dst.data_ptr() % 8 == 0 and nbytes % 8 == 0:
        width = 8
    elif src.data_ptr() % 4 == 0 and dst.data_ptr() % 4 == 0 and nbytes % 4 == 0:
        width = 4
    else:
        width = 1
    numel = nbytes // width
    BLOCK = 1024
    _copy_flat_kernel[((numel + BLOCK - 1) // BLOCK,)](
        _byte_view(src, width), _byte_view(dst, width), numel, BLOCK=BLOCK, num_warps=4
    )
    return dst


def _copy_view_width(src: torch.Tensor, dst: torch.Tensor, nbytes: int) -> int:
    if src.data_ptr() % 8 == 0 and dst.data_ptr() % 8 == 0 and nbytes % 8 == 0:
        return 8
    if src.data_ptr() % 4 == 0 and dst.data_ptr() % 4 == 0 and nbytes % 4 == 0:
        return 4
    return 1


def copy_into(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Bit-exact ``dst.copy_(src)`` for a contiguous same-dtype device pair.

    Replaces the ``mcMemcpyAsync`` that writes FlashAttention's returned
    buffer into ``out``. On C600U-1014 that memcpy is 11 us for the 72 KiB
    decode output and ~122 us / ~400 GB/s for the 48 MiB prefill output.
    Small buffers use the flat kernel (2 us in-graph versus 10-11 us for
    the memcpy node). Larger buffers use the unrolled kernel; the flat
    kernel lost to the copy engine at 48 MiB, so it is not used there.
    Any other layout, dtype, or device falls back to ``copy_``.
    """
    nbytes = src.numel() * src.element_size()
    if (
        not src.is_cuda
        or not dst.is_cuda
        or src.dtype != dst.dtype
        or src.shape != dst.shape
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or src.device != dst.device
        or nbytes == 0
        or src.data_ptr() == dst.data_ptr()
    ):
        dst.copy_(src)
        return
    width = _copy_view_width(src, dst, nbytes)
    numel = nbytes // width
    src_view = _byte_view(src, width)
    dst_view = _byte_view(dst, width)
    if nbytes <= _COPY_KERNEL_MAX_BYTES:
        block = 1024
        _copy_flat_kernel[((numel + block - 1) // block,)](
            src_view, dst_view, numel, BLOCK=block, num_warps=4
        )
        return
    block = 1024
    tile = block * 4
    _copy_wide_kernel[((numel + tile - 1) // tile,)](
        src_view, dst_view, numel, BLOCK=block, num_warps=8
    )


# Launch tiling for ``_gate_materialize_kernel``, measured on C600-UL (zs14
# zzh-step5-build, maca 3.9.0.5, torch 2.10, triton 3.6, 28 SMs, 2026-10-31) on
# bf16 8192x3072x192 prefill and on every decode bucket of
# ``max_cudagraph_capture_size`` (1,4,8,12,16,20,24,32,56,64 tokens):
#   * a ~6 KiB program (16 segments x 192 x 2 B) is the prefill optimum -- 75 us
#     against 263 us for the flat one-element-per-lane kernel, while a bare copy
#     of the same 48 MiB buffer is 69 us, i.e. 93% of the streaming floor;
#   * 2 warps (64 B/thread) win from ~2K segments up, 4 warps below that;
#   * the decode buckets need >= ~4 programs per SM, so the tile shrinks with
#     the segment count instead of starving the SMs;
#   * 128-wide column chunks beat 64-wide ones at every size (192 = 128 + 64, the
#     second step is masked) because they leave more bytes in flight per thread.
# The thresholds are in head segments, the kernel's unit of work, and land each
# production bucket within 1.2% of its per-bucket optimum.
_GATE_SEG_TILE_WIDE = (16, 2)  # >= 2048 segments          (>= ~128 tokens)
_GATE_SEG_TILE_MID = (16, 4)  # >= 512 segments           (48..127 tokens)
_GATE_SEG_TILE_SMALL = (8, 4)  # >= 256 segments           (16..47 tokens)
_GATE_SEG_TILE_TINY = (4, 2)  # >= 32 segments            (2..15 tokens)
_GATE_SEG_TILE_MIN = (2, 2)  # 1 token at 16 gate heads


def _gate_tile_config(segments: int, head_dim: int) -> tuple[int, int, int]:
    """``(SEG_TILE, D, num_warps)`` for ``segments`` head segments."""
    if segments >= 2048:
        seg_tile, warps = _GATE_SEG_TILE_WIDE
    elif segments >= 512:
        seg_tile, warps = _GATE_SEG_TILE_MID
    elif segments >= 256:
        seg_tile, warps = _GATE_SEG_TILE_SMALL
    elif segments >= 32:
        seg_tile, warps = _GATE_SEG_TILE_TINY
    else:
        seg_tile, warps = _GATE_SEG_TILE_MIN
    # Single column chunk: one masked step for narrow heads (HD=64 keeps its
    # exact step), two steps for HD=192/256, and so on.
    d = max(min(128, next_power_of_2(head_dim)), 16)
    return seg_tile, d, warps


def gate_materialize(
    attn_output: torch.Tensor, extra_dims: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Fused materialization of the head-wise gate (T2).

    Replaces ``materialize(attn) -> materialize(gate) -> view*sigmoid`` with
    ONE opaque op writing the gated result straight into a fresh stable
    buffer — the materialization boundary Inductor needs is the kernel's
    output itself, so the two in-graph memcpy nodes and the separate multiply
    node collapse.

    No size cap here (unlike ``copy_contiguous``): even where a raw copy
    kernel loses to the copy engine, this op replaces copy AND multiply, so
    it moves strictly fewer bytes than the unfused chain at any size --
    prefill's 192 MiB gate buffers included.

    The kernel streams at ~93% of a bare ``copy`` of the same buffer (75 us vs
    69 us of copy / 263 us of the flat element-tiled kernel at 8192x3072x192);
    the launch tiling is picked from the measured table below, which keeps every
    decode bucket (1..64 tokens) within 1.2% of its per-bucket optimum.
    """
    hd = int(head_dim)
    failed = tuple(
        name
        for name, ok in (
            ("attn_output.is_cuda", attn_output.is_cuda),
            ("attn_output.is_contiguous", attn_output.is_contiguous()),
            ("extra_dims.last_dim_unit_stride", extra_dims.stride(-1) == 1),
            ("dtype_match", attn_output.dtype == extra_dims.dtype),
            ("head_dim>0", hd > 0),
            ("numel%hd==0", attn_output.numel() % max(hd, 1) == 0),
            (
                "numel/hd==extra_dims.numel",
                hd > 0 and attn_output.numel() // hd == extra_dims.numel(),
            ),
        )
        if not ok
    )
    if not failed:
        out = torch.empty_like(attn_output)
        numel = attn_output.numel()
        gate_heads = int(extra_dims.shape[-1])
        gate_stride = int(extra_dims.stride(0)) if extra_dims.dim() > 1 else 1
        segs = numel // hd
        seg_tile, d, warps = _gate_tile_config(segs, hd)
        _gate_materialize_kernel[((segs + seg_tile - 1) // seg_tile,)](
            attn_output,
            extra_dims,
            out,
            segs,
            gate_stride,
            HD=hd,
            GATE_HEADS=gate_heads,
            SEG_TILE=seg_tile,
            D=d,
            D_STEPS=(hd + d - 1) // d,
            EVEN_SEG=(segs % seg_tile == 0),
            EVEN_D=(hd % d == 0),
            num_warps=warps,
        )
        return out
    _warn_gate_fallback(attn_output, extra_dims, hd, failed)
    # Fallback keeps the kernel's arithmetic (fp32 math, ONE round to the
    # storage dtype); a bf16 sigmoid intermediate would change rounding.
    heads = extra_dims.shape[-1]
    gated = (
        attn_output.float().view(*attn_output.shape[:-1], heads, hd)
        * extra_dims.float().unsqueeze(-1).sigmoid()
    )
    return gated.to(attn_output.dtype).view(*attn_output.shape)
