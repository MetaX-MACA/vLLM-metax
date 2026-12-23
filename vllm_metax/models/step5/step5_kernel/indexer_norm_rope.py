# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Indexer q=RMSNorm / k=LayerNorm + NeoX partial RoPE (mcoplib).

Public contract matches ``kernel.py::indexer_norm_rope`` and vLLM
``fused_indexer_norm_rope_forward_impl``:

* q head: RMSNorm ``x / rms * (w + q_norm_weight_bias)`` (default bias 1.0)
* k head: LayerNorm ``(x - mean) / sqrt(var + eps) * w + b``
* both: NeoX partial RoPE on the leading ``2 * rotary_dim`` dims
* z: passthrough, no norm/rope; returned contiguous

``rotary_dim`` is the pair count (half-width), same as NVIDIA CuTe-DSL.
mcoplib is specialized for ``head_dim=256`` and ``rotary_dim=16``.

mcoplib requires all of its operands contiguous, while ``split_indexer`` hands
over column slices of the fused projection and ``positions`` arrives as an
int64 vLLM tensor. Packing those used to cost four separate torch copy kernels
per layer; ``_pack_indexer_inputs`` does the same work in one pass.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
import mcoplib.op as ops

_PACK_BLOCK = 1024


@triton.jit
def _indexer_inputs_pack_kernel(
    q_src_ptr,
    k_src_ptr,
    z_src_ptr,
    q_dst_ptr,
    k_dst_ptr,
    z_dst_ptr,
    pos_src_ptr,
    pos_dst_ptr,
    q_width,
    k_width,
    z_width,
    q_src_stride,
    k_src_stride,
    z_src_stride,
    pos_src_stride,
    COPY_QKZ: tl.constexpr,
    COPY_POS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack the indexer q/k/z column slices, and cast positions to int32.

    One program covers a column tile of one token: q, k and z are three
    independent gathers off the same fused-projection row, so a single launch
    replaces the three ``Tensor.contiguous`` copies. ``COPY_POS`` folds the
    int64-to-int32 positions cast into the same launch.
    """
    token = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    if COPY_QKZ:
        mq = cols < q_width
        tl.store(
            q_dst_ptr + token * q_width + cols,
            tl.load(q_src_ptr + token * q_src_stride + cols, mask=mq, other=0),
            mask=mq,
        )
        mk = cols < k_width
        tl.store(
            k_dst_ptr + token * k_width + cols,
            tl.load(k_src_ptr + token * k_src_stride + cols, mask=mk, other=0),
            mask=mk,
        )
        mz = cols < z_width
        tl.store(
            z_dst_ptr + token * z_width + cols,
            tl.load(z_src_ptr + token * z_src_stride + cols, mask=mz, other=0),
            mask=mz,
        )
    if COPY_POS:
        if tile == 0:
            pos = tl.load(pos_src_ptr + token * pos_src_stride)
            tl.store(pos_dst_ptr + token, pos.to(tl.int32))


def _pack_indexer_inputs(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """One-launch replacement for the four per-layer contiguous copies.

    Returns ``None`` when the operands do not fit the fused geometry, so the
    caller keeps its plain per-tensor path for every other layout.
    """
    if index_q.ndim != 2 or index_k.ndim != 2 or index_z.ndim != 2:
        return None
    if positions.ndim != 1:
        return None
    # The gather walks the last dim with unit stride. ``index_norm_rope``
    # validates that for q and k only, so z is re-checked here and anything
    # else falls back to ``contiguous``.
    if index_q.stride(-1) != 1 or index_k.stride(-1) != 1 or index_z.stride(-1) != 1:
        return None
    num_tokens = int(index_q.shape[0])
    if num_tokens <= 0 or int(positions.numel()) != num_tokens:
        return None
    q_width = int(index_q.shape[1])
    k_width = int(index_k.shape[1])
    z_width = int(index_z.shape[1])
    max_width = max(q_width, k_width, z_width)
    if max_width <= 0:
        return None

    copy_qkz = not (
        index_q.is_contiguous() and index_k.is_contiguous() and index_z.is_contiguous()
    )
    copy_pos = positions.dtype != torch.int32 or not positions.is_contiguous()
    if not copy_qkz and not copy_pos:
        return index_q, index_k, index_z, positions

    device = index_q.device
    if copy_qkz:
        q = torch.empty((num_tokens, q_width), device=device, dtype=index_q.dtype)
        k = torch.empty((num_tokens, k_width), device=device, dtype=index_k.dtype)
        z = torch.empty((num_tokens, z_width), device=device, dtype=index_z.dtype)
    else:
        q, k, z = index_q, index_k, index_z
    pos_out = (
        torch.empty((num_tokens,), device=device, dtype=torch.int32)
        if copy_pos
        else positions
    )

    _indexer_inputs_pack_kernel[
        (num_tokens, triton.cdiv(max_width, _PACK_BLOCK) if copy_qkz else 1)
    ](
        index_q,
        index_k,
        index_z,
        q,
        k,
        z,
        positions,
        pos_out,
        q_width,
        k_width,
        z_width,
        int(index_q.stride(0)),
        int(index_k.stride(0)),
        int(index_z.stride(0)),
        int(positions.stride(0)),
        COPY_QKZ=copy_qkz,
        COPY_POS=copy_pos,
        BLOCK=_PACK_BLOCK,
        num_warps=4,
    )
    return q, k, z, pos_out


def indexer_norm_rope(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare indexer q/k/z. ``index_z`` is returned contiguous, untouched."""
    if head_dim <= 0 or num_q_heads <= 0 or num_k_heads <= 0:
        raise ValueError(
            "head_dim / num_q_heads / num_k_heads must be positive; got "
            f"head_dim={head_dim}, num_q_heads={num_q_heads}, "
            f"num_k_heads={num_k_heads}."
        )
    if rotary_dim < 0 or 2 * rotary_dim > head_dim:
        raise ValueError(
            f"rotary_dim must satisfy 0 <= 2*rotary_dim <= head_dim, got "
            f"rotary_dim={rotary_dim}, head_dim={head_dim}"
        )
    if head_dim != 256 or rotary_dim != 16:
        raise ValueError(
            "mcoplib indexer_norm_rope only supports head_dim=256 and "
            f"rotary_dim=16, got head_dim={head_dim}, rotary_dim={rotary_dim}"
        )
    if index_q.ndim != 2 or index_k.ndim != 2 or index_z.ndim != 2:
        raise ValueError(
            "index_q, index_k and index_z must be 2D; "
            f"got index_q.ndim={index_q.ndim} "
            f"shape={tuple(index_q.shape)}, index_k.ndim={index_k.ndim} "
            f"shape={tuple(index_k.shape)}, index_z.ndim={index_z.ndim} "
            f"shape={tuple(index_z.shape)}."
        )
    num_tokens = index_q.shape[0]
    if (
        index_k.shape[0] != num_tokens
        or index_z.shape[0] != num_tokens
        or positions.numel() != num_tokens
    ):
        raise ValueError("Indexer q/k/z and positions must have the same token count")
    if (
        index_k.device != index_q.device
        or index_z.device != index_q.device
        or positions.device != index_q.device
    ):
        raise ValueError("Indexer q/k/z and positions must be on the same device")
    if index_q.shape[-1] != num_q_heads * head_dim:
        raise ValueError(
            f"index_q last dim must be {num_q_heads * head_dim}, got {index_q.shape[-1]}"
        )
    if index_k.shape[-1] != num_k_heads * head_dim:
        raise ValueError(
            f"index_k last dim must be {num_k_heads * head_dim}, got {index_k.shape[-1]}"
        )
    if index_q.stride(-1) != 1 or index_k.stride(-1) != 1:
        raise ValueError(
            "index_q and index_k must be contiguous in the last "
            f"dimension; got index_q shape={tuple(index_q.shape)} "
            f"stride={tuple(index_q.stride())}, index_k "
            f"shape={tuple(index_k.shape)} "
            f"stride={tuple(index_k.stride())}."
        )

    # split_indexer returns column views; mcoplib requires contiguous tensors.
    # positions is an int64 vLLM tensor it wants as contiguous int32. One fused
    # pass covers both, replacing four per-layer torch copy kernels.
    packed = _pack_indexer_inputs(
        index_q,
        index_k,
        index_z,
        positions.reshape(-1),
    )
    if packed is not None:
        q, k, z, pos = packed
    else:
        q = index_q.contiguous()
        k = index_k.contiguous()
        z = index_z.contiguous()
        pos = positions.reshape(-1)
        if pos.dtype != torch.int32:
            pos = pos.to(dtype=torch.int32)
        pos = pos.contiguous()
    qw = q_norm_weight.reshape(-1).contiguous()
    kw = k_norm_weight.reshape(-1).contiguous()
    kb = k_norm_bias.reshape(-1).contiguous()
    c = cos.contiguous()
    s = sin.contiguous()
    return ops.indexer_norm_rope(
        q,
        k,
        z,
        qw,
        kw,
        kb,
        c,
        s,
        pos,
        head_dim,
        rotary_dim,
        float(eps),
        float(q_norm_weight_bias),
    )


def fused_indexer_norm_rope_forward_impl(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    knorm_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_id: torch.Tensor,
    head_dim: int,
    num_q_head: int,
    num_k_head: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """vLLM custom-op signature: ``index_z`` is the 3rd positional argument."""
    return indexer_norm_rope(
        index_q,
        index_k,
        index_z,
        qnorm_weight,
        knorm_weight,
        knorm_bias,
        cos,
        sin,
        pos_id,
        head_dim=head_dim,
        num_q_heads=num_q_head,
        num_k_heads=num_k_head,
        rotary_dim=rotary_dim,
        eps=eps,
        q_norm_weight_bias=q_norm_weight_bias,
    )
