# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Packed QKV RMSNorm + NeoX partial RoPE.

Public contract matches ``kernel.py::fused_qknorm_rope`` and vLLM
``fused_qknorm_rope_forward_impl``. Production calls
``torch.ops._C.step5_fused_qk_norm_rope`` (``mcoplib._C``,
``USE_PRECOMPILED_KERNEL=1``) with preallocated ``q_out`` / ``k_out`` /
``v_out``.

* packed layout ``[Q heads, K heads, V heads]``
* Q/K: RMSNorm ``x / rms * (w + norm_weight_bias)`` then NeoX partial RoPE
* BF16 materialization between norm and RoPE
* V: bit-exact copy, no arithmetic; ``qkv`` is not written
* ``rotary_dim`` / ``rotary_pairs`` is the pair count (half-width)
* ``q_out`` / ``k_out`` / ``v_out`` are all given or all omitted

Step5 uses ``head_dim=192``, ``rotary_pairs=96`` on sliding layers and ``32``
on DSA full-attention layers (``partial_rotary_factor=1/3``).

This module is the computation. The ``torch.ops.vllm.maca_*`` registration that
makes it opaque to ``torch.compile`` (with the fake impls the tracer needs) lives
in ``norm_rope_ops.py``.
"""

from __future__ import annotations

import torch

HEAD_DIM = 192


def fused_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize and rotate packed TP-local Q/K heads, and copy V exactly."""
    if head_dim <= 0 or num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            "head_dim / num_q_heads / num_kv_heads must be positive; got "
            f"head_dim={head_dim}, num_q_heads={num_q_heads}, "
            f"num_kv_heads={num_kv_heads}."
        )
    if rotary_pairs < 0 or 2 * rotary_pairs > head_dim:
        raise ValueError(
            f"rotary_pairs must satisfy 0 <= 2*rotary_pairs <= head_dim, got "
            f"rotary_pairs={rotary_pairs}, head_dim={head_dim}"
        )
    packed_width = (num_q_heads + 2 * num_kv_heads) * head_dim
    if qkv.ndim != 2 or qkv.shape[-1] < packed_width:
        raise ValueError(
            f"qkv must have shape [tokens, >= {packed_width}], got {tuple(qkv.shape)}"
        )
    if qkv.stride(-1) != 1:
        raise ValueError(
            "qkv must be contiguous in its last dimension; got "
            f"shape={tuple(qkv.shape)} stride={tuple(qkv.stride())} "
            f"dtype={qkv.dtype} on {qkv.device}."
        )
    provided = (q_out is not None, k_out is not None, v_out is not None)
    if any(provided) and not all(provided):
        raise ValueError(
            "q_out, k_out, and v_out must be all given or all omitted; "
            f"got q_out={'given' if provided[0] else None}, "
            f"k_out={'given' if provided[1] else None}, "
            f"v_out={'given' if provided[2] else None}."
        )

    tokens = qkv.shape[0]
    q_width = num_q_heads * head_dim
    kv_width = num_kv_heads * head_dim
    if not all(provided):
        q_out = torch.empty((tokens, q_width), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((tokens, kv_width), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((tokens, kv_width), device=qkv.device, dtype=qkv.dtype)

    return torch.ops._C.step5_fused_qk_norm_rope(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_pairs,
        float(eps),
        float(norm_weight_bias),
        q_out,
        k_out,
        v_out,
    )


def fused_qknorm_rope_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_id: torch.Tensor,
    head_dim: int,
    num_q_head: int,
    num_kv_head: int,
    rotary_dim: int,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """vLLM / CuTe-DSL signature. ``rotary_dim`` is the pair count."""
    return fused_qknorm_rope(
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        pos_id,
        head_dim=head_dim,
        num_q_heads=num_q_head,
        num_kv_heads=num_kv_head,
        rotary_pairs=rotary_dim,
        eps=eps,
        norm_weight_bias=norm_weight_bias,
    )


def fused_qknorm_rope_cache_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_id: torch.Tensor,
    head_dim: int,
    num_q_head: int,
    num_kv_head: int,
    rotary_dim: int,
    layer_name: str,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Norm+RoPE, then write K/V into the attention layer cache when mapped.

    NVIDIA Optimus fuses the cache store into one native kernel. MetaX runs
    ``step5_fused_qk_norm_rope`` into preallocated Q/K/V and delegates the
    store to the backend. The dummy tensor preserves compile-time ordering
    with attention.
    """
    q, k, v = fused_qknorm_rope_forward_impl(
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        pos_id,
        head_dim,
        num_q_head,
        num_kv_head,
        rotary_dim,
        eps,
        norm_weight_bias,
    )
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, attn_layer, kv_cache, slot_mapping = get_attention_context(layer_name)
    if slot_mapping is not None:
        attn_layer.impl.do_kv_cache_update(
            attn_layer,
            k.view(-1, num_kv_head, head_dim),
            v.view(-1, num_kv_head, head_dim),
            kv_cache,
            slot_mapping,
        )
    dummy = torch.empty(0, device=qkv.device, dtype=qkv.dtype)
    return q, k, v, dummy
