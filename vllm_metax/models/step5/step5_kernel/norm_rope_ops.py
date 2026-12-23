# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Registration of the Step5 Norm+RoPE ``torch.ops.vllm.maca_*`` custom ops.

Scope is the two Norm+RoPE kernel modules: the main Q/K and KV-cache
variants in ``qknorm_rope`` and one from ``indexer_norm_rope``,
all sharing the "RMSNorm/LayerNorm then NeoX partial RoPE" shape. Nothing else
in the package is registered here, which is why the file is named for the
kernels rather than for the ``maca_`` op prefix they happen to carry.

``qknorm_rope`` / ``indexer_norm_rope`` launch the Triton and mcoplib
kernels. This module is
the boundary that makes them visible to ``torch.compile``: registering is an
import side effect, so it lives here rather than in the package ``__init__``.

Each op needs a ``fake_impl`` because the compiler traces the call before any
kernel runs; the fake returns correctly-shaped empty tensors and never touches
the real launch. Each output is a fresh allocation. Cache-writing ops
return a dependency for the subsequent attention op.

The ``maca_`` prefix on the *op names* -- the MetaX platform name, matching
every other MACA-side switch in this tree -- keeps them from colliding with the
ops that ``vllm.models.step5.kernels`` registers on NVIDIA; the file name
follows the kernels instead.
"""

import torch

from vllm.utils.torch_utils import direct_register_custom_op

from .indexer_norm_rope import (
    fused_indexer_norm_rope_forward_impl as _fused_indexer_norm_rope_impl,
)
from .qknorm_rope import (
    fused_qknorm_rope_cache_forward_impl as _fused_qknorm_rope_cache_impl,
    fused_qknorm_rope_fp8_cache_forward_impl as _fused_qknorm_rope_fp8_cache_impl,
    fused_qknorm_rope_forward_impl as _fused_qknorm_rope_impl,
)

__all__ = [
    "fused_indexer_norm_rope_forward_impl",
    "fused_qknorm_rope_cache_forward_impl",
    "fused_qknorm_rope_fp8_cache_forward_impl",
    "fused_qknorm_rope_forward_impl",
]


def _fused_qknorm_rope_forward_impl_fake(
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
    kv_width = num_kv_head * head_dim
    return (
        qkv.new_empty((qkv.shape[0], num_q_head * head_dim)),
        qkv.new_empty((qkv.shape[0], kv_width)),
        qkv.new_empty((qkv.shape[0], kv_width)),
    )


def _fused_qknorm_rope_cache_forward_impl_fake(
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
    q, k, v = _fused_qknorm_rope_forward_impl_fake(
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
    return q, k, v, qkv.new_empty((0,))


def _fused_qknorm_rope_fp8_cache_forward_impl_fake(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    layer_name: str,
    eps: float,
    norm_weight_bias: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        qkv.new_empty(
            (qkv.shape[0], num_q_heads * head_dim), dtype=torch.float8_e4m3fn
        ),
        qkv.new_empty((0,)),
    )


def _fused_indexer_norm_rope_forward_impl_fake(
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
    return (
        index_q.new_empty(index_q.shape),
        index_k.new_empty(index_k.shape),
        index_z.new_empty(index_z.shape),
    )


direct_register_custom_op(
    op_name="maca_fused_qknorm_rope_forward_impl",
    op_func=_fused_qknorm_rope_impl,
    mutates_args=[],
    fake_impl=_fused_qknorm_rope_forward_impl_fake,
)

direct_register_custom_op(
    op_name="maca_fused_qknorm_rope_cache_forward_impl",
    op_func=_fused_qknorm_rope_cache_impl,
    mutates_args=[],
    fake_impl=_fused_qknorm_rope_cache_forward_impl_fake,
)

direct_register_custom_op(
    op_name="maca_fused_qknorm_rope_fp8_cache_forward_impl",
    op_func=_fused_qknorm_rope_fp8_cache_impl,
    mutates_args=[],
    fake_impl=_fused_qknorm_rope_fp8_cache_forward_impl_fake,
)

direct_register_custom_op(
    op_name="maca_fused_indexer_norm_rope_forward_impl",
    op_func=_fused_indexer_norm_rope_impl,
    mutates_args=[],
    fake_impl=_fused_indexer_norm_rope_forward_impl_fake,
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
    return torch.ops.vllm.maca_fused_qknorm_rope_forward_impl(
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
    return torch.ops.vllm.maca_fused_qknorm_rope_cache_forward_impl(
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
        layer_name,
        eps,
        norm_weight_bias,
    )


def fused_qknorm_rope_fp8_cache_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    layer_name: str,
    eps: float,
    norm_weight_bias: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.maca_fused_qknorm_rope_fp8_cache_forward_impl(
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        positions,
        head_dim,
        num_q_heads,
        num_kv_heads,
        rotary_pairs,
        layer_name,
        eps,
        norm_weight_bias,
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
    return torch.ops.vllm.maca_fused_indexer_norm_rope_forward_impl(
        index_q,
        index_k,
        index_z,
        qnorm_weight,
        knorm_weight,
        knorm_bias,
        cos,
        sin,
        pos_id,
        head_dim,
        num_q_head,
        num_k_head,
        rotary_dim,
        eps,
        q_norm_weight_bias,
    )
