# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 custom ops exposed to torch.compile and CUDA-graph capture.

These ops are registered as ``torch.ops.vllm.<name>`` with a ``fake_impl`` the
compiler traces before any kernel runs:

* ``step5_padded_reduce_scatter`` -- pad odd token counts before TP reduce-scatter.
* ``step5_materialize_gate_input`` -- opaque clone so the gate's input
  materialization survives the Dynamo graph as one node.
* ``step5_fused_gate_materialize`` -- folds the two materialization copies and
  the head-wise gate into a single kernel.
* ``step5_dsa_attention_with_output`` -- the DSA attention entry, kept eager
  across capture because it drives the CSA summary update.
* ``step5_shared_routed`` -- MoE shared/routed dispatch, which has to pick the
  overlap or serial path from data the graph cannot see.

``step5_shared_routed`` looks its layer up in ``_STEP5_MOE_LAYERS``; the registry
lives here because the op is its only reader. ``Step5MoE`` gets its key from
``register_moe_layer`` at construction time.
"""

import typing
import weakref
from typing import Any

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import tensor_model_parallel_reduce_scatter
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_metax.models.step5.envs as step5_envs

from .step5_kernel._common import copy_contiguous, gate_materialize

__all__ = [
    "register_moe_layer",
    "step5_dsa_attention_with_output",
    "step5_fused_gate_materialize",
    "step5_materialize_gate_input",
    "step5_shared_routed",
]


def _padded_reduce_scatter(output: torch.Tensor, tp_size: int) -> torch.Tensor:
    pad_rows = (-output.shape[0]) % tp_size
    if pad_rows:
        output = torch.nn.functional.pad(output, (0, 0, 0, pad_rows))
    return tensor_model_parallel_reduce_scatter(output, dim=0)


def _padded_reduce_scatter_fake(output: torch.Tensor, tp_size: int) -> torch.Tensor:
    return output.new_empty(
        ((output.shape[0] + tp_size - 1) // tp_size, *output.shape[1:])
    )


direct_register_custom_op(
    op_name="step5_padded_reduce_scatter",
    op_func=_padded_reduce_scatter,
    fake_impl=_padded_reduce_scatter_fake,
)


def step5_materialize_gate_input(tensor: torch.Tensor) -> torch.Tensor:
    return copy_contiguous(tensor)


def step5_materialize_gate_input_fake(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(tensor)


direct_register_custom_op(
    op_name="step5_materialize_gate_input",
    op_func=step5_materialize_gate_input,
    fake_impl=step5_materialize_gate_input_fake,
)


def step5_fused_gate_materialize(
    attn_output: torch.Tensor, extra_dims: torch.Tensor, head_dim: int
) -> torch.Tensor:
    # T2: collapse the two materialization copies + the head-wise gate into
    # one opaque kernel writing the gated stable buffer. Only reached when
    # use_head_wise_attn_gate and the kernel preconditions hold; the wrapper
    # replicates the unfused aten chain otherwise.
    return gate_materialize(attn_output, extra_dims, int(head_dim))


def step5_fused_gate_materialize_fake(
    attn_output: torch.Tensor, extra_dims: torch.Tensor, head_dim: int
) -> torch.Tensor:
    return torch.empty_like(attn_output)


direct_register_custom_op(
    op_name="step5_fused_gate_materialize",
    op_func=step5_fused_gate_materialize,
    fake_impl=step5_fused_gate_materialize_fake,
)


@eager_break_during_capture
@maybe_transfer_kv_layer
def step5_dsa_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    dsa_proxy_query: torch.Tensor,
    dsa_proxy_key: torch.Tensor,
    dsa_proxy_weights: torch.Tensor,
    dsa_proxy_z: torch.Tensor | None = None,
    dsa_summary_cache_sum: torch.Tensor | None = None,
    dsa_summary_cache_count: torch.Tensor | None = None,
    dsa_csa_active_region_ids: torch.Tensor | None = None,
    dsa_csa_active_slot_by_region: torch.Tensor | None = None,
    dsa_csa_numerator: torch.Tensor | None = None,
    dsa_csa_denominator: torch.Tensor | None = None,
    dsa_csa_max: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
    dsa_summary_cache_mean: torch.Tensor | None = None,
    dsa_csa_active_token_k: torch.Tensor | None = None,
    dsa_csa_active_token_z: torch.Tensor | None = None,
    dsa_csa_active_token_valid: torch.Tensor | None = None,
    dsa_order_token: torch.Tensor | None = None,
    dsa_pd_raw_tail: torch.Tensor | None = None,
    dsa_pd_raw_positions: torch.Tensor | None = None,
) -> None:
    # kv_cache_dummy_dep orders the split KV update before DSA attention.  The
    # summary tensors and the PD raw-tail ring are explicit mutated args so
    # torch.compile/CUDA graph see the side effects performed through the
    # Step5-local summary sidecar.
    # dsa_order_token is a model-wide dependency token: each DSA layer has
    # private CSA state tensors, while its metadata/scratch pool is shared.
    # Mutating this token forces compiled calls to remain in layer order.
    if dsa_order_token is not None:
        # Use a non-idempotent write rather than zero_(): it makes the
        # dependency visible even to aggressive compiler dead-write
        # elimination, while the token is reset at capture/wake boundaries.
        dsa_order_token.add_(1)
    del (
        kv_cache_dummy_dep,
        dsa_summary_cache_sum,
        dsa_summary_cache_count,
        dsa_csa_active_region_ids,
        dsa_csa_active_slot_by_region,
        dsa_csa_numerator,
        dsa_csa_denominator,
        dsa_csa_max,
        dsa_summary_cache_mean,
        dsa_csa_active_token_k,
        dsa_csa_active_token_z,
        dsa_csa_active_token_valid,
        dsa_order_token,
        dsa_pd_raw_tail,
        dsa_pd_raw_positions,
    )
    with torch.profiler.record_function("step5_dsa.op.get_attention_context"):
        attn_metadata, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    with torch.profiler.record_function("step5_dsa.op.impl_forward"):
        typing.cast(Any, attn_layer.impl).forward(
            attn_layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output=output,
            dsa_proxy_query=dsa_proxy_query,
            dsa_proxy_key=dsa_proxy_key,
            dsa_proxy_weights=dsa_proxy_weights,
            dsa_proxy_z=dsa_proxy_z,
        )


def step5_dsa_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    dsa_proxy_query: torch.Tensor,
    dsa_proxy_key: torch.Tensor,
    dsa_proxy_weights: torch.Tensor,
    dsa_proxy_z: torch.Tensor | None = None,
    dsa_summary_cache_sum: torch.Tensor | None = None,
    dsa_summary_cache_count: torch.Tensor | None = None,
    dsa_csa_active_region_ids: torch.Tensor | None = None,
    dsa_csa_active_slot_by_region: torch.Tensor | None = None,
    dsa_csa_numerator: torch.Tensor | None = None,
    dsa_csa_denominator: torch.Tensor | None = None,
    dsa_csa_max: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
    dsa_summary_cache_mean: torch.Tensor | None = None,
    dsa_csa_active_token_k: torch.Tensor | None = None,
    dsa_csa_active_token_z: torch.Tensor | None = None,
    dsa_csa_active_token_valid: torch.Tensor | None = None,
    dsa_order_token: torch.Tensor | None = None,
    dsa_pd_raw_tail: torch.Tensor | None = None,
    dsa_pd_raw_positions: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="step5_dsa_attention_with_output",
    op_func=step5_dsa_attention_with_output,
    mutates_args=[
        "output",
        "dsa_summary_cache_sum",
        "dsa_summary_cache_count",
        "dsa_csa_active_region_ids",
        "dsa_csa_active_slot_by_region",
        "dsa_csa_numerator",
        "dsa_csa_denominator",
        "dsa_csa_max",
        "dsa_summary_cache_mean",
        "dsa_csa_active_token_k",
        "dsa_csa_active_token_z",
        "dsa_csa_active_token_valid",
        "dsa_order_token",
        "dsa_pd_raw_tail",
        "dsa_pd_raw_positions",
    ],
    fake_impl=step5_dsa_attention_with_output_fake,
)


def _step5_shared_dispatch_overlap_enabled(moe: Any) -> bool:
    """Return whether shared-expert/dispatch overlap (opt 1b) is enabled.

    True when DeepEP HT or LL dispatch is active and
    ``VLLM_METAX_STEP5_SHARED_EXPERT_DISPATCH_OVERLAP=1``.
    """
    if not step5_envs.VLLM_METAX_STEP5_SHARED_EXPERT_DISPATCH_OVERLAP:
        return False
    moe_config = moe.experts.moe_config
    return bool(moe_config.use_deepep_ht_kernels or moe_config.use_deepep_ll_kernels)


def _step5_shared_dispatch_overlap_applies(
    moe: Any,
    hidden_states: torch.Tensor,
) -> bool:
    """Check whether the aux-stream overlap path can be used for this call."""
    if not _step5_shared_dispatch_overlap_enabled(moe):
        return False
    if (
        hidden_states.shape[0]
        < step5_envs.VLLM_METAX_STEP5_SHARED_EXPERT_OVERLAP_MIN_TOKENS
    ):
        return False
    if not hidden_states.is_cuda:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        return False
    try:
        from vllm.utils.torch_utils import aux_stream, current_stream
    except Exception:
        return False
    try:
        return aux_stream() is not None and current_stream() is not None
    except Exception:
        return False


# Eager custom op so the capture check never enters the Dynamo FX graph.
# torch.cuda.is_current_stream_capturing() returns a bool; fullgraph
# compilation rejects that as a non-Tensor op output. The op still runs
# on every forward, so CUDA-graph capture takes the serial path and
# eager prefill keeps the aux-stream overlap.
_STEP5_MOE_LAYERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


_STEP5_MOE_NEXT_KEY = 0


def register_moe_layer(moe: Any) -> int:
    global _STEP5_MOE_NEXT_KEY
    key = _STEP5_MOE_NEXT_KEY
    _STEP5_MOE_NEXT_KEY += 1
    _STEP5_MOE_LAYERS[key] = moe
    return key


def step5_shared_routed(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: int,
    use_external_logits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    moe = _STEP5_MOE_LAYERS.get(layer_key)
    if moe is None:
        raise RuntimeError(
            f"Step5 MoE layer {layer_key} is not registered for shared/routed dispatch."
        )
    logits = router_logits if use_external_logits else None
    if moe._shared_group_state is not None:
        return moe._forward_shared_grouped(hidden_states, logits)
    if _step5_shared_dispatch_overlap_applies(moe, hidden_states):
        return moe._forward_shared_dispatch_overlap(hidden_states, logits)
    return moe._forward_serial(hidden_states, logits)


def step5_shared_routed_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: int,
    use_external_logits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="step5_shared_routed",
    op_func=step5_shared_routed,
    fake_impl=step5_shared_routed_fake,
)
