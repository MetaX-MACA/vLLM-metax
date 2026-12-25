# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project
#
# -----------------------------------------------------------------------------
# Note: Small-batch decode path for the TP4 W8A8 Qwen3.5-MoE target model that
#     target_prepare.py prepares at load time: fused INT8 shared experts,
#     reuse of the shared-expert input quantization by the routed experts, and
#     a merged GDN QKVZ/BA input projection. Layers that target_prepare.py did
#     not mark keep the upstream behavior. Layers are marked only for the model
#     loaded from $MODEL_PATH/llm-only; JOY_EXPERIMENT_PREFILL_ALIGN=1 extends
#     the local routing kernel to block size 32 and up to 192 rows.
#
# Affected versions: vLLM 0.35.0
#
# Remove at: Upstream offers shared-expert input reuse and per-layer fused
#     projection hooks, or the small-batch MoE helpers under
#     vllm_metax/model_executor/layers/fused_moe/ are removed.
# -----------------------------------------------------------------------------

"""Runtime patches that wire the small-batch MoE helpers into the vLLM code."""

import os
from typing import cast

import torch
import torch.nn.functional as F
from einops import rearrange

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner, _unpack
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _BA_PROJ_OVERLAP_MAX_TOKENS,
)
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
from vllm.model_executor.model_loader import utils as model_loader_utils
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.utils.torch_utils import _encode_layer_name
from vllm_metax.model_executor.layers.fused_moe import jt_scope
from vllm_metax.patch import patch


@patch(
    "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep",
    "_quantize_input",
)
def _quantize_input(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    defer_input_quant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Defer input quant to moe kernel for backends (e.g. AITER, FI)
    # which use a single kernel call for quant + experts.
    if defer_input_quant:
        return a1, None

    input_sf = (
        quant_config.a1_gscale if quant_config.use_nvfp4_w4a4 else quant_config.a1_scale
    )
    # /-------------------- MetaX Modification --------------------\
    if (
        quant_config.quant_dtype == torch.int8
        and quant_config.per_act_token_quant
        and input_sf is None
        and quant_config.block_shape is None
        and a1.ndim == 2
        and a1.shape[1] == 2048
        and 0 < a1.shape[0] <= 48
    ):
        from vllm_metax.model_executor.layers.fused_moe.jt_scope import consume

        pair = consume(a1)
        if pair is not None:
            return pair
    # \-------------------- MetaX Modification --------------------/
    a1q, a1q_scale = moe_kernel_quantize_input(
        a1,
        input_sf,
        quant_dtype=quant_config.quant_dtype,
        per_act_token_quant=quant_config.per_act_token_quant,
        block_shape=quant_config.block_shape,
        is_scale_swizzled=quant_config.is_scale_swizzled,
        is_scale_transposed=quant_config.is_scale_transposed,
        mx_alignment=quant_config.mx_alignment,
    )

    return a1q, a1q_scale


@patch(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    "MoERunner._forward_impl",
)
def _forward_impl(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None = None,
) -> (
    torch.Tensor
    | UnfinalizedMoEOutput
    | tuple[torch.Tensor, torch.Tensor | UnfinalizedMoEOutput]
):
    """Entry point called by the custom op to run the MoE computation.

    Handles pre-dispatch setup (gate application, external shared expert
    triggering, quant config init) then performs the following steps
    within the sequence-parallel context.

    - Performs expert routing
    - fused MoE kernel execution
    - shared expert computation.

    Returns routed output, optionally paired with shared-expert output. A
    fused consumer may request the routed output in deferred-finalize form.
    """
    # /-------------------- MetaX Modification --------------------\
    # moe_forward / moe_forward_shared bind their op bodies at import time,
    # so the shared-expert input fallback lives here instead of in the ops.
    shared_experts_input = (
        hidden_states if shared_experts_input is None else shared_experts_input
    )
    # \-------------------- MetaX Modification --------------------/
    # TODO(bnell): this can be removed after MK migration is complete.
    self.routed_experts._ensure_moe_quant_config_init()

    # If using multi-stream overlap for shared experts, we must launch it
    # before routed expert dispatch.
    shared_experts_overlapping = False
    if self._shared_experts is not None:
        shared_experts_overlapping = self._shared_experts.maybe_forward_async(
            shared_experts_input
        )

    # If the Runner holds the gate, apply it after the stream sync,
    # so it can run overlapped with the
    # NOTE: in future PR, MoE runner will always hold the gate.
    if self.gate is not None:
        if self._fse_fuse_gate:
            router_logits = dispatch_unquantized_gemm()(
                self, hidden_states, self._combined_gate_weight, None
            )
        else:
            router_logits, _ = self.gate(hidden_states)

    with self._sequence_parallel_context():
        # TODO(bnell): parts of the dispatch/combine steps will go away once
        # #32567 lands and the remaining kernels are made MKs.  The PCP
        # code will probably remain
        hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(
            hidden_states,
            router_logits,
        )

        shared_output, hidden_states = self._apply_quant_method(
            hidden_states=hidden_states,
            router_logits=router_logits,
            shared_experts_input=shared_experts_input,
            input_ids=input_ids,
            shared_experts_overlapping=shared_experts_overlapping,
            hidden_states_scale=hidden_states_scale,
        )

        return self._maybe_combine(
            shared_output,
            hidden_states,
        )


original_apply_quant_method = MoERunner._apply_quant_method
original_process_weights_after_loading = (
    model_loader_utils.process_weights_after_loading
)


@patch(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    "MoERunner._apply_quant_method",
)
@jt_scope.scoped
def _apply_quant_method(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None = None,
    shared_experts_overlapping: bool = False,
    hidden_states_scale: torch.Tensor | None = None,
):
    return original_apply_quant_method(
        self,
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids,
        shared_experts_overlapping,
        hidden_states_scale,
    )


@patch(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    "MoERunner.forward",
)
def _moe_runner_forward(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    shared_experts_input: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke the fused moe layer.

    Input:
    - hidden_states
    - router_logits

    Output:
    - The new hidden_states.

    Calling sequence
    - forward
      - self._forward_entry (_moe_forward or _moe_forward_shared custom op)
        - _forward_impl

    Note: The existence of _moe_forward and _moe_forward_shared custom ops are due
    to the following reason:
    1. pytorch cannot handle union types in custom op signatures so
       _moe_forward and _moe_forward_shared must be split.
    """
    # Apply transform for routed experts (e.g., latent projection for
    # latent MoE). When the caller pre-applies the routed input transform
    # outside the runner (e.g. to overlap it on a separate stream), it
    # passes the already-transformed routed input as ``hidden_states`` and
    # the original hidden states as ``shared_experts_input``; skip the
    # transform in that case so shared experts still see the original input.
    if shared_experts_input is None:
        hidden_states, shared_experts_input = self.apply_routed_input_transform(
            hidden_states
        )

    # Record before `_maybe_pad_hidden_states` pads activations to match
    # `moe_config.hidden_dim`, e.g. after `align_fp4_moe_hidden_dim_for_fi`
    # so routed output can be trimmed before
    # shared+routed add / latent up proj if needed.

    hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
        self._maybe_pad_hidden_states(
            shared_experts_input,
            hidden_states,
        )
    )

    # /-------------------- MetaX Modification --------------------\
    # Deduplicate before graph lowering, only for literally the same tensor.
    # The shared-op fake implementation already supports the None case.
    same_input = (
        self._shared_experts is not None
        and self.routed_input_transform is None
        and shared_experts_input is hidden_states
    )

    result = self._forward_entry(
        hidden_states,
        router_logits,
        None if same_input else shared_experts_input,
        input_ids,
        self._encode_layer_name(),
        self.moe_config.hidden_dim_unpadded
        if self._quant_method.has_unpadded_output
        else 0,
    )
    # \-------------------- MetaX Modification --------------------/

    #
    # Note: there are two all-reduce points below. They are mutually
    # exclusive, controlled by _fused_output_is_reduced
    #  - When True: the combine kernel already reduced fused_output,
    #    so we reduce shared_output here to match, then skip the
    #    all-reduce in _maybe_reduce_final_output.
    #  - When False: neither output is reduced yet, so we combine
    #    them first and all-reduce the sum in _maybe_reduce_final_output.

    # Extract outputs from result
    shared_output, fused_output = _unpack(result)
    fused_output = cast(torch.Tensor, fused_output)

    if og_hidden_dim_pre_xform is not None:
        fused_output = fused_output[..., :og_hidden_dim_pre_xform]

    fused_output_is_reduced = self._fused_output_is_reduced

    # Latent routed output has to be reduced before output transform,
    # because the transform may include non-linear normalization.
    fused_output, fused_output_is_reduced = (
        self._maybe_reduce_routed_output_before_transform(
            fused_output,
            fused_output_is_reduced,
        )
    )

    # If routed output is already reduced, reduce shared to match.
    # See note above re: the two all-reduce points.
    shared_output = self._maybe_reduce_shared_expert_output(
        shared_output, fused_output_is_reduced
    )

    shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
        shared_output, fused_output
    )

    # Apply output transform (e.g. latent -> full dim). A transform that
    # sets `accumulates_residual` adds the shared output itself, e.g. in
    # its GEMM epilogue.
    if shared_output is not None and getattr(
        self.routed_output_transform, "accumulates_residual", False
    ):
        result = self.apply_routed_output_transform(
            fused_output, residual=shared_output
        )
    else:
        fused_output = self.apply_routed_output_transform(fused_output)
        result = fused_output if shared_output is None else shared_output + fused_output

    result = self._maybe_reduce_final_output(
        result, og_hidden_dim_post_xform, fused_output_is_reduced
    )

    return self._maybe_add_zero_expert_output(result)


@patch("vllm.model_executor.models.qwen3_moe", "Qwen3MoeMLP.forward")
def _qwen3_moe_mlp_forward(self, x):
    # /-------------------- MetaX Modification --------------------\
    if getattr(self, "_jt_share_input", False):
        gate_up = torch.ops.jt_moe.shared_up(
            x, self.gate_up_proj.weight, self.gate_up_proj.weight_scale
        )
    else:
        gate_up, _ = self.gate_up_proj(x)
    if getattr(self, "_jt_down", False):
        out = torch.ops.jt_moe.shared_down(
            gate_up, self.down_proj.weight, self.down_proj.weight_scale
        )
    else:
        out = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        out, _ = self.down_proj(out)

    if self.expert_gate is not None:
        gate = self.expert_gate(x)[0]
        if getattr(self, "_jt_gate", False):
            out = torch.ops.jt_moe.gate(out, gate)
        else:
            out = F.sigmoid(gate) * out
    # \-------------------- MetaX Modification --------------------/

    return out


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.forward_cuda",
)
def forward_cuda(
    self,
    hidden_states: torch.Tensor,
    qkvz_input: QuantizedActivation | None = None,
) -> torch.Tensor:
    """Forward pass with three parts:
    1. Input projection
    2. Core attention (custom op)
    3. Output projection

    `qkvz_input`, if given, is `hidden_states` pre-quantized for
    in_proj_qkvz; in_proj_ba still reads `hidden_states`.
    """
    num_tokens = hidden_states.size(0)
    # ============================================================
    # Part 1: Input Projection
    # ============================================================
    qkvz_in = hidden_states if qkvz_input is None else qkvz_input
    # /-------------------- MetaX Modification --------------------\
    if qkvz_input is None and hasattr(self, "_joyk234_joint"):
        # One GEMM feeds both projections, so they must read one input.
        from vllm_metax.patch.models.qwen.proj_pack import packed_pair

        mixed_qkvz, ba = packed_pair(hidden_states, self._joyk234_joint)
    elif self._ba_stream is None:
        # \-------------------- MetaX Modification --------------------/
        mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
        ba, _ = self.in_proj_ba(hidden_states)
    else:
        # Hide the tiny ba GEMM on the aux stream. Only under CUDA graph
        # capture: eagerly the stream switch costs more host time than it
        # saves. ba is enqueued first (aux-first order); qkvz-first
        # regressed block-FP8 qkvz from ~100 tokens.
        start, done = self._ba_events
        mixed_qkvz, (ba,) = execute_in_parallel(
            lambda: self.in_proj_qkvz(qkvz_in)[0],
            [lambda: self.in_proj_ba(hidden_states)[0]],
            start,
            [done],
            [self._ba_stream],
            enable=num_tokens <= _BA_PROJ_OVERLAP_MAX_TOKENS
            and torch.cuda.is_current_stream_capturing(),
        )

    use_fused_gdn_spec_decode = (
        self.enable_fused_gdn_spec_decode
        and hidden_states.dtype == torch.bfloat16
        and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
    )
    if use_fused_gdn_spec_decode:
        # Uninitialized like the non-fused path below.
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
            mixed_qkvz,
            ba,
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )
        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    if self.gqa_interleaved_layout:
        # Qwen3-Next: unpack the interleaved GQA layout
        query, key, value, z, b, a = self.fix_query_key_value_ordering(mixed_qkvz, ba)
        query, key, value = map(
            lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
        )
        mixed_qkv = torch.cat((query, key, value), dim=-1)
    else:
        # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        if self._fused_gdn_gated_rms_norm is None:
            z = z.reshape(z.size(0), -1, self.head_v_dim)
        b, a = self.split_ba(ba)

    # ============================================================
    # Part 2: Core Attention (Custom Op)
    # ============================================================
    # Uninitialized like the other attention backends: _forward_core
    # writes every row up to num_actual_tokens. Padding rows behind it
    # are only read by row-wise ops and never reach sampled outputs.
    core_attn_out = torch.empty(
        (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    # b/a may stay strided chunk views of ba: the packed decode, prefill
    # (fused_post_conv_prep) and ROCm fallback kernels consume row strides
    # directly, and fused_sigmoid_gating_delta_rule_update contiguous()
    # internally where needed.
    torch.ops.vllm.qwen_gdn_attention_core(
        mixed_qkv,
        b,
        a,
        core_attn_out,
        layer_name=_encode_layer_name(self.prefix),
    )

    if self._fused_gdn_gated_rms_norm is not None and not self.gqa_interleaved_layout:
        out2d = core_attn_out.view(num_tokens, -1)
        out_proj_input = self._fused_gdn_gated_rms_norm(
            x=out2d,
            z=z,
            weight=self.norm.weight,
            out=out2d,
            out_proj=self.out_proj,
            eps=self.norm.eps,
            num_v_heads=self.num_v_heads // self.tp_size,
            head_v_dim=self.head_v_dim,
            norm_before_gate=self.norm.norm_before_gate,
            activation=self.norm.activation,
        )
        output, _ = self.out_proj(out_proj_input)
        return output

    # ============================================================
    # Part 3: Output Projection
    # ============================================================
    return self._output_projection(core_attn_out, z)


@patch("vllm.model_executor.model_loader.utils", "process_weights_after_loading")
def process_weights_after_loading(model, model_config, target_device) -> None:
    original_process_weights_after_loading(model, model_config, target_device)
    # /-------------------- MetaX Modification --------------------\
    target_path = os.path.join(
        os.getenv("MODEL_PATH", "/ufs/models/target"), "llm-only"
    )
    if os.path.normpath(str(model_config.model)) == os.path.normpath(target_path):
        from vllm_metax.patch.models.qwen.target_prepare import prepare_target

        prepare_target(model, model_config.dtype)
    # \-------------------- MetaX Modification --------------------/
