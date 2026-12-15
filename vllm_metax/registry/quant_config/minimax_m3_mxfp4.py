# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# MM31_MXFP4: new, MiniMax-only expert_dtype dispatch and strict MXFP4 loading.
"""Keep FP8 linears; reuse MetaX MXFP4 W4A16 experts without scale recasting."""

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    make_mxfp4_moe_quant_config,
)
from vllm_metax.registry.quant_config.mxfp4 import Mxfp4MoEMethod

# Use the configured vllm logging namespace so worker audit messages are visible.
logger = init_logger(__name__)


def minimax_m3_expert_dtype():
    """Resolve lazily, only during layer construction under a VllmConfig."""
    model = get_current_vllm_config().model_config
    hf = model.hf_config
    architectures = getattr(hf, "architectures", None) or []
    if not (
        getattr(hf, "model_type", None) == "minimax_m3_vl"
        or "MiniMaxM3SparseForConditionalGeneration" in architectures
        or "MiniMaxM3SparseForCausalLM" in architectures
    ):
        return None
    text = model.hf_text_config
    dtype = getattr(text, "expert_dtype", "fp8")
    if dtype not in ("fp4", "fp8"):
        raise ValueError(f"MiniMax-M3 expert_dtype must be fp4 or fp8, got {dtype!r}")
    logger.info_once(
        "MM31_MXFP4: Linear=FP8 (unchanged), routed expert_dtype=%s; "
        "fp4 selects MXFP4 group32 / BF16 activation (W4A16, not W4A8).",
        dtype,
    )
    return dtype


class MiniMaxM3Mxfp4MoEMethod(Mxfp4MoEMethod):
    """Use existing MetaX kernels with exact per-expert checkpoint coverage."""

    def __init__(self, moe):
        if moe.activation != MoEActivation.SWIGLUOAI_UNINTERLEAVE:
            raise ValueError("MiniMax-M3 MXFP4 requires non-interleaved SwiGLU-OAI")
        if moe.has_bias or moe.is_lora_enabled:
            raise ValueError("MiniMax-M3 MXFP4 adaptation does not support bias/LoRA")
        super().__init__(moe)
        self._loaded_slots = {}

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if params_dtype != torch.bfloat16:
            raise ValueError("MiniMax-M3 MXFP4 W4A16 requires --dtype bfloat16")
        if hidden_size % 32 or intermediate_size_per_partition % 32:
            raise ValueError("MiniMax-M3 MXFP4 TP shards must align to group32")
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            param = getattr(layer, name)
            self._loaded_slots[name] = set()
            param.weight_loader = self._strict_loader(
                layer,
                name,
                param.weight_loader,
            )

    def _strict_loader(self, layer, name, original):
        def load(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            allowed = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            if shard_id not in allowed:
                raise ValueError(f"{name}: invalid shard {shard_id!r}")
            if loaded_weight.ndim != 2:
                raise ValueError(f"{weight_name}: expected per-expert 2D tensor")
            if name.endswith("_scale"):
                if loaded_weight.dtype not in (torch.float8_e8m0fnu, torch.uint8):
                    raise ValueError(f"{weight_name}: expected E8M0 scale bytes")
                # copy_ from float8 to uint8 would convert numerical values,
                # corrupting exponent bytes (e.g. scale 1.0: byte 127, not 1).
                loaded_weight = loaded_weight.view(torch.uint8)
            elif loaded_weight.dtype != torch.uint8:
                raise ValueError(f"{weight_name}: expected packed uint8 E2M1")

            local_id = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local_id == -1:
                return False if return_success else None
            expected = list(param.shape[1:])
            shard_dim = 0 if shard_id in ("w1", "w3") else 1
            if name.startswith("w13_"):
                expected[0] //= 2
            expected[shard_dim] *= self.moe.moe_parallel_config.tp_size
            if tuple(loaded_weight.shape) != tuple(expected):
                raise ValueError(
                    f"{weight_name}: expected checkpoint shape {tuple(expected)}, "
                    f"got {tuple(loaded_weight.shape)}; refusing partial/padded copy"
                )
            success = original(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            )
            if success:
                self._loaded_slots[name].add((local_id, shard_id))
            return success if return_success else None

        return load

    def process_weights_after_loading(self, layer):
        for name, seen in self._loaded_slots.items():
            param = getattr(layer, name)
            shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            expected = {(e, s) for e in range(param.shape[0]) for s in shards}
            missing = expected - seen
            if missing:
                raise ValueError(
                    f"MiniMax-M3 MXFP4 incomplete {name}: "
                    f"{len(missing)} missing slots, examples={sorted(missing)[:8]}"
                )
        logger.info_once(
            "MM31_MXFP4: all local expert weights/scales loaded; "
            "E8M0 bytes preserved; MetaX MXFP4 W4A16 kernel selected."
        )
        super().process_weights_after_loading(layer)

    def get_fused_moe_quant_config(self, layer):
        if self.w13_precision_config is None or self.w2_precision_config is None:
            return None
        # Pass MiniMax's actual activation parameters rather than relying on
        # the inherited GPT-OSS defaults coincidentally matching this model.
        return make_mxfp4_moe_quant_config(
            mxfp4_backend=self.mxfp4_backend,
            w1_scale=self.w13_precision_config,
            w2_scale=self.w2_precision_config,
            gemm1_alpha=self.moe.swiglu_alpha,
            gemm1_beta=self.moe.swiglu_beta,
            swiglu_limit=self.moe.swiglu_limit,
            layer=layer,
        )
