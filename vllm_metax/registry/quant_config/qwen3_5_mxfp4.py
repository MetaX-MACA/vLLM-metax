# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""Load Qwen group-32 MXFP4 routed experts alongside FP8 linears."""

from types import MethodType

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    make_mxfp4_moe_quant_config,
)
from vllm_metax.registry.quant_config.mxfp4 import Mxfp4MoEMethod


def uses_qwen35_mxfp4() -> bool:
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return False
    model_config = vllm_config.model_config
    text_config = model_config.hf_text_config
    architectures = getattr(model_config.hf_config, "architectures", None) or ()
    if (
        getattr(text_config, "model_type", None) != "qwen3_5_moe_text"
        and "Qwen3_5MoeForCausalLM" not in architectures
    ):
        return False
    expert_dtype = getattr(text_config, "expert_dtype", "fp8")
    if expert_dtype not in ("fp4", "fp8"):
        raise ValueError(f"Qwen expert_dtype must be fp4 or fp8, got {expert_dtype!r}")
    return expert_dtype == "fp4"


class Qwen35Mxfp4MoEMethod(Mxfp4MoEMethod):
    """Preserve packed checkpoint bytes and verify every local expert shard."""

    def __init__(self, moe):
        if moe.activation != MoEActivation.SILU:
            raise ValueError("Qwen MXFP4 requires gated SiLU")
        if moe.has_bias or moe.is_lora_enabled:
            raise ValueError("Qwen MXFP4 does not support expert bias or LoRA")
        if moe.in_dtype != torch.bfloat16:
            raise ValueError("Qwen MXFP4 requires bfloat16 activations")
        super().__init__(moe)
        self._loaded_slots: dict[str, set[tuple[int, str]]] = {}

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
            raise ValueError("Qwen MXFP4 requires --dtype bfloat16")
        hidden = self.moe.hidden_dim_unpadded
        local_intermediate = self.moe.intermediate_size_per_partition_unpadded
        intermediate = self.moe.intermediate_size
        assert hidden is not None and local_intermediate is not None
        if hidden % 32 or local_intermediate % 32 or intermediate % 32:
            raise ValueError("Qwen MXFP4 checkpoint shards must align to group 32")

        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        # vLLM allocates padded parameters. Validate the logical checkpoint shapes
        # and let its loader handle the transfer into the padded local shards.
        shapes = {
            "w13_weight": (intermediate, hidden // 2),
            "w13_weight_scale": (intermediate, hidden // 32),
            "w2_weight": (hidden, intermediate // 2),
            "w2_weight_scale": (hidden, intermediate // 32),
        }
        layer._qwen_mxfp4_weight_loaders = {}
        for name, shape in shapes.items():
            param = getattr(layer, name)
            self._loaded_slots[name] = set()
            layer._qwen_mxfp4_weight_loaders[name] = param.weight_loader
            param.weight_loader = self._strict_loader(layer, name, shape)

    def _strict_loader(self, layer, name: str, shape: tuple[int, int]):
        shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
        is_scale = name.endswith("_scale")

        def load(
            layer,
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            if shard_id not in shards:
                raise ValueError(f"{name}: invalid expert shard {shard_id!r}")
            local_id = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local_id == -1:
                return False if return_success else None

            if tuple(loaded_weight.shape) != shape:
                raise ValueError(
                    f"{weight_name}: expected checkpoint shape {shape}, "
                    f"got {tuple(loaded_weight.shape)}"
                )
            if is_scale:
                if loaded_weight.dtype not in (torch.float8_e8m0fnu, torch.uint8):
                    raise ValueError(f"{weight_name}: expected E8M0 scale bytes")
                loaded_weight = loaded_weight.view(torch.uint8)
            elif loaded_weight.dtype != torch.uint8:
                raise ValueError(f"{weight_name}: expected packed uint8 E2M1 weights")

            loaded = layer._qwen_mxfp4_weight_loaders[name](
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            )
            if loaded:
                self._loaded_slots[name].add((local_id, shard_id))
            return loaded if return_success else None

        # Keep the delegate on the layer and bind the replacement for weight reload.
        return MethodType(load, layer)

    def process_weights_after_loading(self, layer):
        for name, seen in self._loaded_slots.items():
            shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            missing = {
                (expert, shard)
                for expert in range(self.num_experts)
                for shard in shards
            } - seen
            if missing:
                raise ValueError(
                    f"Qwen MXFP4 incomplete {name}: "
                    f"{len(missing)} missing slots, examples={sorted(missing)[:8]}"
                )
        super().process_weights_after_loading(layer)
        for seen in self._loaded_slots.values():
            seen.clear()

    def get_fused_moe_quant_config(self, layer):
        if self.w13_precision_config is None or self.w2_precision_config is None:
            return None
        return make_mxfp4_moe_quant_config(
            mxfp4_backend=self.mxfp4_backend,
            w1_scale=self.w13_precision_config,
            w2_scale=self.w2_precision_config,
            layer=layer,
        )
