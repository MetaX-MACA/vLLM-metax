# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy
from typing import TypeGuard

from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)


def is_dynamic_channelwise_int8_w8a8(
    quant_config: QuantizationConfig | None,
) -> TypeGuard[CompressedTensorsConfig]:
    """Identify GLM checkpoints with per-channel INT8 weights and dynamic activations."""
    if not isinstance(quant_config, CompressedTensorsConfig):
        return False
    scheme = quant_config.target_scheme_map.get("Linear")
    if not isinstance(scheme, dict):
        return False
    weight = scheme.get("weights")
    activation = scheme.get("input_activations")
    return (
        isinstance(weight, QuantizationArgs)
        and isinstance(activation, QuantizationArgs)
        and weight.type == QuantizationType.INT
        and weight.num_bits == 8
        and weight.strategy == QuantizationStrategy.CHANNEL
        and weight.symmetric
        and not weight.dynamic
        and activation.type == QuantizationType.INT
        and activation.num_bits == 8
        and activation.strategy == QuantizationStrategy.TOKEN
        and activation.symmetric
        and activation.dynamic
    )


def get_kda_quant_config(
    quant_config: QuantizationConfig | None, prefix: str
) -> CompressedTensorsConfig | None:
    if not is_dynamic_channelwise_int8_w8a8(quant_config):
        return None

    kda_quant_config = copy(quant_config)
    kda_quant_config.packed_modules_mapping = {
        **quant_config.packed_modules_mapping,
        "in_proj_qkvbfg_a": [
            "q_proj",
            "k_proj",
            "v_proj",
            "b_proj",
            "f_a_proj",
            "g_a_proj",
        ],
    }

    # GLM-5.3 exports used text-only paths in the multimodal ignore list.
    ignored = list(quant_config.ignore)
    legacy_prefix = prefix.removeprefix("language_model.")
    if legacy_prefix != prefix:
        ignored.extend(
            f"{prefix}{name[len(legacy_prefix) :]}"
            for name in quant_config.ignore
            if name.startswith(f"{legacy_prefix}.")
        )
    if f"{prefix}.fused_qkvbfg_a_proj" in ignored:
        ignored.append(f"{prefix}.in_proj_qkvbfg_a")
    kda_quant_config.ignore = ignored
    return kda_quant_config
