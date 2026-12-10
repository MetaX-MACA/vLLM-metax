# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from torch.nn import Linear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

from vllm_metax.models.glm5next.common.model import Glm5NextForConditionalGeneration
from vllm_metax.models.glm5next.common.quantization import get_mtp_quant_config


def w8a8_config(ignore: list[str]) -> CompressedTensorsConfig:
    return CompressedTensorsConfig.from_config(
        {
            "format": "int-quantized",
            "config_groups": {
                "linear": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
            "ignore": ignore,
        }
    )


@pytest.mark.parametrize("excluded", [False, True])
def test_target_fused_mla_uses_checkpoint_shard_rules(excluded: bool):
    prefix = "language_model.model.layers.3.self_attn."
    ignore = (
        [prefix + n for n in ("q_a_proj", "kv_a_proj_with_mqa")] if excluded else []
    )
    config = w8a8_config(ignore)
    config.packed_modules_mapping = (
        Glm5NextForConditionalGeneration.packed_modules_mapping
    )

    scheme = config.get_scheme_dict(Linear(1, 1), prefix + "fused_qkv_a_proj")
    assert (scheme is None) == excluded


@pytest.mark.parametrize("namespace", ["model.language_model", "language_model.model"])
def test_mtp_remaps_only_draft_rules_without_mutating_target(namespace: str):
    prefix = namespace + ".layers.45.self_attn."
    ignore = [
        prefix + n for n in ("kv_b_proj", "q_a_proj", "kv_a_proj_with_mqa", "o_proj")
    ]
    ignore.append(namespace + ".layers.44.self_attn.kv_b_proj")
    ignore.append(r"re:.*\.skip_me")
    target = w8a8_config(ignore)
    target.target_scheme_map[prefix + "q_b_proj"] = dict(
        target.target_scheme_map["Linear"]
    )
    target.packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    draft = get_mtp_quant_config(target, "model", start_layer=45, num_layers=1)
    assert isinstance(draft, CompressedTensorsConfig)
    assert draft is not target
    module = Linear(1, 1)
    draft_prefix = "model.layers.45.self_attn."
    for name in ("kv_b_proj", "fused_qkv_a_proj", "o_proj"):
        assert draft.get_scheme_dict(module, draft_prefix + name) is None
    assert draft.get_scheme_dict(module, draft_prefix + "q_b_proj") is not None
    assert draft_prefix + "q_b_proj" in draft.target_scheme_map
    assert "model.layers.44.self_attn.kv_b_proj" not in draft.ignore
    assert r"re:.*\.skip_me" in draft.ignore
    assert target.ignore == ignore
    assert "fused_qkv_a_proj" not in target.packed_modules_mapping
    assert draft_prefix + "q_b_proj" not in target.target_scheme_map
