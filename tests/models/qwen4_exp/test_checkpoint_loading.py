# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch
from transformers import Qwen4ExpConfig

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm_metax.models.qwen4_exp.metax.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm_metax.models.qwen4_exp.metax.model import Qwen4ExpForConditionalGeneration


@pytest.fixture
def single_rank_tp(tmp_path):
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=(tmp_path / "gloo-rendezvous").as_uri(),
        backend="gloo",
    )
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(backend="gloo")
            yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_hyperconnection_alignment_rows_are_zero_and_not_checkpoint_shards(single_rank_tp):
    hc = GatedResidual(HyperConnectionConfig(hidden_size=8, hc_lowrank=16))
    linear = hc.input_mix_weight_down_block_inject
    down = torch.ones((16, 32), dtype=torch.bfloat16)
    injection = torch.full((4, 32), 2, dtype=torch.bfloat16)

    linear.weight_loader(linear.weight, down, 0)
    assert linear.pop_missing_shards() == ["weight.1"]

    linear.weight_loader(linear.weight, down, 0)
    linear.weight_loader(linear.weight, injection, 1)
    assert linear.pop_missing_shards() == []
    expected = torch.cat((down, injection, torch.zeros((12, 32), dtype=down.dtype)))
    torch.testing.assert_close(linear.weight, expected, atol=0, rtol=0)


@pytest.fixture
def model_quant_config():
    return CompressedTensorsConfig(
        target_scheme_map={}, ignore=[], quant_format="int-quantized"
    )


@pytest.mark.parametrize("field", ["quantization_config", "compression_config"])
def test_explicit_vision_quantization_uses_vision_layer_rules(field, model_quant_config):
    ignored_layer = "visual.blocks.0.mlp.linear_fc1"
    config = Qwen4ExpConfig.from_dict(
        {
            "vision_config": {
                field: {
                    "quant_method": "compressed-tensors",
                    "format": "int-quantized",
                    "ignore": [f"model.{ignored_layer}"],
                    "config_groups": {
                        "vision": {
                            "targets": ["Linear"],
                            "weights": {
                                "num_bits": 8,
                                "strategy": "channel",
                                "type": "int",
                            },
                            "input_activations": {
                                "num_bits": 8,
                                "strategy": "token",
                                "type": "int",
                                "dynamic": True,
                            },
                        }
                    },
                }
            }
        }
    )
    quant_config = Qwen4ExpForConditionalGeneration._get_vision_quant_config(
        config.vision_config, model_quant_config
    )

    assert isinstance(quant_config, CompressedTensorsConfig)
    assert quant_config is not model_quant_config
    layer = torch.nn.Linear(2, 2)
    assert quant_config.get_scheme_dict(layer, ignored_layer) is None
    assert quant_config.get_scheme_dict(layer, "visual.blocks.0.mlp.linear_fc2") is not None
    assert model_quant_config.ignore == []


def test_missing_vision_quantization_uses_model_config(model_quant_config):
    vision = Qwen4ExpConfig().vision_config
    assert Qwen4ExpForConditionalGeneration._get_vision_quant_config(
        vision, model_quant_config
    ) is model_quant_config


def test_explicit_null_vision_quantization_takes_priority(model_quant_config):
    vision = Qwen4ExpConfig.from_dict(
        {"vision_config": {"quantization_config": None, "compression_config": {}}}
    ).vision_config
    assert Qwen4ExpForConditionalGeneration._get_vision_quant_config(
        vision, model_quant_config
    ) is None
