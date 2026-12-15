# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch
from safetensors.torch import save_file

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
from vllm_metax.models.qwen4_exp.metax.model import _vision_quant_config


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


@pytest.mark.parametrize("vision_layout", ["dense", "mixed", "absent"])
def test_resolve_vision_quantization_from_checkpoint(tmp_path, vision_layout):
    quant_config = CompressedTensorsConfig(
        target_scheme_map={}, ignore=[], quant_format="int-quantized"
    )
    tensors = {"model.language_model.proj.weight": torch.ones(4, dtype=torch.int8)}
    if vision_layout != "absent":
        tensors["model.visual.proj.weight"] = torch.ones(4, dtype=torch.bfloat16)
    if vision_layout == "mixed":
        tensors["model.visual.mlp.weight_packed"] = torch.ones(4, dtype=torch.int8)
    save_file(tensors, tmp_path / "model.safetensors")

    expected = None if vision_layout == "dense" else quant_config
    assert _vision_quant_config(quant_config, str(tmp_path)) is expected
