# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "architectures, expected",
    [
        (["Step5ForConditionalGeneration"], True),
        (["Step5ForCausalLM"], True),
        (["Step5MTP"], True),
        (["OtherModel", "Step5ForConditionalGeneration"], True),
        (["Step5ForConditionalGenerationOther"], False),
        (["Qwen3ForCausalLM"], False),
        ([], False),
        (None, False),
    ],
)
def test_step5_cache_gate(architectures, expected):
    from vllm_metax.models.step5 import is_step5_model

    config = SimpleNamespace(model_config=SimpleNamespace(architectures=architectures))
    assert is_step5_model(config) is expected


def test_fp8_setup_uses_backend_aware_converter(monkeypatch):
    from vllm_metax.registry.quant_config import fp8

    weights = tuple(object() for _ in range(4))
    prepare = Mock(return_value=weights)
    method = SimpleNamespace(
        experts_cls=SimpleNamespace(prepare_fp8_weights=prepare),
        fp8_backend=object(),
        weight_scale_name="weight_scale_inv",
        _init_moe_kernel=Mock(),
    )
    layer = SimpleNamespace()
    monkeypatch.setattr(fp8, "replace_parameter", setattr)
    fp8.Fp8MoEMethod._setup_kernel(method, layer, *weights, None, None)
    prepare.assert_called_once_with(layer, *weights, None, None)
    assert layer.w13_weight is weights[0]
    assert layer.w2_weight is weights[1]
    assert layer.w13_weight_scale_inv is weights[2]
    assert layer.w2_weight_scale_inv is weights[3]
    method._init_moe_kernel.assert_called_once_with(layer)
