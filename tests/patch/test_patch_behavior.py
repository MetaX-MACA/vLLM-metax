# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import ast
import inspect
import sys
import textwrap
from types import SimpleNamespace

import pytest

from vllm_metax.patch.enhancement.performance import pp_batch_balance
from vllm_metax.patch.models.kimi_k3 import disable_gemm_rs_ar


def test_pp_balance_transforms_target_schedule():
    lines, _ = inspect.getsourcelines(pp_batch_balance._original_schedule)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    transformed = pp_batch_balance._transform_schedule(tree)
    calls = [
        node
        for node in ast.walk(transformed)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_metax_pp_balance"
    ]
    assert [node.func.attr for node in calls].count("defer") == 2
    assert [node.func.attr for node in calls].count("record") == 2


def test_pp_balance_compiles_for_target_schedule():
    schedule = pp_batch_balance._schedule_with_balance(
        pp_batch_balance._original_schedule
    )
    assert schedule.__name__ == "schedule"
    assert callable(schedule)


def test_pp_balance_defers_excess_decodes_without_starvation():
    state = pp_batch_balance._PPBatchBalance(pp_size=2)
    requests = {
        idx: SimpleNamespace(request_id=str(idx), num_prompt_tokens=4)
        for idx in range(3)
    }
    scheduler = SimpleNamespace(
        max_num_running_reqs=8,
        get_num_unfinished_requests=lambda: 4,
        requests=requests,
    )
    state.begin(scheduler)
    first, second, third = requests.values()
    assert not state.defer(first, 1, 4, set())
    state.record(first, 1, 4)
    assert not state.defer(second, 1, 4, {"0"})
    state.record(second, 1, 4)
    assert state.defer(third, 1, 4, {"0", "1"})


@pytest.mark.parametrize(
    ("section", "attribute", "value", "expected"),
    [
        (None, "speculative_config", None, True),
        ("parallel_config", "pipeline_parallel_size", 1, False),
        ("parallel_config", "data_parallel_size", 2, False),
        ("scheduler_config", "async_scheduling", True, False),
        ("scheduler_config", "policy", "priority", False),
        (None, "speculative_config", object(), False),
    ],
)
def test_pp_balance_scope(section, attribute, value, expected):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            data_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            policy="fcfs",
        ),
        speculative_config=None,
    )
    setattr(config if section is None else getattr(config, section), attribute, value)
    assert pp_batch_balance._supports_balancing(config) is expected


@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize(
    ("ar_enabled", "rs_enabled"),
    [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")],
)
def test_kimi_gemm_rs_ar_is_disabled_on_maca(
    monkeypatch, sequence_parallel, ar_enabled, rs_enabled
):
    from vllm.models.kimi_k3.nvidia import model

    monkeypatch.setenv("VLLM_KIMI_K3_GEMM_AR", ar_enabled)
    monkeypatch.setenv("VLLM_ENABLE_GEMM_RS", rs_enabled)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar",
        None,
    )
    assert model.maybe_init_gemm_rs_ar is disable_gemm_rs_ar._maybe_init_gemm_rs_ar
    assert (
        model.maybe_init_gemm_rs_ar(None, use_sequence_parallel=sequence_parallel)
        is False
    )


def test_kimi_patch_preserves_target_signature():
    from vllm.models.kimi_k3.nvidia import model

    assert list(inspect.signature(model.maybe_init_gemm_rs_ar).parameters) == [
        "vllm_config",
        "use_sequence_parallel",
    ]


def test_draft_overrides_remain_picklable_and_apply_metax_dictionary_inheritance():
    import pickle
    from transformers import PretrainedConfig
    from vllm.config.speculative import SpeculativeConfig

    override = SpeculativeConfig.compose_draft_hf_overrides(
        {"num_hidden_layers": 2, "rope_theta": 1000.0}, None
    )
    restored = pickle.loads(pickle.dumps(override))
    config = PretrainedConfig(
        architectures=["TestDraftModel"], num_hidden_layers=8, rope_theta=10000.0
    )
    result = restored(config)
    assert result.num_hidden_layers == 2
    assert result.rope_theta == 1000.0


def test_joyai_draft_override_preserves_dense_mtp_identity():
    from transformers import PretrainedConfig
    from vllm.config.speculative import SpeculativeConfig

    config = PretrainedConfig(
        model_type="joyai_llm_flash", architectures=["JoyAIDraftModel"]
    )
    result = SpeculativeConfig.hf_config_override(config, None)
    assert result.joyai_dense_mtp is True
    assert result.model_type == "deepseek_mtp"
