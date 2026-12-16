# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

from vllm_metax.patch.enhancement.performance import pp_batch_balance


def test_transform_matches_target_v32_schedule_shape():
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


def test_balanced_schedule_compiles_for_target_schedule():
    schedule = pp_batch_balance._schedule_with_balance(
        pp_batch_balance._original_schedule
    )

    assert schedule.__name__ == "schedule"
    assert callable(schedule)


def test_state_defers_only_excess_decodes_and_never_starves():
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
    assert state.target == 2

    first, second, third = requests.values()
    assert not state.defer(first, 1, 4, set())
    state.record(first, 1, 4)
    assert not state.defer(second, 1, 4, {"0"})
    state.record(second, 1, 4)
    assert state.defer(third, 1, 4, {"0", "1"})

    state.deferred["2"] = state.pp_size
    assert not state.defer(third, 1, 4, {"0", "1"})


def test_balancing_is_scoped_to_synchronous_v2_pp_fcfs():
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
        use_v2_model_runner=True,
    )
    assert pp_batch_balance._supports_balancing(config)

    config.scheduler_config.async_scheduling = True
    assert not pp_batch_balance._supports_balancing(config)
