# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# mypy: disable-error-code="arg-type,attr-defined"
from threading import Lock
from types import SimpleNamespace

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)

from vllm_metax.distributed.kv_transfer.step5_mooncake.layout import pair_prefix_blocks
from vllm_metax.distributed.kv_transfer.step5_mooncake.worker import (
    PullReqMeta,
    Step5MooncakeConnectorWorker,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.connector import Step5NixlConnector
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import NixlConnectorMetadata
from vllm.v1.worker.gpu import model_runner as v2_model_runner
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_metax.distributed.kv_transfer.step5_nixl import CONNECTOR, MODULE
from vllm_metax.models.step5.pd_paged_tail import uses_step_mtp, validate_config
from vllm_metax.patch.models import step5_handoff


@pytest.mark.parametrize(
    "model_type", ["step5", "step5_vl", "step5_mtp", "step3p5_mtp"]
)
def test_step_mtp_on_v033(model_type):
    spec = SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type)
        ),
        use_step3p5_mtp=lambda: model_type == "step3p5_mtp",
    )
    assert uses_step_mtp(spec)
    spec.method = "eagle"
    assert not uses_step_mtp(spec)


def test_mooncake_pairs_committed_prefix_with_swa_nulls():
    assert pair_prefix_blocks([0, 21, 22, 23], [0, 91, 92, 93], 3) == (
        [21, 22],
        [91, 92],
    )
    with pytest.raises(ValueError, match="no producer page"):
        pair_prefix_blocks([0, 21], [90, 91], 2)
    with pytest.raises(ValueError, match="does not cover"):
        pair_prefix_blocks([21], [90, 91], 2)


def test_mooncake_failure_waits_for_all_peer_tasks():
    worker = SimpleNamespace(_finished_recv_lock=Lock(), _failed_recving_reqs=set())
    req = PullReqMeta(
        "decode", "transfer", [[4]], "prefill", "addr", pull_tasks_count=2
    )
    Step5MooncakeConnectorWorker._complete_pull_task(worker, req, failed=True)
    assert not worker._failed_recving_reqs
    Step5MooncakeConnectorWorker._complete_pull_task(worker, req, failed=False)
    assert worker._failed_recving_reqs == {"decode"}


def test_nixl_handoff_sees_only_successful_receives():
    results = KVConnectorTransferResults(
        finished_recving={"ready", "failed"}, failed_recving={"failed"}
    )
    notifications = []
    connector = SimpleNamespace(
        connector_worker=SimpleNamespace(get_transfer_results=lambda: results),
        _state_handoff=SimpleNamespace(
            finished=lambda *args: notifications.append(args)
        ),
    )
    assert Step5NixlConnector.get_transfer_results(connector, {"retired"}) is results
    assert notifications == [({"ready"}, {"retired", "failed"})]


def test_runner_restores_after_metadata_binding(monkeypatch):
    assert GPUModelRunner.execute_model is step5_handoff.execute_model
    assert ActiveKVConnector.pre_forward is step5_handoff.pre_forward
    assert (
        v2_model_runner.dispatch_cg_and_sync_dp is step5_handoff.dispatch_cg_and_sync_dp
    )

    calls = []
    handoff = SimpleNamespace(waiting={"resumed": 128}, producer=False)
    connector = SimpleNamespace(
        _state_handoff=handoff,
        reset_model_request_state=lambda retired: calls.append(("reset", retired)),
        handle_preemptions=lambda metadata: None,
    )

    def bind_metadata(metadata):
        connector._connector_metadata = metadata
        calls.append(("bound", metadata))

    def restore(requests, indices, computed, *, all_batch_indices):
        assert connector._connector_metadata == "current"
        assert requests["other"].block_ids == ([11, 27, 35],)
        calls.append(("restore", indices, computed, all_batch_indices))
        handoff.waiting.clear()

    connector.bind_connector_metadata = bind_metadata
    connector.before_model_forward = restore
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.kv_connector = connector
    active._disabled = False
    active._start_load_kv = lambda: calls.append(("load",))
    runner = SimpleNamespace(
        kv_connector=active,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
            )
        ),
        req_states=SimpleNamespace(
            req_id_to_index={"resumed": 0, "other": 1},
            num_computed_tokens_np=[128, 19],
        ),
    )
    monkeypatch.setattr(step5_handoff, "connector_owns_paged_tail", lambda config: True)
    monkeypatch.setattr(step5_handoff, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(step5_handoff, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        step5_handoff,
        "_dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: calls.append(("eager", kwargs["need_eager"])),
    )

    def execute(self, scheduler_output, *args, **kwargs):
        step5_handoff.dispatch_cg_and_sync_dp(need_eager=False)
        if not scheduler_output.num_scheduled_tokens:
            active.pre_forward(scheduler_output)
            return
        active.pre_forward(
            scheduler_output,
            SimpleNamespace(
                req_ids=list(scheduler_output.num_scheduled_tokens),
                idx_mapping=None,
                num_tokens=sum(scheduler_output.num_scheduled_tokens.values()),
            ),
        )
        calls.append(("model",))

    monkeypatch.setattr(step5_handoff, "_execute_model", execute)

    other_blocks = ([11, 27],)
    for scheduled, new, cached, delta, metadata in (
        ({}, [SimpleNamespace(req_id="other", block_ids=other_blocks)], [], [], "init"),
        (
            {"other": 1, "resumed": 1},
            [SimpleNamespace(req_id="resumed", block_ids=([56, 81],))],
            ["other"],
            [([35],)],
            "current",
        ),
        ({}, [], [], [], "idle"),
        ({"other": 1}, [], ["other"], [None], "current"),
        ({"other": 1}, [], ["other"], [None], "current"),
    ):
        step5_handoff.execute_model(
            runner,
            SimpleNamespace(
                finished_req_ids={"done"},
                preempted_req_ids={"evicted"},
                num_scheduled_tokens=scheduled,
                scheduled_new_reqs=new,
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=cached, new_block_ids=delta, resumed_req_ids=set()
                ),
                kv_connector_metadata=metadata,
                has_sync_kv_loads=bool(scheduled),
            ),
        )
    assert [event for event in calls if event[0] == "eager"] == [
        ("eager", False),
        ("eager", True),
        ("eager", False),
        ("eager", True),
        ("eager", False),
    ]
    assert calls[0] == ("reset", {"done", "evicted"})
    start = calls.index(("bound", "current"))
    assert calls[start : start + 4] == [
        ("bound", "current"),
        ("load",),
        ("restore", {"other": 0, "resumed": 1}, [19, 128], {"other": 0, "resumed": 1}),
        ("model",),
    ]
    assert other_blocks == ([11, 27],)
    assert calls.count(("model",)) == 3
    assert step5_handoff._handoff_step.get() is None


def test_nixl_producer_reads_current_step_slot_leases():
    slot_maps = []
    handoff = SimpleNamespace(
        producer=True,
        update_producer_slots=lambda metadata: slot_maps.append(
            metadata.reqs_raw_tail_slot
        ),
        before_forward=lambda *args, **kwargs: None,
    )
    connector = SimpleNamespace(
        _state_handoff=handoff,
        handle_preemptions=lambda metadata: None,
    )
    connector.bind_connector_metadata = lambda meta: setattr(
        connector, "_connector_metadata", meta
    )
    connector.before_model_forward = lambda *args, **kwargs: (
        Step5NixlConnector.before_model_forward(connector, *args, **kwargs)
    )
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.kv_connector = connector
    active._disabled = False
    runner = SimpleNamespace(
        kv_connector=active,
        req_states=SimpleNamespace(
            req_id_to_index={"pd": 0}, num_computed_tokens_np=[0]
        ),
    )
    step = step5_handoff._handoff_step.set((runner, connector, False, False))
    try:
        for slot in (7, 9):
            metadata = NixlConnectorMetadata()
            metadata.reqs_raw_tail_slot = {"pd": slot}
            active.pre_forward(
                SimpleNamespace(
                    kv_connector_metadata=metadata,
                    has_sync_kv_loads=False,
                    num_scheduled_tokens={"pd": 1},
                ),
                SimpleNamespace(req_ids=["pd"], idx_mapping=None, num_tokens=1),
            )
    finally:
        step5_handoff._handoff_step.reset(step)
    assert slot_maps == [{"pd": 7}, {"pd": 9}]


def test_runner_skips_the_handoff_while_the_connector_is_disabled(monkeypatch):
    # 0.33 disables the connector around profiling, cudagraph capture and the
    # kernel warmup batch; the handoff must not call into it there.
    calls = []
    handoff = SimpleNamespace(waiting={"resumed": 128})
    connector = SimpleNamespace(
        _state_handoff=handoff,
        reset_model_request_state=lambda retired: calls.append(("reset", retired)),
        before_model_forward=lambda *args, **kwargs: calls.append(("restore",)),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
            )
        ),
        kv_connector=SimpleNamespace(_disabled=True),
    )
    monkeypatch.setattr(step5_handoff, "connector_owns_paged_tail", lambda config: True)
    monkeypatch.setattr(step5_handoff, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(step5_handoff, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        step5_handoff,
        "_execute_model",
        lambda self, scheduler_output, *args, **kwargs: calls.append(("model",)),
    )
    step5_handoff.execute_model(
        runner,
        SimpleNamespace(
            finished_req_ids={"done"},
            preempted_req_ids=None,
            num_scheduled_tokens={"resumed": 1},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["resumed"], get_block_ids=lambda req_id: [[1]]
            ),
        ),
    )
    assert calls == [("model",)]
    assert not hasattr(runner, "_step5_handoff_batch")


def test_pd_accepts_step5_mtp_without_legacy_method():
    spec = SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="step5")
        ),
        num_speculative_tokens=3,
        uses_dynamic_speculative_decoding=lambda: False,
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=CONNECTOR,
            kv_connector_module_path=MODULE,
            kv_connector_extra_config={
                "step5_dsa_paged_tail": True,
                "step5_async": True,
            },
            kv_role="kv_consumer",
            kv_buffer_device="cuda",
            kv_load_failure_policy="fail",
            enable_permute_local_kv=False,
        ),
        speculative_config=spec,
        scheduler_config=SimpleNamespace(async_scheduling=True),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=False),
        use_v2_model_runner=False,
    )
    validate_config(config)
    spec.num_speculative_tokens = 4
    with pytest.raises(NotImplementedError, match="fixed K=1..3"):
        validate_config(config)


def test_handoff_block_table_replaces_cached_resume_after_preemption():
    runner = SimpleNamespace(
        _step5_handoff_requests={"resumed": SimpleNamespace(block_ids=([1, 2],))}
    )
    resume = ([0, 19, 24],)
    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["resumed"],
            resumed_req_ids={"resumed"},
            new_block_ids=[resume],
        ),
    )
    step5_handoff._update_request_block_tables(runner, output, {"resumed"})
    assert runner._step5_handoff_requests["resumed"].block_ids == resume
    assert runner._step5_handoff_requests["resumed"].block_ids[0] is not resume[0]
