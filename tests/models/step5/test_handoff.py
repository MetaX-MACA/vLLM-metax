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
from vllm_metax.patch.enhancement.MRV2 import graph_eager_sync
from vllm_metax.patch.models import step5_handoff


@pytest.mark.parametrize(
    "model_type", ["step5", "step5_vl", "step5_mtp", "step3p5_mtp"]
)
def test_step_mtp_on_v035(model_type):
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


@pytest.mark.parametrize("fake", [False, True])
def test_runner_restores_after_metadata_binding(monkeypatch, fake):
    assert GPUModelRunner.execute_model is step5_handoff.execute_model
    assert ActiveKVConnector.pre_forward is step5_handoff.pre_forward
    assert (
        v2_model_runner.dispatch_cg_and_sync_dp
        is graph_eager_sync._dispatch_cg_and_sync_dp_patched
    )

    calls = []
    handoff = SimpleNamespace(waiting={"resumed": 128}, producer=False)
    connector = SimpleNamespace(
        _state_handoff=handoff,
        reset_model_request_state=lambda retired: calls.append(("reset", retired)),
        handle_preemptions=lambda metadata: None,
    )

    if fake:
        del connector._state_handoff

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
            model_config=SimpleNamespace(architectures=["Step5ForCausalLM"]),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
            ),
        ),
        req_states=SimpleNamespace(
            req_id_to_index={"resumed": 0, "other": 1},
            num_computed_tokens_np=[128, 19],
        ),
    )
    if fake:
        runner.vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector="Step5DecodeBenchConnector",
            kv_connector_module_path="vllm_metax.models.step5.fake_prefill",
        )
    monkeypatch.setattr(
        step5_handoff, "connector_owns_paged_tail", lambda config: not fake
    )
    monkeypatch.setattr(step5_handoff, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(step5_handoff, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(
        graph_eager_sync,
        "_dispatch_original",
        lambda *args, **kwargs: calls.append(("eager", kwargs["need_eager"])),
    )

    def execute(self, scheduler_output, *args, **kwargs):
        v2_model_runner.dispatch_cg_and_sync_dp(need_eager=False)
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
                    req_ids=cached, new_block_ids=delta
                ),
                kv_connector_metadata=metadata,
                has_pending_kv_transfers=bool(scheduled),
                has_sync_kv_loads=bool(scheduled),
            ),
        )
    assert [event for event in calls if event[0] == "eager"] == [
        ("eager", False),
        ("eager", not fake),
        ("eager", False),
        ("eager", not fake),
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
    assert not graph_eager_sync.force_eager_dispatch.get()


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
                    has_pending_kv_transfers=False,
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
            model_config=SimpleNamespace(architectures=["Step5ForCausalLM"]),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True)
            ),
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


@pytest.mark.parametrize("interval", [0, None, 16])
def test_producer_prefix_cache_needs_dense_retention(interval):
    from vllm_metax.models.step5.config import configure_step5

    config = SimpleNamespace(
        additional_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_connector=CONNECTOR,
            kv_connector_module_path=MODULE,
            kv_connector_extra_config={
                "step5_dsa_paged_tail": True,
                "step5_region_replay": True,
            },
            kv_role="kv_producer",
            kv_buffer_device="cuda",
            kv_load_failure_policy="fail",
            enable_permute_local_kv=False,
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(
            async_scheduling=False, max_num_batched_tokens=1024
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            block_size=16,
            prefix_cache_retention_interval=interval,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    configure_step5(config)
    if interval == 16:
        with pytest.raises(ValueError, match="dense prefix retention"):
            validate_config(config)
    else:
        assert config.cache_config.prefix_cache_retention_interval is None
        validate_config(config)

    config.cache_config.prefix_cache_retention_interval = 0
    config.kv_transfer_config.kv_role = "kv_consumer"
    configure_step5(config)
    assert config.cache_config.prefix_cache_retention_interval == 0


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
    )
    validate_config(config)
    spec.num_speculative_tokens = 4
    with pytest.raises(NotImplementedError, match="fixed K=1..3"):
        validate_config(config)


def test_handoff_block_table_replaces_new_request_after_preemption():
    runner = SimpleNamespace(
        _step5_handoff_requests={"resumed": SimpleNamespace(block_ids=([1, 2],))}
    )
    resume = ([0, 19, 24],)
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="resumed", block_ids=resume)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
    )
    step5_handoff._update_request_block_tables(runner, output, {"resumed"})
    assert runner._step5_handoff_requests["resumed"].block_ids == resume
    assert runner._step5_handoff_requests["resumed"].block_ids[0] is not resume[0]


def test_mooncake_producer_publishes_slots_before_async_load():
    from vllm_metax.distributed.kv_transfer.step5_mooncake.worker import (
        MooncakeConnectorMetadata,
        Step5MooncakeConnector,
    )
    from vllm_metax.distributed.kv_transfer.step5_mooncake.handoff import (
        MooncakePagedTailHandoff,
    )

    handoff = object.__new__(MooncakePagedTailHandoff)
    handoff.producer = True
    seen = []
    connector = SimpleNamespace(
        _connector_metadata=MooncakeConnectorMetadata(),
        connector_worker=SimpleNamespace(),
        _state_handoff=SimpleNamespace(
            producer=True,
            update_producer_slots=handoff.update_producer_slots,
            before_forward=lambda *a, **kw: seen.append(handoff._producer_slots),
        ),
    )
    for leases in ({"a": 0}, {"b": 0}, {}):
        connector._connector_metadata.reqs_raw_tail_slot = leases
        Step5MooncakeConnector.before_model_forward(connector, {}, {}, [])
    assert seen == [{"a": 0}, {"b": 0}, {}]


def test_mooncake_restore_keeps_logical_table_and_slot_zero():
    from vllm_metax.distributed.kv_transfer.step5_mooncake.handoff import (
        MooncakePagedTailHandoff,
    )

    handoff = object.__new__(MooncakePagedTailHandoff)
    handoff.producer = False
    handoff.region_replay = True
    handoff.tail_rows = 16
    handoff.waiting = {}
    handoff.waiting_meta = {}
    handoff.waiting_blocks = {}
    handoff._slot_leases = {}
    handoff._free_slots = [0]
    req = PullReqMeta(
        d_req_id="d",
        transfer_id="t",
        local_block_ids=[[2]],
        remote_engine_id="p",
        remote_bootstrap_addr="unused",
        step5_resume_tokens=871,
        step5_transfer_tokens=871,
        step5_block_ids=((1, 2),),
        raw_tail_slot=0,
    )
    handoff.start_load(SimpleNamespace(reqs_to_recv={"p": {"d": req}}))
    assert handoff.waiting_blocks["d"] == ((1, 2),)
    assert handoff.waiting_meta["d"].raw_tail_local_slot == 0
    req.cancel = True
    handoff.accept_receive("cancelled", req)
    assert "cancelled" not in handoff.waiting


def test_mooncake_raw_tail_uses_slot_offsets_and_validates_layout():
    worker = SimpleNamespace(_raw_tail_pools=[("layer", 100, 3, 64)])
    peer = SimpleNamespace(
        req_raw_tail_slots={"d": (0, 1)},
        raw_tail_slot_regions=(("layer", 500, 2, 64),),
    )
    src: list[int] = []
    dst: list[int] = []
    sizes: list[int] = []
    append = Step5MooncakeConnectorWorker._append_raw_tail_transfers
    append(worker, peer, "d", src, dst, sizes)
    assert (src, dst, sizes) == ([164], [500], [64])
    peer.req_raw_tail_slots["d"] = (-1, -1)
    append(worker, peer, "d", src, dst, sizes)
    assert sizes == [64]
    peer.req_raw_tail_slots["d"] = (2, 1)
    with pytest.raises(ValueError, match="exceeds"):
        append(worker, peer, "d", src, dst, sizes)


def test_mooncake_registers_producer_handoff(monkeypatch):
    from vllm_metax.distributed.kv_transfer.step5_mooncake.worker import (
        Step5MooncakeConnector,
    )
    from vllm_metax.models.step5 import pd_paged_tail

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer",
            kv_connector_extra_config={"step5_dsa_paged_tail": True},
        )
    )
    marker = object()
    monkeypatch.setattr(pd_paged_tail, "create_handoff", lambda *args: marker)
    connector = SimpleNamespace(
        _metax_vllm_config=config,
        _metax_kv_cache_config=None,
        _state_handoff=None,
        connector_worker=SimpleNamespace(register_kv_caches=lambda caches: None),
    )
    Step5MooncakeConnector.register_kv_caches(connector, {})
    assert connector._state_handoff is marker
