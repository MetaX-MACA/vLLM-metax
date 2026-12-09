# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import asyncio
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest
from vllm.v1.engine.core_client import DPLBAsyncMPClient

from vllm_metax.patch.enhancement.performance import single_client_inflight_lb as lb


@pytest.fixture(autouse=True)
def enable_policy(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB", "1")


def make_client(counts=None, inflight=(0, 1), client_count=1):
    # Routing is model-free; bypass socket/process setup, not the patched method.
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = client_count
    client.core_engines = [b"a", b"b"]
    client.lb_engines = deepcopy(counts or [[0, 9, 0.0], [0, 1, 0.0]])
    client.engine_inflight = Counter(
        dict(zip(client.core_engines, inflight, strict=True))
    )
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.eng_start_index = 0
    return client


def request(rid="new", rank=None, resumable=False):
    return SimpleNamespace(
        request_id=rid,
        data_parallel_rank=rank,
        pooling_params=None,
        resumable=resumable,
    )


def test_installed_policy_reuses_slot_hidden_by_stale_snapshot():
    assert (
        DPLBAsyncMPClient.get_core_engine_for_request is lb.get_core_engine_for_request
    )
    original = make_client()
    assert lb._original_get_core_engine_for_request(original, request()) == b"b"
    client = make_client()
    assert client.get_core_engine_for_request(request()) == b"a"
    assert client.engine_inflight == Counter({b"a": 1, b"b": 1})
    assert client.reqs_in_flight == {"new": b"a"}
    assert client.lb_engines == [[1, 9, 0.0], [0, 1, 0.0]]
    assert client.eng_start_index == 1


@pytest.mark.parametrize(("value", "client_count"), [("0", 1), ("true", 1), ("1", 2)])
def test_disabled_and_multi_client_delegate(monkeypatch, value, client_count):
    monkeypatch.setenv("VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB", value)
    client = make_client(client_count=client_count)
    oracle = make_client(client_count=client_count)
    assert client.get_core_engine_for_request(request()) == (
        lb._original_get_core_engine_for_request(oracle, request())
    )
    assert client.__dict__ == oracle.__dict__


def test_kv_pressure_penalty_is_preserved():
    client = make_client([[1, 0, 1.0], [0, 1, 0.0]])
    assert client.get_core_engine_for_request(request()) == b"b"


def test_explicit_rank_preserves_bookkeeping_without_rotating():
    client = make_client()
    before = deepcopy(client.lb_engines)
    assert client.get_core_engine_for_request(request(rank=1)) == b"b"
    assert client.lb_engines == before
    assert client.eng_start_index == 0
    assert client.engine_inflight[b"b"] == 2


def test_pooling_affinity_bypasses_scoring(monkeypatch):
    monkeypatch.setattr(lb, "get_late_interaction_engine_index", lambda *_: 1)
    client = make_client()
    assert client.get_core_engine_for_request(request()) == b"b"
    assert client.eng_start_index == 0


def test_streaming_session_affinity_does_not_double_count():
    client = make_client()
    assert client.get_core_engine_for_request(request(resumable=True)) == b"a"
    assert "new" in client.streaming_reqs
    before = client.engine_inflight.copy()
    assert client.get_core_engine_for_request(request(rank=1)) == b"a"
    assert "new" not in client.streaming_reqs
    assert client.engine_inflight == before


def test_equal_scores_rotate_after_snapshot_rebind():
    client = make_client([[0, 0, 0.0], [0, 0, 0.0]], (0, 0))
    assert client.get_core_engine_for_request(request("first")) == b"a"
    client.lb_engines = [[0, 0, 0.0], [0, 0, 0.0]]
    assert client.get_core_engine_for_request(request("second")) == b"b"


def test_completed_request_frees_slot_before_snapshot_refresh():
    client = make_client([[0, 10, 0.0], [0, 1, 0.0]], (1, 1))
    client.reqs_in_flight["done"] = b"a"
    asyncio.run(
        DPLBAsyncMPClient.process_engine_outputs(
            client, SimpleNamespace(finished_requests=["done"])
        )
    )
    assert client.engine_inflight[b"a"] == 0
    assert client.get_core_engine_for_request(request()) == b"a"
