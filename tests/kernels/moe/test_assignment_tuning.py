# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from copy import copy
from itertools import pairwise

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

from vllm_metax import envs
from vllm_metax.model_executor.layers.fused_moe.assignment_tuning import (
    AssignmentTuner,
    active_tuner,
    candidate_sizes,
    make_layout,
    mask_padding,
    outputs_match,
    prefer_direct,
    sample_layers,
)
from vllm_metax.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts


def test_opt_in(monkeypatch):
    key = "VLLM_METAX_ENABLE_MOE_ASSIGNMENT_TUNING"
    monkeypatch.delenv(key, raising=False)
    assert not envs.environment_variables[key]()
    monkeypatch.setenv(key, "1")
    assert envs.environment_variables[key]()


@pytest.mark.parametrize(
    "rows,experts,topk,expected",
    [
        (32, 256, 4, [1, 3, 4, 8, 16]),
        (32, 60, 8, [1, 3, 4]),
        (3, 64, 8, [1, 3]),
        (2, 4, 8, []),
        (8, 4, 0, []),
    ],
)
def test_candidate_sizes(rows, experts, topk, expected):
    assert candidate_sizes([0, 3, 1, 3, 4, 8, 16, 32], rows, experts, topk) == expected


@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 46, 128])
def test_layer_sampling(count):
    # IDs need not be monotonic. Reusing a layer should not consume two slots.
    order = [(i * 37) % 131 for i in range(count)]
    selected = sample_layers(order[:1] + order)
    positions = [i for i, layer in enumerate(order) if layer in selected]
    assert len(selected) == len(positions) == min(count, 8)
    if count <= 8:
        assert selected == set(order)
    else:
        assert positions[0] == 0 and positions[-1] == count - 1
        gaps = [b - a for a, b in pairwise(positions)]
        assert max(gaps) - min(gaps) <= 1


@pytest.mark.parametrize(
    "grouped,direct", [(102, 100), (1, 0), (float("inf"), 1), (1, float("nan"))]
)
def test_timing_margin(grouped, direct):
    assert not prefer_direct(grouped, direct)
    assert prefer_direct(103, 100)


def test_outputs_must_be_exact_and_finite():
    valid = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    assert outputs_match(valid, valid.clone())
    assert not outputs_match(valid, valid + 1)
    invalid = valid.fill_(float("inf"))
    assert not outputs_match(invalid, invalid.clone())


@pytest.mark.parametrize("block", [8, 16, 32, 64])
def test_layout_is_independent_of_expert_ids(block):
    ids = torch.tensor([[2, 0], [1, 2], [2, 1]], dtype=torch.int32)
    packed, count = make_layout(ids, block)
    ids.fill_(-1)
    assert packed.dtype == count.dtype == torch.int32
    assert count.tolist() == [6 * block]
    assert packed.view(6, block)[:, 0].tolist() == list(range(6))
    assert (packed.view(6, block)[:, 1:] == 6).all()


def test_nested_tuning_scope_restores_context():
    outer, inner = AssignmentTuner([1]), AssignmentTuner([3])
    with outer.activate():
        with pytest.raises(RuntimeError), inner.activate():
            assert active_tuner.get() is inner
            raise RuntimeError
        assert active_tuner.get() is outer
    assert active_tuner.get() is None
    outer.tune()
    assert not outer.selected and not outer.layouts


@pytest.mark.requires_maca
def test_mask_padding(device):
    ids = torch.tensor([[-1, 0, 2], [4, 3, 1]], dtype=torch.int32, device=device)
    scores = torch.ones_like(ids, dtype=torch.float32)
    valid, weights = mask_padding(ids, scores, 4)
    assert valid.tolist() == [[0, 0, 2], [0, 3, 1]]
    assert weights.tolist() == [[0, 1, 1], [0, 1, 1]]
    assert ids[0, 0].item() == -1 and scores[0, 0].item() == 1


@pytest.fixture
def workspace(device):
    init_workspace_manager(device)
    try:
        with set_current_vllm_config(VllmConfig()):
            yield
    finally:
        reset_workspace_manager()


@pytest.mark.requires_maca
@torch.inference_mode()
def test_direct_graph_reuses_layout_with_new_routes(device, workspace):
    dtype = torch.bfloat16
    m, k, e, h, n = 3, 2, 8, 128, 256
    activation = MoEActivation.SILU
    expert = TritonExperts(
        FusedMoEConfig(
            num_experts=e,
            num_local_experts=e,
            num_logical_experts=e,
            experts_per_token=k,
            hidden_dim=h,
            intermediate_size=n // 2,
            activation=activation,
            device=device,
            in_dtype=dtype,
            routing_method=RoutingMethodType.Unspecified,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        ),
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    x = torch.randn(m, h, device=device, dtype=dtype) / 10
    w1 = torch.randn(e, n, h, device=device, dtype=dtype) / 10
    w2 = torch.randn(e, h, n // 2, device=device, dtype=dtype) / 10
    ids = torch.tensor([[1, 2], [1, 3], [1, 4]], device=device, dtype=torch.int32)
    scores = torch.tensor([[0.75, 0.25]], device=device).repeat(m, 1)

    def run(layer=expert):
        a, b, out = expert.workspace_shapes(m, n, h, k, e, e, None, activation)
        output = x.new_empty(out)
        layer.apply(
            output,
            x,
            w1,
            w2,
            scores,
            ids,
            activation,
            e,
            None,
            None,
            None,
            x.new_empty(a),
            x.new_empty(b),
            None,
            False,
        )
        return output

    # Exercise layer discovery with shared weights and a missing decode layer.
    layers = [copy(expert) for _ in range(10)]
    incomplete = AssignmentTuner([m])
    with incomplete.activate():
        for layer in layers:
            run(layer)
        incomplete.begin_decode()
        for layer in layers[:-1]:
            run(layer)
    assert len(incomplete.samples) == 7
    incomplete.tune()
    assert not incomplete.selected and not incomplete.layouts

    tuner = AssignmentTuner([m])
    with tuner.activate():
        original = run()
        assert not tuner.samples and not tuner.routes
        tuner.begin_decode()
        run()
        run()
    assert len(tuner.samples) == 1
    tuner.tune()
    assert not tuner.samples and not tuner.routes and not tuner.trial

    # Exercise both layouts regardless of the local timing winner.
    with tuner.activate():
        tuner.trial = True
        assert torch.equal(run(), original)
        tuner.trial = False
        tuner.selected = {m}
        assert torch.equal(run(), original)
        assert not tuner.captured
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        assert tuner.captured == {m}
    ids.copy_(torch.tensor([[0, 2], [4, 6], [7, 1]], device=device, dtype=ids.dtype))
    reference = run()
    graph.replay()
    assert torch.equal(actual, reference)
    ids[-1].fill_(-1)
    graph.replay()
    assert torch.equal(actual[:-1], reference[:-1])
    assert torch.count_nonzero(actual[-1]) == 0
