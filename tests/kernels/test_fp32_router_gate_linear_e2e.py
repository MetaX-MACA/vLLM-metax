# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Direct GateLinear coverage: FP64 accuracy and CUDA-graph latency versus BLAS.

Run with ``pytest -s -q tests/kernels/test_fp32_router_gate_linear_e2e.py``.
Each printed row is one real GateLinear instance with its patch flag toggled;
no model weights, vLLM server, or other GPU processes are required.
"""

from __future__ import annotations

import statistics

import pytest
import torch
import torch.nn.functional as F
from vllm.plugins import load_general_plugins

from vllm_metax.model_executor.layers.fused_moe.router.fp32_router_gemv import (
    MAX_IN_FEATURES,
    MAX_OUT_FEATURES,
)

load_general_plugins()

from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear  # noqa: E402
from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a MACA device"
)

# Cover both tuned shapes, several untuned router shapes, and the kernel bounds.
SHAPES = [(256, 3072), (128, 6144), (288, 4096), (256, 7168),
          (64, 2048), (32, 8192), (512, 5120)]


@pytest.fixture(autouse=True)
def single_rank_tp(monkeypatch):
    # Instantiate a real GateLinear without bringing up a vLLM server/group.
    for module in ("vllm.model_executor.layers.linear",
                   "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size",
                            lambda: 1)


def _logits(gate, x):
    result = gate(x)
    if isinstance(result, tuple):
        result, _ = result
    return result


def _graph_latency_us(gate, x):
    for _ in range(8):
        _logits(gate, x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):
            _logits(gate, x)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / (32 * 8))
    return statistics.median(samples)


def _make_gate(shape, *, params_dtype=torch.float32, out_dtype=torch.float32,
               bias=False, return_bias=True):
    n, k = shape
    gate = GateLinear(k, n, bias=bias, params_dtype=params_dtype,
                      out_dtype=out_dtype, return_bias=return_bias,
                      prefix="model.layers.0.mlp.gate").to("cuda")
    with torch.no_grad():
        gate.weight.copy_(torch.randn_like(gate.weight))
        if bias:
            gate.bias.zero_()
    return gate


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batch", [1, 4])
def test_real_gate_linear_fp32_numerics_and_latency(shape, dtype, batch):
    gate = _make_gate(shape)
    assert getattr(gate, patched._LAYER_FLAG)
    x = torch.randn((batch, shape[1]), device="cuda", dtype=dtype)
    expected = F.linear(x.cpu().double(), gate.weight.detach().cpu().double()).float()
    fast = _logits(gate, x)
    patched_us = _graph_latency_us(gate, x)
    setattr(gate, patched._LAYER_FLAG, False)
    baseline = _logits(gate, x)
    baseline_us = _graph_latency_us(gate, x)
    torch.testing.assert_close(fast, baseline,
                               rtol=2e-5 if batch == 1 else 0,
                               atol=4e-4 if batch == 1 else 0)
    topk = min(8, shape[0])
    assert torch.equal(fast.topk(topk).indices, baseline.topk(topk).indices)
    print(f"GATE {shape[1]}x{shape[0]} M={batch} dtype={dtype} "
          f"patched={patched_us:.2f}us baseline={baseline_us:.2f}us "
          f"speedup={baseline_us / patched_us:.2f}x "
          f"max_abs_vs_original={(fast - baseline).abs().max().item():.5g} "
          f"max_abs_vs_fp64={(fast.cpu() - expected).abs().max().item():.5g}",
          flush=True)


@pytest.mark.parametrize("return_bias", [True, False])
def test_real_gate_linear_return_contract(return_bias):
    gate = _make_gate((256, 3072), return_bias=return_bias)
    x = torch.randn((1, 3072), device="cuda", dtype=torch.bfloat16)
    output = gate(x)
    assert isinstance(output, tuple) is return_bias
    if return_bias:
        assert output[1] is None
    expected = F.linear(x.cpu().double(), gate.weight.detach().cpu().double()).float()
    torch.testing.assert_close(_logits(gate, x).cpu(), expected,
                               rtol=2e-5, atol=4e-4)


@pytest.mark.parametrize("shape,params_dtype,out_dtype,bias", [
    ((256, 3072), torch.bfloat16, torch.float32, False),
    ((256, 3072), torch.float32, torch.bfloat16, False),
    ((256, 3072), torch.float32, torch.float32, True),
    ((MAX_OUT_FEATURES + 1, 8), torch.float32, torch.float32, False),
    ((8, MAX_IN_FEATURES + 1), torch.float32, torch.float32, False),
])
def test_real_gate_linear_ineligible_matches_original(shape, params_dtype,
                                                       out_dtype, bias):
    gate = _make_gate(shape, params_dtype=params_dtype, out_dtype=out_dtype,
                      bias=bias)
    assert not getattr(gate, patched._LAYER_FLAG)
    x = torch.randn((1, shape[1]), device="cuda", dtype=params_dtype)
    actual = _logits(gate, x)
    expected = F.linear(x, gate.weight, gate.bias)
    if expected.dtype != out_dtype:
        expected = expected.to(out_dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
