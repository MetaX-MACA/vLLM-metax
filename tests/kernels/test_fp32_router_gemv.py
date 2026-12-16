# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.plugins import load_general_plugins
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_metax.model_executor.layers.fused_moe.router import fp32_router_gemv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a MACA device"
)

# Shapes of the affected model families plus generic gates, to prove the fast
# path is not tied to a MiniMax whitelist.
SHAPES = [
    (256, 3072),  # MiniMax-M2 / M2.5 / M2.7
    (128, 6144),  # MiniMax-M3
    (256, 7168),  # DeepSeek V3/V4 style
    (288, 4096),  # Step-3.7 Flash
    (64, 2048),   # small expert count
    (32, 8192),   # at MAX_IN_FEATURES
]
COMPILE_SHAPES = SHAPES[:3]

# Eligibility depends on the MetaX platform, which the plugin entry point registers.
load_general_plugins()


def _gate(shape, *, weight_dtype=torch.float32, bias=None, out_dtype=torch.float32,
          quant_method=None, prefix="model.layers.0.mlp.gate", return_bias=True,
          skip_bias_add=False):
    if quant_method is None:
        quant_method = UnquantizedLinearMethod()
    return SimpleNamespace(
        weight=torch.randn(shape, device="cuda", dtype=weight_dtype),
        bias=bias,
        out_dtype=out_dtype,
        quant_method=quant_method,
        prefix=prefix,
        return_bias=return_bias,
        skip_bias_add=skip_bias_add,
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_router_gemv_matches_fp32_reference(shape, dtype):
    out_features, in_features = shape
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    weight64 = weight.cpu().double()
    top_k = min(8, out_features)
    for seed in range(16):
        torch.manual_seed(seed)
        x = torch.randn((1, in_features), device="cuda", dtype=dtype)
        expected = F.linear(x.cpu().double(), weight64).float()
        logits = fp32_router_gemv.fp32_router_gemm(x, weight)
        torch.testing.assert_close(logits.cpu(), expected, rtol=2e-5, atol=4e-4)
        assert torch.equal(
            logits.cpu().topk(top_k).indices, expected.topk(top_k).indices
        ), f"top-k changed for seed {seed}"


@pytest.mark.parametrize("shape", SHAPES)
def test_larger_batch_falls_back_to_matmul(shape):
    _, in_features = shape
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    x = torch.randn((4, in_features), device="cuda", dtype=torch.bfloat16)
    out = fp32_router_gemv.fp32_router_gemm(x, weight)
    torch.testing.assert_close(out, F.linear(x.float(), weight), rtol=0, atol=0)


@pytest.mark.parametrize("shape", SHAPES)
def test_router_gemv_replays_in_cuda_graph(shape):
    _, in_features = shape
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    x = torch.randn((1, in_features), device="cuda", dtype=torch.bfloat16)
    expected = F.linear(x.cpu().double(), weight.cpu().double()).float()
    for _ in range(8):
        fp32_router_gemv.fp32_router_gemm(x, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fp32_router_gemv.fp32_router_gemm(x, weight)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), expected, rtol=2e-5, atol=4e-4)


@pytest.mark.parametrize("shape", COMPILE_SHAPES)
def test_compiled_dispatch_keeps_fast_path(shape):
    """torch.compile must not freeze the runtime batch-size dispatch."""
    _, in_features = shape
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    fn = torch.compile(
        lambda x: fp32_router_gemv.fp32_router_gemm(x, weight),
        fullgraph=True,
        backend="inductor",
    )
    single = torch.randn((1, in_features), device="cuda", dtype=torch.bfloat16)
    batch = torch.randn((4, in_features), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        fn(single).cpu(),
        F.linear(single.cpu().double(), weight.cpu().double()).float(),
        rtol=2e-5,
        atol=4e-4,
    )
    torch.testing.assert_close(
        fn(batch), F.linear(batch.float(), weight), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "shape, expected",
    [
        ((256, 3072), True),
        ((288, 4096), True),
        ((32, 8192), True),
        ((fp32_router_gemv.MAX_OUT_FEATURES + 1, 8), False),
        ((8, fp32_router_gemv.MAX_IN_FEATURES + 1), False),
    ],
)
def test_single_token_supported_covers_any_gate_shape(shape, expected):
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    x = torch.randn((1, shape[1]), device="cuda", dtype=torch.bfloat16)
    assert fp32_router_gemv.single_token_supported(x, weight) is expected


@pytest.mark.parametrize(
    "mutate",
    [
        lambda w: w.to(torch.bfloat16),
        lambda w: w.t(),
        lambda w: w[:, ::2],
    ],
)
def test_single_token_supported_rejects_unexpected_weights(mutate):
    weight = mutate(torch.randn((256, 3072), device="cuda", dtype=torch.float32))
    x = torch.randn((1, 3072), device="cuda", dtype=torch.bfloat16)
    assert not fp32_router_gemv.single_token_supported(x, weight)


@pytest.mark.parametrize(
    "shape, tile_n",
    [((256, 3072), 2), ((128, 6144), 1), ((288, 4096), 2), ((1024, 1024), 4),
     ((4096, 1024), 8)],
)
def test_launch_config_is_bounded(shape, tile_n):
    weight = torch.randn(shape, device="cuda", dtype=torch.float32)
    cfg = fp32_router_gemv.launch_config(weight)
    assert cfg.tile_n == tile_n
    assert cfg.num_warps == 4
    assert cfg.block_k == 1 << (shape[1] - 1).bit_length()


def test_patch_installs_gate_hooks():
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    assert GateLinear.forward is patched.gate_linear_forward
    assert GateLinear.__init__ is patched.gate_linear_init


@pytest.mark.parametrize(
    "shape, prefix",
    [
        ((256, 3072), "model.layers.0.mlp.gate"),
        ((128, 6144), "model.layers.0.block_sparse_moe.gate"),
        ((288, 4096), "model.layers.0.moe.gate"),
        ((256, 7168), "model.layers.0.mlp.gate"),
    ],
)
def test_forward_uses_router_gemv_for_supported_gate(shape, prefix):
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched

    gate = _gate(shape, prefix=prefix)
    assert patched.layer_eligible(gate)
    setattr(gate, patched._LAYER_FLAG, True)
    x = torch.randn((1, shape[1]), device="cuda", dtype=torch.bfloat16)
    logits, bias = patched.gate_linear_forward(gate, x)
    assert bias is None
    expected = F.linear(x.cpu().double(), gate.weight.cpu().double()).float()
    torch.testing.assert_close(logits.cpu(), expected, rtol=2e-5, atol=4e-4)

    gate.return_bias = False
    assert isinstance(patched.gate_linear_forward(gate, x), torch.Tensor)


@pytest.mark.parametrize(
    "overrides",
    [
        {"weight_dtype": torch.bfloat16},
        {"bias": torch.zeros(256, device="cuda")},
        {"out_dtype": torch.bfloat16},
        {"quant_method": object()},
        {"skip_bias_add": True},
    ],
)
def test_unsupported_gate_falls_back_to_original(overrides, monkeypatch):
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched

    gate = _gate((256, 3072), **overrides)
    assert not patched.layer_eligible(gate)
    setattr(gate, patched._LAYER_FLAG, False)
    x = torch.randn((1, 3072), device="cuda", dtype=torch.bfloat16)

    sentinel = object()
    monkeypatch.setattr(
        patched, "_original_gate_linear_forward", lambda self, x: sentinel
    )
    assert patched.gate_linear_forward(gate, x) is sentinel


def test_out_of_bounds_gate_falls_back(monkeypatch):
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched

    gate = _gate((fp32_router_gemv.MAX_OUT_FEATURES + 1, 8))
    assert not patched.layer_eligible(gate)


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.gate",
        "model.layers.0.mlp.proj",       # gemma4 MoE router
        "model.layers.0.block.router",   # jamba / llama4 MoE router
        "model.layers.0.mlp.classifier", # longcat_flash MoE router
        "model.layers.0.ffn.layer",      # dbrx MoE router
    ],
)
def test_any_moe_router_name_is_eligible(prefix):
    """The fix must not depend on how a model names its MoE router."""
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched

    gate = _gate((256, 3072), prefix=prefix)
    assert patched.layer_eligible(gate)


def test_env_switch_disables_fast_path(monkeypatch):
    from vllm_metax.patch.enhancement.performance import fp32_router_gemv as patched

    gate = _gate((256, 3072))
    assert patched.layer_eligible(gate)
    monkeypatch.setattr(patched, "ENABLED", False)
    assert not patched.layer_eligible(gate)
