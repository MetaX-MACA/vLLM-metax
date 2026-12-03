# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm import ir
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm_metax.registry.custom_ops.layernorm import (
    MacaGemmaRMSNorm,
    _gemma_rmsnorm_wave64,
)

pytestmark = pytest.mark.requires_maca


class RecordGemmaKernel(TorchDispatchMode):
    def __init__(self):
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops._C_gemma_rmsnorm_wave64.gemma_rmsnorm.default:
            self.calls += 1
        return func(*args, **(kwargs or {}))


@pytest.fixture(autouse=True)
def enable_custom_ops():
    config = VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))
    with set_current_vllm_config(config):
        yield


@pytest.fixture
def c500(device):
    props = torch.cuda.get_device_properties(device)
    if "C500" not in props.name or props.warp_size != 64:
        pytest.skip("requires a MetaX C500 Wave64 device")
    assert _gemma_rmsnorm_wave64() is not None, "missing Wave64 Gemma RMSNorm extension"
    return device


@pytest.mark.parametrize("rows", [1024, 1025, 3072, 4096])
@pytest.mark.parametrize("with_residual", [False, True])
def test_gemma_wave64_eager_matches_native(c500, monkeypatch, rows, with_residual):
    monkeypatch.setenv("VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64", "1")
    rng = torch.Generator(device=c500).manual_seed(73)
    opts = {"device": c500, "dtype": torch.bfloat16, "generator": rng}
    x = torch.randn((rows, 5120), **opts) * 0.08
    residual = torch.randn(x.shape, **opts) * 0.2 if with_residual else None
    norm = MacaGemmaRMSNorm(5120, 1e-6).to(device=c500, dtype=x.dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(norm.weight.shape, **opts) * 0.05)
        w = norm.weight.float() + 1.0
        if residual is None:
            expected = ir.ops.rms_norm.impls["native"].impl_fn(x, w, 1e-6)
        else:
            expected = ir.ops.fused_add_rms_norm.impls["native"].impl_fn(
                x, residual, w, 1e-6
            )
        stream = torch.cuda.Stream(device=c500)
        stream.wait_stream(torch.cuda.current_stream(c500))
        with torch.cuda.stream(stream), RecordGemmaKernel() as probe:
            actual = norm.forward_oot(x, residual)
        stream.synchronize()
    assert probe.calls == 1
    a = (actual,) if residual is None else actual
    b = (expected,) if residual is None else expected
    for got, ref in zip(a, b, strict=True):
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("case", ["disabled", "short", "strided", "offset", "epsilon"])
def test_gemma_wave64_falls_back(c500, monkeypatch, case):
    monkeypatch.setenv(
        "VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64", "0" if case == "disabled" else "1"
    )
    opts = {"device": c500, "dtype": torch.bfloat16}
    rows = 512 if case == "short" else 1024
    x = torch.randn((rows, 5120), **opts)
    if case == "strided":
        x = torch.randn((5120, rows), **opts).T
    if case == "offset":
        x = torch.randn((rows * 5120 + 1,), **opts)[1:].view(rows, 5120)
    norm = MacaGemmaRMSNorm(5120, 1e-5 if case == "epsilon" else 1e-6).to(
        device=c500, dtype=x.dtype
    )
    with torch.no_grad():
        expected = norm.forward_cuda(x)
        with RecordGemmaKernel() as probe:
            actual = norm.forward_oot(x)
    assert probe.calls == 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
