# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_metax.patch.enhancement.performance import w8a8_lm_head as mod


class _FakeCUDAHidden(torch.Tensor):
    """CPU tensor subclass reporting is_cuda=True for hermetic unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_scaled_int8_quant(x: torch.Tensor):
    x_f = x.float()
    scale = (x_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0).to(
        torch.float32
    )
    q = torch.clamp(torch.round(x_f / scale), -128, 127).to(torch.int8)
    return q, scale, None


def _fake_cutlass_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out = (a.float() @ b.float()) * (scale_a * scale_b.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def _make_processor(head_dtype: torch.dtype | None = None) -> LogitsProcessor:
    proc = object.__new__(LogitsProcessor)
    proc.head_dtype = head_dtype
    return proc


@pytest.fixture(autouse=True)
def stub_kernels(monkeypatch):
    monkeypatch.setattr(mod, "_MIN_W8A8_VOCAB_SIZE", 64)
    monkeypatch.setattr(mod.ops, "scaled_int8_quant", _fake_scaled_int8_quant)
    monkeypatch.setattr(mod.mctlass_ops, "cutlass_scaled_mm", _fake_cutlass_scaled_mm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_patch_is_installed_on_logits_processor():
    assert LogitsProcessor._apply_head is mod._apply_head


@pytest.mark.parametrize("value", ["0", "true", "false"])
def test_disabled_env_delegates_to_original(monkeypatch, value):
    monkeypatch.setenv("VLLM_METAX_W8A8_LMHEAD", value)
    sentinel = object()
    monkeypatch.setattr(mod, "_original_apply_head", lambda *args: sentinel)
    proc = _make_processor()
    lm_head = SimpleNamespace(weight=torch.randn((64, 32), dtype=torch.bfloat16))
    hidden = _FakeCUDAHidden(torch.randn((2, 32), dtype=torch.bfloat16))
    assert proc._apply_head(lm_head, hidden, None) is sentinel
    assert not hasattr(lm_head, "_mx_w8_q_t")


def test_ineligible_shapes_and_dtypes_delegate_to_original(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_W8A8_LMHEAD", "1")
    sentinel = object()
    monkeypatch.setattr(mod, "_original_apply_head", lambda *args: sentinel)

    # Vocab below threshold.
    proc = _make_processor()
    small = SimpleNamespace(weight=torch.randn((32, 32), dtype=torch.bfloat16))
    hidden = _FakeCUDAHidden(torch.randn((2, 32), dtype=torch.bfloat16))
    assert proc._apply_head(small, hidden, None) is sentinel

    # Unaligned hidden dim.
    unaligned = SimpleNamespace(weight=torch.randn((64, 24), dtype=torch.bfloat16))
    hidden_24 = _FakeCUDAHidden(torch.randn((2, 24), dtype=torch.bfloat16))
    assert proc._apply_head(unaligned, hidden_24, None) is sentinel

    # Mismatched head_dtype.
    fp32_proc = _make_processor(head_dtype=torch.float32)
    valid = SimpleNamespace(weight=torch.randn((64, 32), dtype=torch.bfloat16))
    assert fp32_proc._apply_head(valid, hidden, None) is sentinel


def test_cuda_graph_capture_falls_back_when_uncached(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_W8A8_LMHEAD", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    sentinel = object()
    monkeypatch.setattr(mod, "_original_apply_head", lambda *args: sentinel)

    proc = _make_processor()
    lm_head = SimpleNamespace(weight=torch.randn((64, 32), dtype=torch.bfloat16))
    hidden = _FakeCUDAHidden(torch.randn((2, 32), dtype=torch.bfloat16))
    assert proc._apply_head(lm_head, hidden, None) is sentinel
    assert not hasattr(lm_head, "_mx_w8_q_t")


@pytest.mark.parametrize("with_bias", [False, True])
def test_w8a8_lm_head_matches_bf16_linear_and_refreshes_on_weight_update(
    monkeypatch, with_bias
):
    monkeypatch.setenv("VLLM_METAX_W8A8_LMHEAD", "1")
    torch.manual_seed(0)

    weight = torch.randn((128, 64), dtype=torch.bfloat16)
    bias = torch.randn((128,), dtype=torch.bfloat16) if with_bias else None
    lm_head = SimpleNamespace(weight=weight)
    hidden_raw = torch.randn((2, 3, 64), dtype=torch.bfloat16)
    hidden = _FakeCUDAHidden(hidden_raw)
    proc = _make_processor()

    out = proc._apply_head(lm_head, hidden, bias)
    ref = F.linear(hidden_raw, weight, bias)
    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.999

    cached_q_t = lm_head._mx_w8_q_t
    _ = proc._apply_head(lm_head, hidden, bias)
    assert lm_head._mx_w8_q_t is cached_q_t

    # In-place weight reload bumps _version and invalidates the INT8 cache.
    weight.mul_(0.5)
    out2 = proc._apply_head(lm_head, hidden, bias)
    ref2 = F.linear(hidden_raw, weight, bias)
    assert lm_head._mx_w8_q_t is not cached_q_t
    cos2 = F.cosine_similarity(out2.float().flatten(), ref2.float().flatten(), dim=0)
    assert cos2.item() > 0.999
