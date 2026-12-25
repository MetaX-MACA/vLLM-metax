# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for W4A8/W8A8 pairing and _pending hygiene in packed_moe_adapter."""

import importlib
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.fused_moe.runner import moe_runner as upstream
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm_metax.model_executor.layers.fused_moe import source_packed_dispatch as packed
from vllm_metax.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
    BatchedDeepGemmExperts,
)
from vllm_metax.patch.utils import PATCH_MARKER

try:
    from vllm_metax.model_executor.layers.fused_moe.experts.batched_w4a8_deep_gemm_moe import (
        BatchedW4A8DeepGemmExperts,
    )
except ModuleNotFoundError as exc:
    if exc.name == "deep_gemm":
        pytest.skip(
            "deep_gemm is required for packed_moe_adapter tests",
            allow_module_level=True,
        )
    raise

_ADAPTER_MOD = "vllm_metax.patch.enhancement.performance.packed_moe_adapter"


def _restore_patches(adapter_mod):
    """Restore every class attribute patched by packed_moe_adapter."""
    for fn in (adapter_mod.forward, adapter_mod._encode_layer_name):
        for full_name, original in getattr(fn, PATCH_MARKER, {}).items():
            mod_name, cls_name, attr_name = full_name.rsplit(".", 2)
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, cls_name):
                setattr(getattr(mod, cls_name), attr_name, original)
    for path in adapter_mod.DECODER_LAYERS:
        mod_name, cls_name = path.split(":")
        mod = sys.modules.get(mod_name)
        if mod is None or not hasattr(mod, cls_name):
            continue
        cls = getattr(mod, cls_name)
        init_fn = cls.__init__
        originals = getattr(init_fn, PATCH_MARKER, None)
        if originals:
            full_name = f"{mod_name}.{cls_name}.__init__"
            if full_name in originals:
                cls.__init__ = originals[full_name]


@pytest.fixture(scope="module")
def _loaded_adapter():
    saved_env = {
        key: os.environ.get(key)
        for key in ("VLLM_METAX_MASKED_INT8_MOE", "VLLM_METAX_SOURCE_PACKED_MOE")
    }
    os.environ["VLLM_METAX_MASKED_INT8_MOE"] = "1"
    os.environ["VLLM_METAX_SOURCE_PACKED_MOE"] = "1"
    already_loaded = _ADAPTER_MOD in sys.modules
    saved_orig_fwd = packed.original_runner_forward
    mod = (
        sys.modules[_ADAPTER_MOD]
        if already_loaded
        else importlib.import_module(_ADAPTER_MOD)
    )
    try:
        yield mod
    finally:
        if not already_loaded:
            _restore_patches(mod)
            packed.original_runner_forward = saved_orig_fwd
            sys.modules.pop(_ADAPTER_MOD, None)
            parent = sys.modules.get(_ADAPTER_MOD.rsplit(".", 1)[0])
            if parent is not None and hasattr(parent, "packed_moe_adapter"):
                delattr(parent, "packed_moe_adapter")
        for key, prev in saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


@pytest.fixture
def adapter(_loaded_adapter, monkeypatch):
    monkeypatch.setenv("VLLM_METAX_MASKED_INT8_MOE", "1")
    monkeypatch.setenv("VLLM_METAX_SOURCE_PACKED_MOE", "1")
    saved_pending = list(_loaded_adapter._pending)
    _loaded_adapter._pending.clear()
    try:
        yield _loaded_adapter
    finally:
        _loaded_adapter._pending.clear()
        _loaded_adapter._pending.extend(saved_pending)


class _DummyRunner(upstream.MoERunner):
    def __init__(self, quant_method, layer_name: str = "model.layers.0.mlp.experts"):
        nn.Module.__init__(self)
        self.routed_experts = SimpleNamespace(quant_method=quant_method)
        self.layer_name = layer_name

    @property
    def _quant_method(self):
        return self.routed_experts.quant_method


class _DummyMoEBlock(nn.Module):
    def __init__(self, runner: upstream.MoERunner):
        super().__init__()
        self.experts = runner


class _DummyNorm(RMSNorm):
    def __init__(self, hidden_size: int = 64, eps: float = 1e-6):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.variance_epsilon = eps
        self.direct_calls = 0

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        self.direct_calls += 1
        if residual is None:
            return x
        return x, residual


class _ResidualDecoderLayer(nn.Module):
    def __init__(self, runner: upstream.MoERunner, hidden_size: int = 64):
        super().__init__()
        self.post_attention_layernorm = _DummyNorm(hidden_size)
        self.mlp = _DummyMoEBlock(runner)


class _NoResidualDecoderLayer(nn.Module):
    """DeepSeek-V4 style layer: ffn_norm with no post_attention_layernorm."""

    def __init__(self, runner: upstream.MoERunner, hidden_size: int = 64):
        super().__init__()
        self.ffn_norm = _DummyNorm(hidden_size)
        self.ffn = _DummyMoEBlock(runner)


def _dummy_vllm_config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_dbo=False),
        lora_config=None,
    )


def _install_fake_packed_ops(monkeypatch):
    counts = {"norm_pack": 0, "norm_pack_nores": 0, "w4a8_pack": 0, "packed_moe": 0}

    def norm_pack(x, residual, weight, eps, width):
        counts["norm_pack"] += 1
        return x.new_zeros((x.shape[0], width)), x

    def norm_pack_nores(x, weight, eps, width):
        counts["norm_pack_nores"] += 1
        return x.new_zeros((x.shape[0], width)), x

    def w4a8_source_pack(x):
        counts["w4a8_pack"] += 1
        return x.new_zeros((x.shape[0], 256))

    def packed_moe(hidden, carrier, router_logits, input_ids, shared_input, layer_name):
        counts["packed_moe"] += 1
        return hidden

    monkeypatch.setattr(torch.ops.vllm, "metax_norm_pack", norm_pack, raising=False)
    monkeypatch.setattr(
        torch.ops.vllm, "metax_norm_pack_nores", norm_pack_nores, raising=False
    )
    monkeypatch.setattr(
        torch.ops.vllm, "metax_w4a8_source_pack", w4a8_source_pack, raising=False
    )
    monkeypatch.setattr(torch.ops.vllm, "metax_packed_moe", packed_moe, raising=False)
    return counts


@pytest.mark.parametrize("no_residual", [False, True])
def test_w4a8_init_skips_norm_hijack_and_avoids_pending_leak(
    adapter, monkeypatch, no_residual
):
    """W4A8 quant_method has moe_kernel=None at __init__ time; pairing must skip it."""
    assert upstream.MoERunner.forward is adapter.forward
    counts = _install_fake_packed_ops(monkeypatch)
    monkeypatch.setattr(adapter, "get_current_vllm_config", _dummy_vllm_config)

    # At decoder __init__ time, CompressedTensorsW4A8Int4MoEMethod has set
    # experts_cls=BatchedW4A8DeepGemmExperts while moe_kernel is still None.
    quant_method = SimpleNamespace(
        moe_kernel=None, experts_cls=BatchedW4A8DeepGemmExperts
    )
    runner = _DummyRunner(quant_method)
    layer = (
        _NoResidualDecoderLayer(runner)
        if no_residual
        else _ResidualDecoderLayer(runner)
    )
    norm = layer.ffn_norm if no_residual else layer.post_attention_layernorm
    orig_norm_forward = norm.forward

    adapter._pair_layer(layer)

    assert norm.forward == orig_norm_forward
    assert not getattr(layer, "_metax_source_packed_norm", False)

    # Simulate process_weights_after_loading() creating the W4A8 modular kernel.
    quant_method.moe_kernel = SimpleNamespace(
        fused_experts=object.__new__(BatchedW4A8DeepGemmExperts)
    )

    x = torch.randn(8, 64, dtype=torch.bfloat16)
    residual = torch.randn(8, 64, dtype=torch.bfloat16)
    router_logits = torch.randn(8, 4, dtype=torch.bfloat16)

    for _ in range(5):
        if no_residual:
            normed = norm.forward(x)
        else:
            normed, _ = norm.forward(x, residual)
        out = runner.forward(normed, router_logits)
        assert out.shape == x.shape

    assert len(adapter._pending) == 0
    assert norm.direct_calls == 5
    assert counts["norm_pack"] == 0
    assert counts["norm_pack_nores"] == 0
    assert counts["w4a8_pack"] == 5
    assert counts["packed_moe"] == 5


@pytest.mark.parametrize("no_residual", [False, True])
def test_w8a8_init_still_pairs_norm_and_consumes_pending(
    adapter, monkeypatch, no_residual
):
    """W8A8 (BatchedDeepGemmExperts, parent of W4A8) must keep norm pairing."""
    assert upstream.MoERunner.forward is adapter.forward
    counts = _install_fake_packed_ops(monkeypatch)
    monkeypatch.setattr(adapter, "get_current_vllm_config", _dummy_vllm_config)

    quant_method = SimpleNamespace(moe_kernel=None, experts_cls=BatchedDeepGemmExperts)
    runner = _DummyRunner(quant_method)
    layer = (
        _NoResidualDecoderLayer(runner)
        if no_residual
        else _ResidualDecoderLayer(runner)
    )
    norm = layer.ffn_norm if no_residual else layer.post_attention_layernorm
    orig_norm_forward = norm.forward

    adapter._pair_layer(layer)

    assert norm.forward != orig_norm_forward
    assert getattr(layer, "_metax_source_packed_norm", False) is no_residual

    quant_method.moe_kernel = SimpleNamespace(
        fused_experts=object.__new__(BatchedDeepGemmExperts)
    )

    x = torch.randn(8, 64, dtype=torch.bfloat16)
    residual = torch.randn(8, 64, dtype=torch.bfloat16)
    router_logits = torch.randn(8, 4, dtype=torch.bfloat16)

    for _ in range(3):
        if no_residual:
            normed = norm.forward(x)
        else:
            normed, _ = norm.forward(x, residual)
        assert len(adapter._pending) == 1
        out = runner.forward(normed, router_logits)
        assert out.shape == x.shape
        assert len(adapter._pending) == 0

    assert counts["norm_pack_nores" if no_residual else "norm_pack"] == 3
    assert counts["w4a8_pack"] == 0
    assert counts["packed_moe"] == 3


def test_w4a8_forward_clears_stale_pending_entry_if_paired_before_kernel_swap(
    adapter, monkeypatch
):
    """Defense-in-depth: even if a custom quant method omitted experts_cls at __init__,
    MoERunner.forward's W4A8 branch must not leak any stale _pending entry."""
    _install_fake_packed_ops(monkeypatch)
    monkeypatch.setattr(adapter, "get_current_vllm_config", _dummy_vllm_config)

    quant_method = SimpleNamespace(moe_kernel=None)
    runner = _DummyRunner(quant_method)
    layer = _ResidualDecoderLayer(runner)
    adapter._pair_layer(layer)

    quant_method.moe_kernel = SimpleNamespace(
        fused_experts=object.__new__(BatchedW4A8DeepGemmExperts)
    )
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    residual = torch.randn(4, 64, dtype=torch.bfloat16)
    router_logits = torch.randn(4, 4, dtype=torch.bfloat16)

    for _ in range(3):
        normed, _ = layer.post_attention_layernorm.forward(x, residual)
        runner.forward(normed, router_logits)
        assert len(adapter._pending) == 0


def test_is_w4a8_runner_handles_subclasses_and_initialized_kernels(adapter):
    class _CustomW4A8Experts(BatchedW4A8DeepGemmExperts):
        pass

    assert adapter._is_w4a8_runner(
        SimpleNamespace(
            _quant_method=SimpleNamespace(
                moe_kernel=None, experts_cls=_CustomW4A8Experts
            )
        )
    )
    assert adapter._is_w4a8_runner(
        SimpleNamespace(
            _quant_method=SimpleNamespace(
                moe_kernel=SimpleNamespace(
                    fused_experts=object.__new__(_CustomW4A8Experts)
                ),
                experts_cls=None,
            )
        )
    )
    assert not adapter._is_w4a8_runner(
        SimpleNamespace(
            _quant_method=SimpleNamespace(
                moe_kernel=SimpleNamespace(),
                experts_cls=_CustomW4A8Experts,
            )
        )
    )
    assert not adapter._is_w4a8_runner(
        SimpleNamespace(
            _quant_method=SimpleNamespace(
                moe_kernel=None, experts_cls=BatchedDeepGemmExperts
            )
        )
    )
    assert not adapter._is_w4a8_runner(SimpleNamespace(_quant_method=None))
