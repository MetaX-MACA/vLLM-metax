# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for Qwen4Exp MetaX C500 BF16 QSA sparse attention dispatch."""

from __future__ import annotations

import pytest
import torch

from vllm_metax.models.qwen4_exp.metax.ops import qsa as qsa_ops
from vllm_metax.models.qwen4_exp.metax.ops import qsa_c500


def _make_inputs(
    *,
    num_rows: int = 4,
    num_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    page_size: int = 16,
    num_blocks: int = 8,
    selection_width: int = 16,
    cache_dtype: torch.dtype = torch.bfloat16,
):
    q = torch.randn((num_rows, num_heads, head_dim), dtype=torch.bfloat16)
    k_cache = torch.randn(
        (num_blocks, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16
    ).to(cache_dtype)
    v_cache = torch.randn(
        (num_blocks, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16
    ).to(cache_dtype)
    logical_indices = torch.zeros((num_rows, selection_width + 1), dtype=torch.int32)
    block_table = torch.zeros((num_rows, 4), dtype=torch.int32)
    token_to_req = torch.arange(num_rows, dtype=torch.int32)
    output_gate = torch.randn((num_rows, num_heads, head_dim), dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    return (
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    )


def test_bf16_dispatches_to_c500_fast_path_and_applies_fp32_sigmoid_gate(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_C500_FAST_ATTN", "1")
    (
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    ) = _make_inputs()

    raw_attn = torch.randn_like(q)
    recorded = {}

    def fake_c500(
        q_arg,
        k_arg,
        v_arg,
        idx_arg,
        bt_arg,
        t2r_arg,
        use_prefill,
        out_arg,
        *,
        compress_ratio=None,
    ):
        recorded["compress_ratio"] = compress_ratio
        recorded["use_prefill"] = use_prefill
        out_arg.copy_(raw_attn)
        return out_arg

    monkeypatch.setattr(qsa_c500, "qsa_sparse_paged_attention_c500", fake_c500)

    res = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        True,
        out,
        output_gate=output_gate,
        compress_ratio=4,
    )

    assert res is out
    assert recorded == {"compress_ratio": 4, "use_prefill": True}
    expected = (
        raw_attn.to(torch.float32) * torch.sigmoid(output_gate.to(torch.float32))
    ).to(torch.bfloat16)
    torch.testing.assert_close(res, expected, atol=0, rtol=0)


def test_opt_out_env_falls_back_to_generic_splitk_kernel(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_C500_FAST_ATTN", "0")
    (
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    ) = _make_inputs()

    c500_called = False
    splitk_called = False

    def fail_c500(*args, **kwargs):
        nonlocal c500_called
        c500_called = True
        raise AssertionError("C500 path should not run when disabled")

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                nonlocal splitk_called
                splitk_called = True

            return launch

    monkeypatch.setattr(qsa_c500, "qsa_sparse_paged_attention_c500", fail_c500)
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_gqa_splitk_kernel", FakeKernel())
    monkeypatch.setattr(qsa_ops, "_qsa_merge_splitk_kernel", FakeKernel())

    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        False,
        out,
        output_gate=output_gate,
        compress_ratio=4,
    )

    assert not c500_called
    assert splitk_called


def test_fp8_cache_bypasses_c500_fast_path(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_C500_FAST_ATTN", "1")
    (
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        output_gate,
        out,
    ) = _make_inputs(cache_dtype=torch.float8_e4m3fn)

    splitk_called = False

    def fail_c500(*args, **kwargs):
        raise AssertionError("C500 BF16 path must not run for FP8 KV caches")

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                nonlocal splitk_called
                splitk_called = True

            return launch

    monkeypatch.setattr(qsa_c500, "qsa_sparse_paged_attention_c500", fail_c500)
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_gqa_splitk_kernel", FakeKernel())
    monkeypatch.setattr(qsa_ops, "_qsa_merge_splitk_kernel", FakeKernel())

    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        False,
        out,
        k_scale=1.0,
        v_scale=1.0,
        output_gate=output_gate,
        compress_ratio=4,
    )

    assert splitk_called


def test_bf16_warmup_dispatches_to_c500_warmup(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_C500_FAST_ATTN", "1")
    kv_cache = torch.empty((4, 2, 16, 512), dtype=torch.bfloat16, device="meta")
    block_table = torch.empty((1, 8), dtype=torch.int32, device="meta")
    called = {}

    def fake_warmup(cache, bt, *, num_query_heads, selection_width):
        called["args"] = (tuple(cache.shape), num_query_heads, selection_width)
        return ((16, 1, 1),)

    monkeypatch.setattr(qsa_c500, "warmup_qsa_sparse_paged_attention_c500", fake_warmup)

    warmed = qsa_ops.warmup_qsa_sparse_paged_attention(
        kv_cache,
        block_table,
        num_query_heads=16,
        selection_width=2048,
    )
    assert warmed == ((16, 1, 1),)
    assert called["args"] == ((4, 2, 16, 512), 16, 2048)
