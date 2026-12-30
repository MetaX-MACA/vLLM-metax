# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression coverage for vLLM-metax #386."""

import pytest
import torch

from vllm.v1.sample.ops import topk_topp_sampler as sampler
from vllm.v1.sample.ops import topk_topp_triton as upstream
from vllm_metax.patch.bugfix.triton_support import top_p


def test_dispatcher_binding():
    assert upstream._topk_topp is top_p._topk_topp
    assert sampler._topk_topp is top_p._topk_topp
    assert upstream._topk_topp.kernel is top_p._topk_topp_kernel


@pytest.mark.parametrize("batch_size", [64, 65, 128])
@pytest.mark.parametrize("offset", [0.0, 1024.0])
def test_top_p_steep_tail(batch_size: int, offset: float):
    # The first three tokens cover 0.8946 of the mass and four cover 0.9502.
    # The first row has its maximum in the last tile.
    cols = torch.arange(8193, device="cuda")
    rows = torch.arange(batch_size, device="cuda")
    rank = (cols[None, :] - rows[:, None] + 1) % cols.numel()
    logits = offset - 0.75 * rank.float()
    p = torch.full((batch_size,), 0.95, device="cuda")
    expected = logits.masked_fill(rank >= 4, -torch.inf)
    actual = sampler.apply_top_k_top_p(logits, None, p)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("vocab_size", [8192, 8193])
@pytest.mark.parametrize("p_value, kept", [(0.80, 2), (0.95, 4), (0.99, 4)])
def test_top_p_finite_tail(vocab_size: int, p_value: float, kept: int):
    logits = torch.full((65, vocab_size), -torch.inf, device="cuda")
    logits[1:, -4:] = torch.tensor([0.0, -0.75, -1.5, -2.25], device="cuda")
    p = torch.full((65,), p_value, device="cuda")
    expected = logits.clone()
    expected[:, vocab_size - 4 + kept :] = -torch.inf
    actual = sampler.apply_top_k_top_p(logits, None, p)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch_size", [64, 65])
def test_mixed_top_k_top_p(batch_size: int):
    # Alternate real Top-k truncation and Top-p-only rows in one batch.
    base = -0.75 * torch.arange(8193, dtype=torch.float32, device="cuda")
    logits = base.repeat(batch_size, 1)
    k = torch.full((batch_size,), base.numel(), dtype=torch.int32, device="cuda")
    k[::2] = 50
    p = torch.full((batch_size,), 0.95, device="cuda")
    p[::3] = 1.0
    # At p=1 filtering is disabled, including logits with FP32 softmax
    # probability zero. Only the Top-k bound applies to those rows.
    limit = torch.where(p == 1.0, k, 4)
    ranks = torch.arange(base.numel(), device="cuda")
    expected = logits.masked_fill(ranks[None, :] >= limit[:, None], -torch.inf)
    actual = sampler.apply_top_k_top_p(logits, k, p)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tail", [-24.0, -28.55])
def test_top_p_near_underflow(tail: float):
    # The estimated shift is about 86.1 or 103.3. Small exponentials can
    # vanish even when the largest term still contributes to the sum.
    logits = torch.full((65, 8193), -torch.inf, device="cuda")
    logits[:, :5] = torch.tensor([0.0, -0.75, -1.5, -2.25, tail], device="cuda")
    p = torch.full((65,), 0.95, device="cuda")
    expected = logits.clone()
    expected[:, 4] = -torch.inf
    actual = sampler.apply_top_k_top_p(logits, None, p)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("minimum", [-2.0, -1.1])
@pytest.mark.parametrize("cross_tile", [False, True])
def test_top_p_tied_minimum(minimum: float, cross_tile: bool):
    # At p=0.85 the maximum and exactly three of four tied minima are needed.
    logits = torch.full((65, 8193), -torch.inf, device="cuda")
    logits[:, 0] = 0.0
    logits[:, 1:4] = minimum
    logits[:, -1 if cross_tile else 4] = minimum
    p = torch.full((65,), 0.85, device="cuda")
    actual = sampler.apply_top_k_top_p(logits.clone(), None, p)
    # Equal-probability candidates are interchangeable.
    assert torch.all(actual[:, 0] == 0)
    assert torch.all((actual == minimum).sum(dim=1) == 3)
    assert torch.all(actual.isneginf().sum(dim=1) == logits.shape[1] - 4)
    assert torch.all(actual.isneginf() | (actual == logits))
