# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch

import vllm_metax._custom_ops as mx_ops


def _single_group_sigmoid_reference(logits, bias, topk):
    scores = torch.sigmoid(logits.float())
    indices = torch.argsort(
        scores + bias.float(), dim=-1, descending=True, stable=True
    )[:, :topk]
    values = scores.gather(1, indices)
    values = values / (values.sum(dim=-1, keepdim=True) + 1e-20)
    return values, indices.to(torch.int32)


@pytest.mark.requires_maca
def test_grouped_topk_upper_subwarp_nonfinite_even_partner(device):
    logits = torch.tensor(
        [[float("-inf")] * 512, [float(i % 19) * 0.25 for i in range(512)]],
        device=device,
        dtype=torch.float32,
    )
    bias = torch.zeros(512, device=device, dtype=torch.float32)
    weights, _ = mx_ops.grouped_topk(
        logits,
        num_expert_group=1,
        topk_group=1,
        topk=16,
        renormalize=True,
        routed_scaling_factor=1.0,
        bias=bias,
        scoring_func=1,
    )
    expected_w, _ = _single_group_sigmoid_reference(logits[1:2], bias, topk=16)
    torch.testing.assert_close(
        weights[1].sort().values, expected_w[0].sort().values, atol=2e-5, rtol=0
    )


@pytest.mark.requires_maca
def test_grouped_topk_fused_odd_group_tied_top1(device):
    scores = torch.full((1, 256), -5.0, device=device, dtype=torch.float32)
    scores[0, 0] = 2.0
    scores[0, 32] = 1.0
    scores[0, 33] = 1.0
    for g in (2, 3, 4, 5):
        scores[0, g * 32] = 1.5
        scores[0, g * 32 + 1] = 1.5
    bias = torch.zeros(256, device=device, dtype=torch.float32)
    _, ids = mx_ops.grouped_topk(
        scores,
        num_expert_group=8,
        topk_group=5,
        topk=10,
        renormalize=True,
        routed_scaling_factor=1.0,
        bias=bias,
        scoring_func=1,
    )
    selected = set(ids[0].tolist())
    assert 32 in selected and 33 in selected
