# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch


pytestmark = pytest.mark.requires_maca


@pytest.mark.parametrize(
    ("experts", "tokens", "topk", "block"),
    [
        (64, 4, 2, 16),
        (65, 1, 3, 7),
        (128, 17, 6, 32),
        (160, 32, 16, 16),
        (255, 73, 7, 48),
        (256, 64, 8, 16),
        (256, 341, 3, 16),
        (256, 128, 8, 16),
        (256, 192, 1, 32),
        (256, 193, 1, 32),
        (512, 384, 1, 32),
        (512, 385, 1, 32),
        (256, 171, 3, 8),
        (257, 1, 1, 128),
        (384, 341, 3, 32),
        (512, 128, 8, 64),
        (513, 5, 4, 16),
        (256, 205, 5, 16),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["mixed", "hot", "invalid", "mapped"])
def test_short_route_alignment(
    platform, device, experts, tokens, topk, block, dtype, mode
):
    """Check all output slots across both CTA sizes and fallback boundaries."""
    platform.import_kernels()
    routes = tokens * topk
    ids = [(i * 37 + experts - 1) % experts for i in range(routes)]
    mapping = None
    if mode == "hot":
        ids = [experts - 1] * routes
    elif mode == "invalid":
        ids = [-1 if i % 2 else experts for i in range(routes)]
    else:
        for i in range(1, routes, 11):
            ids[i] = -1 if i % 2 else experts
        if mode == "mapped":
            mapping = [i // 2 if i % 2 == 0 else -1 for i in range(experts)]

    def output(size):
        return torch.full((size,), -99, dtype=torch.int32, device=device)

    capacity = min(routes * block, routes + experts * (block - 1))
    sorted_ids = output(capacity)
    expert_ids = output((capacity + block - 1) // block)
    padded = output(1)
    scatter = None if mode == "hot" else output(routes)
    torch.ops._moe_C.moe_align_block_size(
        torch.tensor(ids, dtype=dtype, device=device).reshape(tokens, topk),
        experts,
        block,
        sorted_ids,
        expert_ids,
        padded,
        None
        if mapping is None
        else torch.tensor(mapping, dtype=torch.int32, device=device),
        scatter,
    )

    groups = [[] for _ in range(experts)]
    expected_scatter = [-1] * routes
    for i, expert in enumerate(ids):
        if 0 <= expert < experts:
            local = expert if mapping is None else mapping[expert]
            if local >= 0:
                groups[local].append(i)
                expected_scatter[i] = i

    actual = sorted_ids.tolist()
    expected_experts = []
    offset = 0
    for expert, group in enumerate(groups):
        blocks = (len(group) + block - 1) // block
        expected_experts.extend([expert] * blocks)
        end = offset + blocks * block
        # Atomic slot assignment can permute real routes within each expert.
        assert sorted(actual[offset : offset + len(group)]) == group
        assert actual[offset + len(group) : end] == [routes] * (
            end - offset - len(group)
        )
        offset = end
    assert padded.item() == offset
    assert actual[offset:] == [routes] * (capacity - offset)
    assert expert_ids.tolist() == expected_experts + [-1] * (
        expert_ids.numel() - len(expected_experts)
    )
    if scatter is not None:
        assert scatter.tolist() == expected_scatter
