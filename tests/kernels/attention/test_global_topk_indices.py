# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch


@pytest.mark.parametrize("validity_dtype", [torch.int32, torch.bool])
def test_global_topk_token_validity(validity_dtype):
    import vllm_metax.patch.models.deepseek_v4.topk_global_indices_oob  # noqa: F401
    from vllm.models.deepseek_v4.common.ops import compute_global_topk_indices_and_lens

    topk_indices = torch.tensor(
        [
            [0, 63, 64, 127],
            [128, -1, 191, 255],
            [7, 8, -1, -1],  # Padding token.
            [256, 7, -1, 64],  # First block column past the end.
            [0, 1, 2, 3],  # Stale request row.
        ],
        device="cuda",
        dtype=torch.int32,
    )
    req_indices = torch.tensor([0, 1, 1, 1, 2], device="cuda", dtype=torch.int32)
    block_table = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24]], device="cuda", dtype=torch.int32
    )
    # An even nonzero flag distinguishes a predicate from a bitwise AND.
    valid = torch.tensor([1, 1, 0, 2, 1], device="cuda", dtype=validity_dtype)

    indices, lengths = compute_global_topk_indices_and_lens(
        topk_indices, req_indices, block_table, 64, valid
    )

    assert lengths.tolist() == [4, 3, 0, 2, 0]
    assert indices.tolist() == [
        [704, 767, 768, 831],
        [1472, 1535, 1599, -1],
        [-1, -1, -1, -1],
        [1351, 1408, -1, -1],
        [-1, -1, -1, -1],
    ]
