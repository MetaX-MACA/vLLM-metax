# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import inspect

import pytest
import torch

from vllm import _custom_ops as upstream_ops
from vllm_metax import _custom_ops as maca_ops
from vllm_metax.registry.linear_kernels.mp import _apply_gptq_impl, _gptq_shuffle

pytestmark = pytest.mark.requires_maca


# The public operator surface must stay upstream-compatible. MetaX-only
# workspace arguments are kept behind a distinctly named internal operator.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_public_gptq_gemm_api_matches_upstream(device, dtype):
    assert maca_ops.gptq_gemm is upstream_ops.gptq_gemm
    assert list(inspect.signature(maca_ops.gptq_gemm).parameters) == [
        "a",
        "b_q_weight",
        "b_gptq_qzeros",
        "b_gptq_scales",
        "use_exllama",
        "use_v2_format",
        "bit",
    ]
    assert list(inspect.signature(maca_ops.metax_gptq_gemm).parameters) == [
        "a",
        "b_q_weight",
        "b_gptq_qzeros",
        "b_gptq_scales",
        "b_g_idx",
        "use_exllama",
        "bit",
        "group_size",
        "perm_space",
        "temp_space",
        "dtype_bf16",
    ]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch_shape", [(1,), (2, 3)])
def test_gptq_shuffled_weight_and_workspace_match_dense_matmul(
    device, dtype, batch_shape
):
    argument_names = [
        argument.name
        for argument in torch.ops._C.gptq_shuffle.default._schema.arguments
    ]
    if argument_names != ["q_weight", "bit"]:
        pytest.skip("Installed mcoplib gptq_shuffle schema differs from upstream")
    # GPTQ v1 encodes zero points one below their effective value.
    torch.manual_seed(0)
    in_features, out_features, group_size = 256, 128, 128
    weight = torch.randint(
        0, 16, (in_features, out_features), device=device, dtype=torch.int32
    )
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    packed = (weight.unflatten(0, (-1, 8)) << shifts[None, :, None]).sum(dim=1).int()
    zeros = torch.full(
        (2, out_features // 8), 0x77777777, device=device, dtype=torch.int32
    )
    scales = torch.randint(1, 5, (2, out_features), device=device).to(dtype) / 32
    # Dyadic activations isolate packing and workspace errors from accumulator
    # precision in the FP16 GEMV path.
    x = torch.randint(-8, 9, (*batch_shape, in_features), device=device).to(dtype) / 16
    g_idx = torch.empty(0, device=device, dtype=torch.int32)
    _gptq_shuffle(packed, 4)
    actual = _apply_gptq_impl(
        x,
        packed,
        scales,
        zeros,
        None,
        g_idx,
        True,
        4,
        group_size,
        False,
    )
    dequantized = (weight.float() - 8) * scales.float().repeat_interleave(
        group_size, dim=0
    )
    expected = (x.float() @ dequantized).to(dtype)
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, atol=eps, rtol=eps)
