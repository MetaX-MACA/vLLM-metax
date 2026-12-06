# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Step5 router-bias top-k. Bias ranks experts; weights are unbiased sigmoids.

``mcoplib.op.router_bias_topk`` (commit ``25c735d``) with preallocated
``topk_weights`` / ``topk_ids`` is the only implementation: a build without the
kernel has no router top-k at all.
"""

from __future__ import annotations

import operator

import torch
import mcoplib.op as ops

from vllm.triton_utils import tl, triton


@triton.jit
def _mask_padding_routes_kernel(
    weights_ptr,
    ids_ptr,
    is_padding_ptr,
    num_routes,
    num_mask_tokens,
    token_offset,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    token_indices = token_offset + offsets // TOPK
    in_bounds = offsets < num_routes
    # SP may add rows past the runner's token axis when rounding up to TP.
    is_padding = tl.load(
        is_padding_ptr + token_indices,
        mask=in_bounds & (token_indices < num_mask_tokens),
        other=True,
    )
    tl.store(ids_ptr + offsets, -1, mask=in_bounds & is_padding)
    tl.store(weights_ptr + offsets, 0.0, mask=in_bounds & is_padding)


def router_bias_topk(
    gating_output: torch.Tensor,
    router_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    check_nan: bool = True,
    routed_scaling_factor: float = 1.0,
    nan_row_i_out: int = 0,
    indices_dtype: torch.dtype = torch.int32,
    is_padding: torch.Tensor | None = None,
    token_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Router-bias top-k via ``mcoplib.op.router_bias_topk``.

    Weights are returned as float32. Indices are materialized in
    ``indices_dtype``.
    """

    assert gating_output.is_cuda, "gating_output must be on CUDA"
    assert gating_output.ndim == 2
    assert router_bias is not None, "router_bias must be provided"
    num_tokens, num_experts = gating_output.shape
    assert 0 < topk <= num_experts
    if indices_dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"indices_dtype must be torch.int32 or torch.int64, got {indices_dtype}"
        )
    if gating_output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "gating_output dtype must be float16, bfloat16, or float32, got "
            f"{gating_output.dtype}"
        )
    if topk > 16:
        raise ValueError(f"router_bias_topk topk must be <= 16, got {topk}")
    if num_experts > 512:
        raise ValueError(
            f"router_bias_topk num_experts must be <= 512, got {num_experts}"
        )

    try:
        nan_row_i_out = operator.index(nan_row_i_out)
    except TypeError as exc:
        raise TypeError("nan_row_i_out must be an integer") from exc
    if nan_row_i_out < -(1 << 31) or nan_row_i_out >= (1 << 31):
        raise ValueError("nan_row_i_out must fit in int32")
    if is_padding is not None:
        try:
            token_offset = operator.index(token_offset)
        except TypeError as exc:
            raise TypeError("token_offset must be an integer") from exc
        if token_offset < 0:
            raise ValueError("token_offset must be nonnegative")
        if (
            is_padding.device != gating_output.device
            or is_padding.dtype != torch.bool
            or is_padding.ndim != 1
            or not is_padding.is_contiguous()
        ):
            raise ValueError(
                "is_padding must be a contiguous bool vector on the gating device"
            )

    # The kernel indexes row * E and row * topk and reads bias as the gating
    # dtype. topk_weights must be that dtype; data_ptr rejects a mismatch.
    gating = gating_output.contiguous()
    bias = (
        router_bias.reshape(-1)
        .to(device=gating.device, dtype=gating.dtype)
        .contiguous()
    )
    assert bias.numel() == num_experts

    topk_weights = torch.empty(
        (num_tokens, topk), device=gating.device, dtype=gating.dtype
    )
    topk_ids = torch.empty(
        (num_tokens, topk), device=gating.device, dtype=indices_dtype
    )
    kernel = getattr(ops, "router_bias_topk", None)
    if kernel is None:
        raise RuntimeError(
            "mcoplib.op has no router_bias_topk: this mcoplib build predates "
            "commit 25c735d, which added the kernel, so every MoE forward will "
            "fail.\n"
            f"  call: gating_output={tuple(gating_output.shape)} "
            f"{gating_output.dtype}, router_bias={tuple(router_bias.shape)}, "
            f"num_experts={num_experts}, topk={topk}, "
            f"renormalize={renormalize}, check_nan={check_nan}\n"
            f"  mcoplib.op entries matching 'router': "
            f"{sorted(n for n in dir(ops) if 'router' in n) or '<none>'}\n"
            '  Verify with: python -c "import mcoplib.op as o; '
            "print([n for n in dir(o) if 'router' in n])\""
        )
    kernel(
        gating,
        bias,
        topk_weights,
        topk_ids,
        topk,
        renormalize,
        check_nan,
        float(routed_scaling_factor),
        nan_row_i_out,
    )
    if is_padding is not None and num_tokens > 0:
        _mask_padding_routes_kernel[(triton.cdiv(num_tokens * topk, 256),)](
            topk_weights,
            topk_ids,
            is_padding,
            num_tokens * topk,
            is_padding.numel(),
            token_offset,
            TOPK=topk,
            BLOCK_SIZE=256,
        )
    return topk_weights.to(dtype=torch.float32), topk_ids
