# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: FP32 router GEMV for MACA. The C600-U MC-BLAS Lt in MACA 3.10 selects a
#     slow single-row SGEMM path for FP32 gates; a shape sweep shows a median
#     20x slowdown for 80 of 88 (K,N) combinations, so this path is not tied to
#     MiniMax shapes. The kernel computes the same FP32 logits without BLAS.
#     Runtime batch-size dispatch lives inside the custom op because
#     torch.compile cannot branch on a runtime num_tokens value.
#
# Affected versions: MACA 3.10.1.x with vLLM 0.32.0.
#
# Remove at: MC-BLAS Lt restores the fast single-row path, or vLLM/MACA provides
#     an equivalent router kernel.
# -----------------------------------------------------------------------------
"""Triton FP32 GEMV used by the MACA MoE gate fast path."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

# Bounds for the single-shot kernel. Every LLM gate seen so far is inside them;
# anything outside keeps the original matmul instead of risking a bad launch.
MAX_IN_FEATURES = 8192
MAX_OUT_FEATURES = 4096

# Hand-tuned launches; `(out, in) -> (rows per program, num_warps)`.
TUNED: dict[tuple[int, int], tuple[int, int]] = {
    (256, 3072): (2, 4),  # MiniMax-M2 / M2.5 / M2.7 gate
    (128, 6144): (1, 4),  # MiniMax-M3 gate
}


class LaunchConfig(NamedTuple):
    tile_n: int
    num_warps: int
    block_k: int


@triton.jit
def _router_gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    K: tl.constexpr,
    N: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * TILE_N + tl.arange(0, TILE_N)
    cols = tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + cols, mask=cols < K, other=0.0).to(tl.float32)
    w = tl.load(
        w_ptr + rows[:, None] * K + cols[None, :],
        mask=(rows[:, None] < N) & (cols[None, :] < K),
        other=0.0,
    )
    logits = tl.sum(w * x[None, :], axis=1)
    tl.store(y_ptr + rows, logits, mask=rows < N)


def launch_config(weight: torch.Tensor) -> LaunchConfig:
    """Tile choice for any supported router shape."""
    shape = tuple(weight.shape)
    tuned = TUNED.get(shape)
    if tuned is not None:
        tile_n, num_warps = tuned
    else:
        out_features = shape[0]
        if out_features <= 512:
            tile_n = 2
        elif out_features <= 2048:
            tile_n = 4
        else:
            tile_n = 8
        num_warps = 4
    return LaunchConfig(tile_n, num_warps, triton.next_power_of_2(shape[1]))


def single_token_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the Triton GEMV reproduces ``F.linear(x, weight)`` exactly.

    The kernel reads the weight as FP32, so a non-FP32 weight must stay on the
    original path even though the surrounding layer may advertise FP32 logits.
    """
    if weight.dim() != 2 or weight.dtype != torch.float32:
        return False
    out_features, in_features = weight.shape
    return (
        x.dim() == 2
        and x.shape[0] == 1
        and x.shape[1] == in_features
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.is_contiguous()
        and weight.is_contiguous()
        and in_features <= MAX_IN_FEATURES
        and out_features <= MAX_OUT_FEATURES
    )


@torch.library.custom_op("vllm_metax::fp32_router_gemm", mutates_args=())
def fp32_router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP32 router logits, using the Triton GEMV for a single token.

    Larger batches keep the original matmul: the BLAS single-row regression does
    not apply to them, and the general path stays on well tested code.
    """
    if not single_token_supported(x, weight):
        return F.linear(x.to(weight.dtype), weight)

    cfg = launch_config(weight)
    out_features, in_features = weight.shape
    out = torch.empty((1, out_features), dtype=torch.float32, device=x.device)
    _router_gemv_kernel[(triton.cdiv(out_features, cfg.tile_n),)](
        x,
        weight,
        out,
        in_features,
        out_features,
        cfg.tile_n,
        cfg.block_k,
        num_warps=cfg.num_warps,
    )
    return out


@fp32_router_gemm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
