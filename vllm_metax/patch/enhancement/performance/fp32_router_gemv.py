# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Route the single-token MoE gate GEMM through the FP32 Triton router
#     GEMV. On C600-U the MACA 3.10 MC-BLAS Lt picks a slow single-row SGEMM
#     kernel for FP32 gates, which costs ~0.13-0.25 ms per layer instead of
#     ~7 us and dominates BS=1 decode latency. A shape sweep shows the same
#     regression for 80 of 88 (K,N) pairs, so the fix is applied to every
#     unquantized FP32 gate instead of a per-model shape whitelist.
#
# Affected versions: vLLM 0.32.0 (5df63a7203cd) with MACA 3.10.1.x.
#
# Remove at: MC-BLAS Lt restores the fast single-row path, or upstream vLLM
#     ships a router kernel that covers these shapes on MACA.
# -----------------------------------------------------------------------------
"""Opt-in FP32 router GEMV fast path for the MACA MoE gate."""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform

from vllm_metax import envs as mx_envs
from vllm_metax.model_executor.layers.fused_moe.router.fp32_router_gemv import (
    MAX_IN_FEATURES,
    MAX_OUT_FEATURES,
    fp32_router_gemm,
)
from vllm_metax.patch.utils import patch

logger = init_logger(__name__)

ENV_NAME = "MACA_VLLM_ENABLE_FP32_ROUTER_GEMV"
# The patch targets ``GateLinear`` itself, which is only used as a MoE router.
# Models name the module ``gate``, ``proj``, ``router``, ``classifier`` or
# ``layer`` (gemma4, jamba, longcat_flash, dbrx, ...), so no name filter is
# applied.
_LAYER_FLAG = "_metax_fp32_router_gemv"

# Resolved once: the flag must not be read inside a traced forward.
ENABLED = mx_envs.MACA_VLLM_ENABLE_FP32_ROUTER_GEMV

_original_gate_linear_init = GateLinear.__init__
_original_gate_linear_forward = GateLinear.forward
_TARGET_MODULE = "vllm.model_executor.layers.fused_moe.router.gate_linear"


def _no_bias_add(layer: torch.nn.Module) -> bool:
    return not getattr(layer, "skip_bias_add", False)


def layer_eligible(layer: torch.nn.Module) -> bool:
    """Static gate properties; evaluated once when the layer is constructed.

    The check is model-agnostic: any FP32 router gate within the kernel bounds
    inherits the fix, including MiniMax M2/M2.5/M2.7, MiniMax-M3, Step-3.7 and
    DeepSeek V4 (``MacaGateLinear`` still calls ``GateLinear.__init__``). The
    ``GateLinear`` class is only instantiated as a MoE router, so the module
    name (``gate``/``proj``/``router``) does not matter.
    """
    if not ENABLED or not current_platform.is_out_of_tree():
        return False
    weight = getattr(layer, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype != torch.float32:
        return False
    if not weight.is_contiguous():
        return False
    out_features, in_features = weight.shape
    if in_features > MAX_IN_FEATURES or out_features > MAX_OUT_FEATURES:
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "out_dtype", torch.float32) not in (None, torch.float32):
        return False
    if not _no_bias_add(layer):
        return False
    return isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod)


@patch(_TARGET_MODULE, "GateLinear.forward")
def gate_linear_forward(self, x: torch.Tensor):
    # Only the static layer properties are inspected here so the branch stays a
    # compile-time constant; the batch-size dispatch happens inside the op.
    if getattr(self, _LAYER_FLAG, False):
        output = fp32_router_gemm(x, self.weight)
        return output if not getattr(self, "return_bias", True) else (output, None)

    return _original_gate_linear_forward(self, x)


@patch(_TARGET_MODULE, "GateLinear.__init__")
def gate_linear_init(self, *args, **kwargs) -> None:
    _original_gate_linear_init(self, *args, **kwargs)
    eligible = layer_eligible(self)
    setattr(self, _LAYER_FLAG, eligible)
    if eligible:
        logger.debug_once(
            "MetaX FP32 router GEMV enabled for %s gate %s.",
            getattr(self, "prefix", "<unknown>"),
            tuple(self.weight.shape),
        )


logger.info_once(
    "Enabled MetaX FP32 router GEMV for FP32 MoE gates up to %dx%d; disable with %s=0.",
    MAX_IN_FEATURES,
    MAX_OUT_FEATURES,
    ENV_NAME,
)
