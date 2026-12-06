# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Avoid a slow single-row MACA BLAS route for generic FP32 MoE gates.
#
# Affected versions: vLLM 0.33.0 (4ba787ec9959e566d3b587a796dff07673324da5),
#     using the MACA 3.10 linear provider.
#
# Remove at: The default MACA GEMM provides equivalent single-row performance.
# -----------------------------------------------------------------------------
"""Install the MACA GEMV only on the generic FP32 gate linear method."""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.utils import default_unquantized_gemm
from vllm.platforms import current_platform
from vllm_metax.model_executor.layers.fused_moe.router.fp32_router_gemv import (
    MAX_IN_FEATURES,
    MAX_OUT_FEATURES,
    fp32_router_gemm,
)
from vllm_metax.patch.utils import patch

_original_gate_linear_init = GateLinear.__init__


class _MacaFp32RouterMethod(UnquantizedLinearMethod):
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and layer.out_dtype in (None, torch.float32)
            and x.dtype == torch.float32
            and x.ndim == 2
            and self._gemm_impl is default_unquantized_gemm
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return fp32_router_gemm(x, layer.weight)
        return super().apply(layer, x, bias)


@patch("vllm.model_executor.layers.fused_moe.router.gate_linear", "GateLinear.__init__")
def _gate_linear_init(
    self,
    input_size: int,
    output_size: int,
    bias: bool = False,
    out_dtype: torch.dtype | None = None,
    params_dtype: torch.dtype | None = None,
    force_fp32_compute: bool = False,
    skip_bias_add: bool = False,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    return_bias: bool = True,
):
    _original_gate_linear_init(
        self,
        input_size,
        output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
        force_fp32_compute=force_fp32_compute,
        skip_bias_add=skip_bias_add,
        quant_config=quant_config,
        prefix=prefix,
        return_bias=return_bias,
    )
    # Specialized branches in GateLinear.forward still run before this method.
    if (
        current_platform.is_out_of_tree()
        and type(self.quant_method) is UnquantizedLinearMethod
        and self.quant_method._gemm_impl is default_unquantized_gemm
        and self.weight.dtype == torch.float32
        and self.bias is None
        and 0 < input_size <= MAX_IN_FEATURES
        and 0 < output_size <= MAX_OUT_FEATURES
    ):
        self.quant_method = _MacaFp32RouterMethod()
