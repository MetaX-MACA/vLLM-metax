# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from typing import Union

import torch
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm_metax.registry.custom_ops.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQLinearMethod as vllm_AutoAWQLinearMethod,
)
from vllm.model_executor.layers.quantization.auto_awq import is_layer_skipped
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_metax._custom_ops as mx_ops
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization import register_quantization_config


@register_quantization_config("awq")
@register_quantization_config("auto_awq")
class MacaAutoAWQConfig(AutoAWQConfig):
    def get_supported_act_dtypes(self):
        return [torch.half, torch.bfloat16]

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Union["LinearMethodBase", "QuantizeMethodBase"] | None:
        if isinstance(layer, LinearBase) or (
            isinstance(layer, ParallelLMHead) and self.lm_head_quantized
        ):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
                self.packed_modules_mapping,
                match_mode="substring",
            ):
                return UnquantizedLinearMethod()
            return AutoAWQLinearMethod(self)
        elif isinstance(layer, RoutedExperts):
            if is_layer_skipped(
                prefix,
                getattr(self, "modules_to_not_convert", []),
                match_mode="substring",
            ):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            # Lazy import to avoid circular import.
            from vllm_metax.registry.quant_config.moe_wna16 import MacaMoeWNA16Config

            return MacaMoeWNA16Config.from_config(self.full_config).get_quant_method(
                layer, prefix
            )
        return None


# -----------------------------------------------------------
# Note: We need to keep the method name **the same** as vLLM's
# -----------------------------------------------------------
class AutoAWQLinearMethod(vllm_AutoAWQLinearMethod):
    """Linear method for AWQ.

    Args:
        quant_config: The AWQ quantization config.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    "Pre-processed AWQ/GPTQ weights require Marlin with "
                    "FP16 or BF16 activations"
                )
            return
        replace_parameter(
            layer,
            "qweight",
            torch.nn.Parameter(layer.qweight.data, requires_grad=False),
        )
        replace_parameter(
            layer,
            "qzeros",
            torch.nn.Parameter(layer.qzeros.data, requires_grad=False),
        )
        replace_parameter(
            layer,
            "scales",
            torch.nn.Parameter(layer.scales.data, requires_grad=False),
        )
        # ┌------------------------  Metax Modification -------------------------┐
        # warmup
        if self.quant_config.group_size % 32:
            pass
        else:
            qweight = mx_ops.metax_awq_to_gptq_4bit(layer.qweight)
            replace_parameter(
                layer,
                "qweight",
                torch.nn.Parameter(qweight, requires_grad=False),
            )
        # └------------------------- Metax Modification -------------------------┘

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qweight = layer.qweight
        scales = layer.scales
        qzeros = layer.qzeros
        pack_factor = self.quant_config.pack_factor
        # ┌------------------------  Metax Modification -------------------------┐
        group_size = self.quant_config.group_size

        return torch.ops.vllm._apply_awq(
            x, qweight, scales, qzeros, bias, pack_factor, group_size
        )
        # └------------------------- Metax Modification -------------------------┘


def _apply_awq_fake(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    bias: torch.Tensor,
    pack_factor: int,
    group_size: int,
) -> torch.Tensor:
    out_shape = ()
    if group_size % 32:
        out_shape = x.shape[:-1] + (qweight.shape[-1] * pack_factor,)
    else:
        out_shape = x.shape[:-1] + (qweight.shape[0],)
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


def _apply_awq(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    bias: torch.Tensor,
    pack_factor: int,
    group_size: int,
) -> torch.Tensor:
    out_shape = ()
    reshaped_x = x.reshape(-1, x.shape[-1])
    out = torch.empty(0)
    # num_tokens >= threshold
    FP16_MATMUL_HEURISTIC_CONDITION = x.shape[:-1].numel() >= 256  # noqa: F841
    # if (FP16_MATMUL_HEURISTIC_CONDITION and reshaped_x.dtype == torch.half) or self.quant_config.group_size != 128:
    if group_size % 32:
        out_shape = x.shape[:-1] + (qweight.shape[-1] * pack_factor,)
        out = ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0)
        out = torch.matmul(reshaped_x, out)
    else:
        num_out_channel = qweight.shape[0]
        out_shape = x.shape[:-1] + (num_out_channel,)
        temp_space = torch.empty(0, dtype=torch.float32, device=x.device)
        if reshaped_x.dtype == torch.bfloat16:
            temp_space = torch.zeros(
                reshaped_x.shape[0],
                num_out_channel,
                dtype=torch.float32,
                device=x.device,
            )
        out = mx_ops.metax_awq_gemm(
            reshaped_x,
            qweight,
            qzeros,
            scales,
            pack_factor,
            temp_space,
            reshaped_x.dtype == torch.bfloat16,
        )
    if bias is not None:
        out.add_(bias)
    return out.reshape(out_shape)


direct_register_custom_op(
    op_name="_apply_awq",
    op_func=_apply_awq,
    mutates_args=[],
    fake_impl=_apply_awq_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
