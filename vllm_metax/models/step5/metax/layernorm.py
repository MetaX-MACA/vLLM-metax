# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 normalization layers and custom-op registrations."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm.kernels  # noqa: F401
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_NORM_DTYPE_TO_TORCH_DTYPE = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
}

# rms_norm takes a bf16/fp16 activation with an fp32 weight natively: it
# computes in fp32 and stores this dtype, so the caller need not promote.
_MIXED_NORM_DTYPES = (torch.float16, torch.bfloat16)


def get_step5_norm_dtype(config: Any) -> torch.dtype:
    norm_dtype = config.norm_dtype.lower()
    if norm_dtype in _NORM_DTYPE_TO_TORCH_DTYPE:
        return _NORM_DTYPE_TO_TORCH_DTYPE[norm_dtype]
    raise ValueError(f"Unknown norm_dtype: {norm_dtype!r}")


def _row_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Copy only when the in-place kernel cannot store along the last dim."""
    if tensor.stride(-1) == 1:
        return tensor
    return tensor.contiguous()


def _match_norm_dtype(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """fused_add_rms_norm requires activation, residual and weight to share a
    dtype; fp32 norm weights stay fp32, so lower-precision activations are
    promoted here and the caller casts the kernel output back.
    """
    if residual is not None and residual.dtype != x.dtype:
        residual = residual.to(x.dtype)
    if weight is None or weight.dtype == x.dtype:
        return x, residual, weight
    if weight.dtype == torch.float32:
        x = x.to(torch.float32)
        if residual is not None:
            residual = residual.to(torch.float32)
        return x, residual, weight
    return x, residual, weight.to(x.dtype)


def _maca_step5_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    out: torch.Tensor | None,
    zero_centered: bool,
) -> torch.Tensor:
    orig_dtype = x.dtype
    if out is not None and out.device != x.device:
        raise ValueError("Step5 RMSNorm output buffer must be on the input device")
    # bf16/fp16 activation + fp32 weight: the kernel computes in fp32 and
    # stores orig_dtype. Every other mismatch is made uniform first.
    mixed = weight.dtype == torch.float32 and x.dtype in _MIXED_NORM_DTYPES
    if not mixed and weight.dtype != x.dtype:
        if weight.dtype == torch.float32:
            x = x.to(torch.float32)
        else:
            weight = weight.to(x.dtype)
    x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    direct_out = (
        out is not None
        and out.dtype == x.dtype
        and out.shape == x.shape
        and out.is_contiguous()
        and x.dtype == orig_dtype
    )
    result = out if out is not None and direct_out else torch.empty_like(x)
    torch.ops._C.rms_norm(
        result,
        x,
        weight,
        float(variance_epsilon),
        bool(zero_centered),
    )
    if result.dtype != orig_dtype:
        result = result.to(orig_dtype)
    if out is None or result is out:
        return result
    if out.shape != result.shape or out.dtype != result.dtype:
        raise ValueError(
            "Step5 RMSNorm output buffer must match the computed output "
            f"shape/dtype, got out={tuple(out.shape)}/{out.dtype}, "
            f"result={tuple(result.shape)}/{result.dtype}."
        )
    out.copy_(result)
    return out


def _maca_step5_fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    zero_centered: bool,
    output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        weight.dtype == torch.float32
        and residual.dtype == torch.float32
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        x = x.contiguous()
        residual = residual.contiguous()
        weight = weight.contiguous()
        if output is not None and (
            output.shape != x.shape
            or output.device != x.device
            or not output.is_contiguous()
        ):
            raise ValueError(
                "Step5 fused RMSNorm output must match input shape/device "
                "and be contiguous"
            )
        torch.ops._C.fused_add_rms_norm_out(
            x,
            residual,
            weight,
            float(variance_epsilon),
            bool(zero_centered),
            out=output,
            input_inplace=output is None or x.dtype != torch.float32,
        )
        return (x if output is None else output), residual

    if output is not None:
        raise ValueError("Step5 fused RMSNorm output requires FP32 residual and weight")
    orig_dtype = x.dtype
    residual_dtype = residual.dtype
    compute, residual_compute, weight_k = _match_norm_dtype(x, residual, weight)
    if weight_k is None or residual_compute is None:
        raise RuntimeError("mcoplib fused_add_rms_norm requires weight and residual")
    compute = _row_contiguous(compute)
    residual_compute = _row_contiguous(residual_compute)
    if not weight_k.is_contiguous():
        weight_k = weight_k.contiguous()
    torch.ops._C.fused_add_rms_norm(
        compute,
        residual_compute,
        weight_k,
        float(variance_epsilon),
        bool(zero_centered),
    )
    if compute.dtype != orig_dtype:
        compute = compute.to(orig_dtype)
    if residual_compute.dtype != residual_dtype:
        residual_compute = residual_compute.to(residual_dtype)
    return compute, residual_compute


def _fused_add_rms_norm_residual_shard(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
    start_row: int,
    out: torch.Tensor,
) -> None:
    # Expose the base mutation to Inductor. Passing a mutable view to the
    # native op from the compiled graph can materialize the view.
    shard = residual.narrow(0, start_row, x.shape[0])
    torch.ops._C.fused_add_rms_norm_out(
        x, shard, weight.contiguous(), eps, zero_centered, out=out, input_inplace=True
    )


direct_register_custom_op(
    op_name="step5_fused_add_rms_norm_residual_shard",
    op_func=_fused_add_rms_norm_residual_shard,
    mutates_args=["x", "residual", "out"],
    fake_impl=lambda *args, **kwargs: None,
)


_DUAL_ADD_RMS_NORM_MAX_HIDDEN = 8192


@triton.jit(
    do_not_specialize=[
        "stride_a",
        "stride_b",
        "stride_res",
        "stride_out",
        "stride_res_out",
        "eps",
    ],
)
def _step5_dual_add_rms_norm_kernel(
    a_ptr,
    b_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_a,
    stride_b,
    stride_res,
    stride_out,
    stride_res_out,
    eps,
    H: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    if H == BLOCK_H:
        a = tl.load(a_ptr + row * stride_a + cols).to(tl.float32)
        b = tl.load(b_ptr + row * stride_b + cols).to(tl.float32)
        r = tl.load(res_ptr + row * stride_res + cols).to(tl.float32)
        r = (a + b) + r
        tl.store(res_out_ptr + row * stride_res_out + cols, r)
        var = tl.sum(r * r, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0
        y = (r * inv_rms * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_out + cols, y)
    else:
        mask = cols < H
        a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + row * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        r = (a + b) + r
        tl.store(res_out_ptr + row * stride_res_out + cols, r, mask=mask)
        var = tl.sum(r * r, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if ZERO_CENTERED:
            w = w + 1.0
        y = (r * inv_rms * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_out + cols, y, mask=mask)


def _step5_fused_dual_add_rms_norm(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``res_out = (fp32(a) + fp32(b)) + residual`` and
    ``out = rms_norm(res_out, weight)`` in one functional pass.

    Functional output storage avoids mutating narrow residual views across
    compiled graph boundaries while keeping HBM traffic minimal.
    """
    out = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    orig_shape = a.shape
    hidden_size = orig_shape[-1]
    a_2d = _row_contiguous(a).reshape(-1, hidden_size)
    b_2d = _row_contiguous(b).reshape(-1, hidden_size)
    res_2d = _row_contiguous(residual).reshape(-1, hidden_size)
    weight = weight.contiguous()
    num_rows = a_2d.shape[0]
    res_out = torch.empty(orig_shape, dtype=residual.dtype, device=residual.device)
    if num_rows == 0:
        return out, res_out

    if (
        a_2d.is_cuda
        and residual.dtype == torch.float32
        and weight.dtype == torch.float32
        and a.dtype in _MIXED_NORM_DTYPES
        and b.dtype == a.dtype
        and hidden_size <= _DUAL_ADD_RMS_NORM_MAX_HIDDEN
    ):
        block_h = triton.next_power_of_2(hidden_size)
        num_warps = 8 if (block_h >= 2048 and num_rows <= 64) else 4
        out_2d = out.reshape(-1, hidden_size)
        res_out_2d = res_out.reshape(-1, hidden_size)
        _step5_dual_add_rms_norm_kernel[(num_rows,)](
            a_2d,
            b_2d,
            res_2d,
            weight,
            out_2d,
            res_out_2d,
            a_2d.stride(0),
            b_2d.stride(0),
            res_2d.stride(0),
            out_2d.stride(0),
            res_out_2d.stride(0),
            float(eps),
            H=hidden_size,
            ZERO_CENTERED=bool(zero_centered),
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return out, res_out

    res_calc = (a_2d.to(torch.float32) + b_2d.to(torch.float32)) + res_2d.to(
        torch.float32
    )
    res_out.copy_(res_calc.to(residual.dtype).reshape(orig_shape))
    w_eff = weight.to(torch.float32) + (1.0 if zero_centered else 0.0)
    var = res_calc.pow(2).mean(dim=-1, keepdim=True)
    y = (res_calc * torch.rsqrt(var + float(eps)) * w_eff).to(a.dtype)
    out.copy_(y.reshape(orig_shape))
    return out, res_out


def _step5_fused_dual_add_rms_norm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del b, weight, eps, zero_centered
    return (
        torch.empty(a.shape, dtype=a.dtype, device=a.device),
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
    )


direct_register_custom_op(
    op_name="step5_fused_dual_add_rms_norm",
    op_func=_step5_fused_dual_add_rms_norm,
    fake_impl=_step5_fused_dual_add_rms_norm_fake,
)


def apply_step5_rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    out: torch.Tensor | None = None,
    zero_centered: bool = False,
) -> torch.Tensor:
    del weight, variance_epsilon, zero_centered
    return torch.empty_like(x) if out is None else out


def apply_step5_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    out: torch.Tensor | None = None,
    zero_centered: bool = False,
) -> torch.Tensor:
    return _maca_step5_rms_norm(x, weight, variance_epsilon, out, zero_centered)


direct_register_custom_op(
    op_name="optimus_rms_norm",
    op_func=apply_step5_rms_norm,
    mutates_args=["out"],
    fake_impl=apply_step5_rms_norm_fake,
)


class Step5RMSNorm(nn.Module):
    # mcoplib's rms_norm takes a bf16/fp16 activation with an fp32 weight and
    # computes in fp32, so this norm reads the activation dtype directly.
    takes_activation_dtype = True

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        zero_centered: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps
        self.zero_centered = zero_centered

    def forward_with_residual_shard(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        start_row: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        torch.ops.vllm.step5_fused_add_rms_norm_residual_shard(
            x,
            residual,
            self.weight,
            self.variance_epsilon,
            self.zero_centered,
            start_row,
            out,
        )
        return residual.narrow(0, start_row, x.shape[0])

    def forward_dual_add(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.vllm.step5_fused_dual_add_rms_norm(
            a,
            b,
            residual,
            self.weight,
            self.variance_epsilon,
            self.zero_centered,
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
        fp16_out: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            if fp16_out:
                raise ValueError("Residual Step5RMSNorm does not support fp16_out.")
            return _maca_step5_fused_add_rms_norm(
                x,
                residual,
                self.weight,
                self.variance_epsilon,
                self.zero_centered,
                output,
            )

        if fp16_out:
            raise ValueError("Step5RMSNorm does not support fp16_out.")
        return torch.ops.vllm.optimus_rms_norm(
            x,
            self.weight,
            self.variance_epsilon,
            out=output,
            zero_centered=self.zero_centered,
        )


def make_step5_rms_norm(
    hidden_size: int,
    eps: float = 1e-6,
    zero_centered: bool = False,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    if zero_centered:
        return Step5RMSNorm(hidden_size, eps, zero_centered, dtype=dtype)
    return RMSNorm(hidden_size, eps, dtype=dtype)


class Step5IndexerLayerNorm(nn.Module):
    """Per-head LayerNorm for the Step5 sparse-attention indexer."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = F.layer_norm(
            x.unflatten(-1, (-1, self.hidden_size)),
            (self.hidden_size,),
            self.weight,
            self.bias,
            self.variance_epsilon,
        )
        return normalized.flatten(-2, -1)
