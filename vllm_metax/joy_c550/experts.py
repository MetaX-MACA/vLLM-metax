# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

"""Only the C550 TP4 target's shared experts are eligible."""

import torch
from vllm import _custom_ops as ops
from .jt_scope import current
from .shared import prepare, shared_gate
from .swiglu import swiglu
from .act_exact import prepare as prepare_i8


@torch.library.custom_op("jt_moe::shared_down", mutates_args=())
def shared_down(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.shape[1] == 256 and x.dtype == torch.bfloat16
    if 0 < x.shape[0] <= 48 and x.is_contiguous():
        q, qs = swiglu(x)
    else:
        a = x.new_empty((x.shape[0], 128))
        torch.ops._C.silu_and_mul(a, x.contiguous())
        q, qs, _ = ops.scaled_int8_quant(a)
    from vllm_metax.model_executor.layers.quantization import _python_api_ops as mm

    return mm.cutlass_scaled_mm(
        q, w, scale_a=qs, scale_b=s, out_dtype=x.dtype, bias=None
    )


@shared_down.register_fake
def _down_meta(x, w, s):
    return x.new_empty((x.shape[0], 2048))


@torch.library.custom_op("jt_moe::gate", mutates_args=())
def gate(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    if (
        x.ndim == 2
        and 0 < x.shape[0] <= 48
        and x.shape[1] == 2048
        and g.shape == (x.shape[0], 1)
        and x.dtype == g.dtype == torch.bfloat16
        and x.is_contiguous()
        and g.is_contiguous()
        and x.device == g.device
    ):
        return shared_gate(x, g)
    return torch.sigmoid(g) * x


@gate.register_fake
def _gate_meta(x, g):
    return torch.empty_like(x)


def attach(model):
    for layer in model.modules():
        if type(layer).__name__ != "Qwen2MoeMLP" or layer.expert_gate is None:
            continue
        p = layer.down_proj
        backend = getattr(getattr(p, "scheme", None), "kernel", None)
        w = getattr(p, "weight", None)
        if w is None or w.device.type != "cuda":
            continue
        prepare(w.device)
        layer._jt_gate = True
        if type(backend).__name__ != "MctlassScaledMMLinearKernel":
            continue
        wq, ws, i_s, i_zp, adj = backend._get_layer_params(p)  # type: ignore[union-attr]
        if (
            p.reduce_results
            or p.bias is not None
            or not p.input_is_parallel
            or any(x is not None for x in (i_s, i_zp, adj))
            or wq is not w
            or wq.dtype != torch.int8
            or wq.shape != (128, 2048)
            or ws is not p.weight_scale
            or ws.dtype != torch.float32
            or ws.numel() != 2048
        ):
            continue
        prepare_i8(w.device)
        layer._jt_down = True


@torch.library.custom_op("jt_moe::shared_up", mutates_args=())
def shared_up(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    q, qs, z = ops.scaled_int8_quant(x.contiguous())
    assert z is None
    slot = current(x)
    if slot is not None:
        slot[2] = (q, qs)
    from vllm_metax.model_executor.layers.quantization import _python_api_ops as mm

    return mm.cutlass_scaled_mm(
        q, w, scale_a=qs, scale_b=s, out_dtype=x.dtype, bias=None
    )


@shared_up.register_fake
def _meta(x, w, s):
    return x.new_empty((x.shape[0], 256))


def enable(model):
    for m in model.modules():
        if not getattr(m, "_jt_down", False):
            continue
        p = m.gate_up_proj
        k = getattr(getattr(p, "scheme", None), "kernel", None)
        if type(k).__name__ != "MctlassScaledMMLinearKernel":
            continue
        w, s, i, z, adj = k._get_layer_params(p)  # type: ignore[union-attr]
        if (
            p.gather_output
            or p.bias is not None
            or w is not p.weight
            or s is not p.weight_scale
            or any(t is not None for t in (i, z, adj))
            or w.shape != (2048, 256)
            or w.dtype != torch.int8
            or s.dtype != torch.float32
            or s.numel() != 256
        ):
            continue
        m._jt_share_input = True
