# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project
#
# -----------------------------------------------------------------------------
# Note: Merged GDN QKVZ/BA input projection of the Qwen small-batch patches.
#     This module does not patch upstream symbols: it registers one custom op,
#     merges two weights per eligible GDN layer and marks that layer.
#
# Affected versions: vLLM 0.35.0
#
# Remove at: Upstream offers a per-layer fused projection hook, or the Qwen
#     small-batch patches are removed.
# -----------------------------------------------------------------------------

"""Keep two contiguous logical outputs in one buffer. Merge the matmul only at B=1."""

import torch
from torch.library import custom_op
import torch.nn.functional as F
from vllm_metax.model_executor.layers.fused_moe.act_exact import prepare


@custom_op("joyk234::packed_projection", mutates_args=())
def packed_projection(x: torch.Tensor, joint: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    if b == 1:
        return F.linear(x, joint).view(-1)
    out = torch.empty((b * 3088,), device=x.device, dtype=x.dtype)
    torch.mm(x, joint[:3072].t(), out=out[: b * 3072].view(b, 3072))
    torch.mm(x, joint[3072:].t(), out=out[b * 3072 :].view(b, 16))
    return out


@packed_projection.register_fake
def _fake(x, joint):
    return x.new_empty((x.shape[0] * 3088,))


def packed_pair(x, joint):
    n = x.shape[0]
    flat = packed_projection(x, joint)
    return flat[: n * 3072].view(n, 3072), flat[n * 3072 :].view(n, 16)


@torch.no_grad()
def prepare_model(model):
    for layer in model.modules():
        q = getattr(layer, "in_proj_qkvz", None)
        ba = getattr(layer, "in_proj_ba", None)
        if q is None or ba is None or getattr(layer, "tp_size", None) != 4:
            continue
        w = getattr(q, "weight", None)
        v = getattr(ba, "weight", None)
        if w is None or v is None:
            continue
        if (
            w.shape != (3072, 2048)
            or v.shape != (16, 2048)
            or w.dtype != torch.bfloat16
            or v.dtype != w.dtype
            or w.device != v.device
            or w.device.type != "cuda"
            or getattr(q, "bias", None) is not None
            or getattr(ba, "bias", None) is not None
        ):
            continue
        joint = torch.cat((w.detach(), v.detach()), dim=0)
        # Rebind the static inference parameters to adjacent views to avoid a duplicate bank.
        w.data = joint[:3072]
        v.data = joint[3072:]
        layer.register_buffer("_joyk234_joint", joint, persistent=False)
        prepare(w.device)
