# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

"""Fuse the small shared-expert gate, preserving the exact BF16 sigmoid result."""

import torch
from vllm.triton_utils import tl, triton

_tables = {}


def prepare(device):
    if device not in _tables:
        domain = (
            torch.arange(65536, device=device, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        _tables[device] = torch.sigmoid(domain)
    return _tables[device]


@triton.jit
def _shared_gate(X, G, Y, Table, Width: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * T + tl.arange(0, T)
    code = tl.load(G + row).to(tl.uint16, bitcast=True).to(tl.int32)
    gate = tl.load(Table + code).to(tl.float32)
    val = tl.load(X + row * Width + i).to(tl.float32)
    # A zero gate must retain the BF16 sign of a negative activation.
    sign = val.to(tl.uint32, bitcast=True) >> 16
    mag = (tl.abs(val) * gate).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    result = (mag | (sign & 32768)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Y + row * Width + i, result)


def shared_gate(x, gate, t=256, warps=1):
    y = torch.empty_like(x)
    _shared_gate[(len(x), 2048 // t)](
        x, gate, y, prepare(x.device), 2048, t, num_warps=warps
    )
    return y
