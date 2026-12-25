# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

from pathlib import Path
import numpy as np
import torch
from vllm.triton_utils import tl, triton

_tables = {}


def prepare(device):
    device = torch.device(device)
    if device not in _tables:
        with np.load(Path(__file__).with_name("act_native_tables.npz")) as data:
            _tables[device] = tuple(
                torch.from_numpy(data[k].copy()).to(device)
                for k in ("gate", "scale", "pattern", "q")
            )
    return _tables[device]


@triton.jit
def _fused(X, Out, S, Gate, Scale, Pid, Table, H: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, H)
    gate = tl.load(X + row * 2 * H + i).to(tl.uint16, bitcast=True).to(tl.int32)
    up = tl.load(X + row * 2 * H + H + i).to(tl.float32)
    act = (
        (tl.load(Gate + gate) * up)
        .to(tl.bfloat16)
        .to(tl.uint16, bitcast=True)
        .to(tl.int32)
    )
    mag = act & 32767
    peak = tl.max(tl.where(mag > 0x7F80, 0, mag), 0)
    pattern = tl.load(Pid + peak)
    scale = tl.load(Scale + peak)
    gap = (peak >> 7) - (mag >> 7)
    offset = (
        pattern * 2304
        + ((act >> 15) * 9 + tl.maximum(0, tl.minimum(gap, 8))) * 128
        + (mag & 127)
    )
    val = tl.load(Table + offset)
    tl.store(Out + row * H + i, tl.where((gap > 8) | (mag > 0x7F80), 0, val))
    tl.store(S + row, scale)


def fused(x):
    n = x.numel() // 256
    q = torch.empty((n, 128), dtype=torch.int8, device=x.device)
    s = torch.empty((n, 1), dtype=torch.float32, device=x.device)
    _fused[(n,)](x, q, s, *prepare(x.device), 128, num_warps=1)
    return q, s
