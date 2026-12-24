# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

import torch
from vllm.triton_utils import tl, triton
from .act_exact import prepare


@triton.jit
def _swiglu_i8(X, Out, S, Scale, Pid, Table):
    row = tl.program_id(0)
    i = tl.arange(0, 128)
    gate = tl.load(X + row * 256 + i).to(tl.float32)
    up = tl.load(X + row * 256 + 128 + i).to(tl.float32)
    act = gate * tl.sigmoid(gate)
    val = (act * up).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    mag = val & 32767
    peak = tl.max(tl.where(mag > 0x7F80, 0, mag), 0)
    scale = tl.load(Scale + peak)
    pattern = tl.load(Pid + peak)
    gap = (peak >> 7) - (mag >> 7)
    offset = (
        pattern * 2304
        + ((val >> 15) * 9 + tl.maximum(0, tl.minimum(gap, 8))) * 128
        + (mag & 127)
    )
    quant = tl.load(Table + offset)
    tl.store(Out + row * 128 + i, tl.where((gap > 8) | (mag > 0x7F80), 0, quant))
    tl.store(S + row, scale)


def swiglu(x):
    y = x.new_empty((len(x), 128), dtype=torch.int8)
    s = x.new_empty((len(x), 1), dtype=torch.float32)
    _, scale, pid, table = prepare(x.device)
    _swiglu_i8[(len(x),)](x, y, s, scale, pid, table, num_warps=1)
    return y, s
