# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

"""Local INT8 Top-8 assignment for 256 experts. Return None for native routing."""

import ctypes as ct
import os
from pathlib import Path

import torch

_SMALL = frozenset((1, 2, 3, 4, 6, 8, 9))
_EXTENDED = os.getenv("JOY_EXPERIMENT_PREFILL_ALIGN", "0") == "1"
_lib = ct.CDLL(str(Path(__file__).with_name("libjoy_routing.so")))
_ptr = ct.c_void_p
_lib.assign_local.argtypes = [_ptr, _ptr, _ptr, _ptr, ct.c_int, _ptr]
_lib.assign_local.restype = ct.c_int
_lib.launch.argtypes = [_ptr, ct.c_int, ct.c_int, _ptr, _ptr, _ptr, _ptr]
_lib.launch.restype = ct.c_int


def select(rows, block):
    if block == 16 and rows in _SMALL:
        return "buckets"
    if _EXTENDED and block in (16, 32) and 1 <= rows <= 192:
        return "histogram"
    return None


def assign(ids, rows, block):
    mode = select(rows, block)
    if (
        mode is None
        or ids.shape != (rows, 8)
        or ids.dtype != torch.int32
        or not ids.is_cuda
        or not ids.is_contiguous()
        or ids.device.index != torch.cuda.current_device()
    ):
        return None
    pairs = ids.numel()
    size = pairs + min(pairs, 256) * (block - 1)
    out = tuple(ids.new_empty((n,)) for n in (size, (size + block - 1) // block, 1))
    ptrs = [t.data_ptr() for t in out]
    stream = torch.cuda.current_stream(ids.device).cuda_stream
    if mode == "buckets":
        rc = _lib.assign_local(ids.data_ptr(), *ptrs, rows, stream)
    else:
        rc = _lib.launch(ids.data_ptr(), pairs, block, *ptrs, stream)
    if rc:
        raise RuntimeError(f"C550 {mode} launch failed: {rc}")
    return out
