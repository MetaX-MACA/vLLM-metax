# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

"""One-shot shared -> routed W8A8 activation reuse inside a single vLLM MoE call."""

from threading import local
from functools import wraps
import torch

_state = local()


def eligible(x):
    return (
        x.ndim == 2
        and x.shape[1] == 2048
        and 0 < x.shape[0] <= 48
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
    )


def same(x, y):
    return (
        y is not None
        and x.dtype == y.dtype
        and x.device == y.device
        and x.shape == y.shape
        and x.stride() == y.stride()
        and x.is_contiguous()
        and x.data_ptr() == y.data_ptr()
    )


def scoped(fn):
    @wraps(fn)
    def apply(
        self,
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids=None,
        shared_experts_overlapping=False,
        hidden_states_scale=None,
    ):
        slot = None
        if (
            not shared_experts_overlapping
            and eligible(hidden_states)
            and same(hidden_states, shared_experts_input)
        ):
            slot = [hidden_states, torch.cuda.current_stream().cuda_stream, None]
        prev = getattr(_state, "slot", None)
        _state.slot = slot
        try:
            return fn(
                self,
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                shared_experts_overlapping,
                hidden_states_scale,
            )
        finally:
            _state.slot = prev

    return apply


def current(x):
    slot = getattr(_state, "slot", None)
    if (
        slot is not None
        and same(x, slot[0])
        and torch.cuda.current_stream().cuda_stream == slot[1]
    ):
        return slot
    return None


def consume(x):
    slot = current(x)
    if slot is not None:
        result, slot[2] = slot[2], None
        return result
    return None
