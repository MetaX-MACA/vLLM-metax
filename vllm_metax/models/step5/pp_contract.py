# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pipeline-parallel tensor contracts for Step5."""

import torch


def cast_step5_pp_intermediate(
    hidden_states: torch.Tensor, expected_dtype: torch.dtype
) -> torch.Tensor:
    """Return a PP intermediate with the dtype of its receive buffer.

    Step5 may keep the residual stream in FP32 internally. vLLM's PP receive
    buffer is allocated from the activation dtype supplied by the runner, so
    the tensor crossing a PP boundary must use that same dtype.
    """
    if hidden_states.dtype == expected_dtype:
        return hidden_states
    return hidden_states.to(expected_dtype)
