# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.forward_context import get_forward_context, is_forward_context_available

if TYPE_CHECKING:
    from vllm.distributed.eplb.eplb_state import EplbLayerState


def is_supported_step5_qknorm_cache_rotary(
    head_dim: int,
    rotary_pairs: int,
) -> bool:
    """Whether the native QKNorm+RoPE+cache kernel supports this RoPE shape."""
    if head_dim not in (64, 128, 192, 256):
        return False
    return 0 <= rotary_pairs <= head_dim // 2 and rotary_pairs % 4 == 0


def router_bias_func(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    router_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    nan_row_i_out: int = 0,
    indices_dtype: torch.dtype = torch.int32,
    sequence_parallel_rank: int = 0,
    eplb_state: "EplbLayerState | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Step5 biased top-k to ``mcoplib.op.router_bias_topk``."""
    del hidden_states
    if indices_dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "Step5 router indices_dtype must be torch.int32 or torch.int64, "
            f"got {indices_dtype}."
        )

    if router_bias is None:
        raise ValueError("Step5 router_bias must be provided.")

    try:
        from .step5_kernel.router_bias import router_bias_topk
    except ImportError as exc:
        raise RuntimeError(
            "Step5 MoE router top-k: `import mcoplib.op` failed, so "
            "router_bias_topk is unreachable and every MoE forward will "
            f"fail.\n"
            f"  cause: {type(exc).__name__}: {exc}\n"
            f"  call: gating_output={tuple(gating_output.shape)} "
            f"{gating_output.dtype} on {gating_output.device}, "
            f"router_bias={tuple(router_bias.shape)}, topk={topk}, "
            f"renormalize={renormalize}\n"
            '  Verify with: python -c "import mcoplib.op as o; '
            "print(o.__file__, hasattr(o, 'router_bias_topk'))\""
        ) from exc

    is_padding = None
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding

    return router_bias_topk(
        gating_output,
        router_bias,
        topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        nan_row_i_out=nan_row_i_out,
        indices_dtype=indices_dtype,
        is_padding=is_padding,
        token_offset=sequence_parallel_rank * gating_output.shape[0],
        eplb_state=eplb_state,
    )
