# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Guard ``vllm._custom_ops.topk_softmax`` against constant logit shift
#       overflow on MetaX mcoplib (MetaX-MACA/vLLM-metax#404).
#
#       Adding a constant row shift >= +80 (e.g. +96) causes unshifted expf()
#       overflow in affected mcoplib builds, silently returning all-NaN weights
#       and all-zero expert IDs without raising an exception.
#
#       On the first eager non-compiling call we probe the native kernel once
#       on a [1, 256] +96-shifted BF16 tensor. If the underlying mcoplib build
#       is cleanly verified as fixed, this patch self-deactivates with zero
#       runtime overhead. Otherwise it subtracts the finite row maximum before
#       invoking the native kernel (mathematically invariant for softmax and
#       argtopk, safe for -inf rows, FakeTensor/torch.compile, CUDA graph
#       capture, and 5/6/7-arg or keyword callers across vLLM 0.30-0.35).
#
# Affected versions: Verified on MetaX C550 with vLLM 0.30.0 / mcoplib 0.4.15 (#404); compatible across vLLM 0.30-0.35.
# Remove at: Once all supported mcoplib builds subtract row_max internally.
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import torch
import vllm._custom_ops as _custom_ops

from vllm_metax.patch.utils import patch

_original_topk_softmax = _custom_ops.topk_softmax
_NEEDS_ROW_CENTERING: bool | None = None


def _is_fake_or_compiling(t: torch.Tensor) -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and callable(getattr(compiler, "is_compiling", None)):
        if compiler.is_compiling():
            return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor

        if isinstance(t, FakeTensor):
            return True
    except Exception:
        pass
    return False


def _probe_needs_centering(device: torch.device) -> bool | None:
    """One-time eager probe reproducing MetaX-MACA/vLLM-metax#404.

    Returns:
      - ``True`` if overflow/ID corruption is reproduced (needs centering).
      - ``False`` ONLY if the probe runs cleanly and passes exact verification.
      - ``None`` if probing cannot complete (caller must NOT cache ``False``).
    """
    try:
        x = torch.zeros((1, 256), device=device, dtype=torch.bfloat16)
        x[:, 246:254] = torch.arange(1, 9, device=device, dtype=torch.bfloat16)
        y = x + 96.0
        weights = torch.empty((1, 8), device=device, dtype=torch.float32)
        ids = torch.empty((1, 8), device=device, dtype=torch.int32)
        tok_ids = torch.empty_like(ids)
        _original_topk_softmax(weights, ids, tok_ids, y, True)
        ok = bool(
            torch.isfinite(weights).all().item()
            and int(ids[0, 0].item()) == 253
            and int(ids[0, 7].item()) == 246
        )
        return not ok
    except Exception:
        return None


def _safe_row_center(gating_output: torch.Tensor) -> torch.Tensor:
    if gating_output.numel() == 0:
        return gating_output
    row_max = gating_output.amax(dim=-1, keepdim=True)
    safe_shift = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    return gating_output - safe_shift


@patch("vllm._custom_ops", "topk_softmax")
def _patched_topk_softmax(*args: Any, **kwargs: Any) -> Any:
    global _NEEDS_ROW_CENTERING

    # Locate gating_output at positional index 3 or keyword "gating_output"
    # without assuming 5-, 6-, or 7-arg signature or topk_indices vs topk_ids kwarg names.
    in_kwargs = "gating_output" in kwargs
    gating_output: torch.Tensor | None = None
    if in_kwargs:
        gating_output = kwargs["gating_output"]
    elif len(args) >= 4:
        gating_output = args[3]

    if isinstance(gating_output, torch.Tensor) and gating_output.is_floating_point():
        needs = _NEEDS_ROW_CENTERING
        if needs is None:
            if (
                gating_output.is_cuda
                and not _is_fake_or_compiling(gating_output)
                and not torch.cuda.is_current_stream_capturing()
            ):
                probed = _probe_needs_centering(gating_output.device)
                if probed is not None:
                    _NEEDS_ROW_CENTERING = probed
                    needs = probed
                else:
                    needs = True
            else:
                needs = gating_output.is_cuda
        if needs:
            centered = _safe_row_center(gating_output)
            if in_kwargs:
                kwargs = dict(kwargs)
                kwargs["gating_output"] = centered
            else:
                args_list = list(args)
                args_list[3] = centered
                args = tuple(args_list)

    return _original_topk_softmax(*args, **kwargs)
