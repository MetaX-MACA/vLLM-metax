# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Opt into per-channel symmetric W8A8 INT8 lm_head projection for
#     large-vocabulary models (vocab >= 100,000) via mctlass cutlass_scaled_mm.
#     No upstream extension point exists inside LogitsProcessor._apply_head.
#
# Affected versions: vLLM 0.32.0 - 0.35.0 LogitsProcessor._apply_head.
#
# Remove at: Upstream exposes a quantized lm_head linear method or hook inside
#     LogitsProcessor._apply_head.
# -----------------------------------------------------------------------------

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_metax import envs as mx_envs
from vllm_metax.model_executor.layers.quantization import (
    _python_api_ops as mctlass_ops,
)
from vllm_metax.patch import patch

_MIN_W8A8_VOCAB_SIZE = 100_000

_original_apply_head = LogitsProcessor._apply_head


def _can_use_w8a8_lm_head(
    logits_processor: LogitsProcessor,
    lm_head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
) -> bool:
    if not mx_envs.VLLM_METAX_W8A8_LMHEAD:
        return False
    if (
        logits_processor.head_dtype is not None
        and logits_processor.head_dtype != hidden_states.dtype
    ):
        return False
    if not hidden_states.is_cuda or hidden_states.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return False
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.shape[0] < _MIN_W8A8_VOCAB_SIZE
        or weight.shape[0] % 16 != 0
        or weight.shape[1] % 16 != 0
    ):
        return False
    if embedding_bias is not None and (
        embedding_bias.dtype != hidden_states.dtype
        or embedding_bias.numel() != weight.shape[0]
    ):
        return False
    return True


def _get_or_quantize_lm_head_weight(
    lm_head: VocabParallelEmbedding,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    weight = lm_head.weight
    cache_key = (weight.data_ptr(), weight._version)
    if (
        hasattr(lm_head, "_mx_w8_q_t")
        and getattr(lm_head, "_mx_w8_weight_key", None) == cache_key
    ):
        return lm_head._mx_w8_q_t, lm_head._mx_w8_scale
    # Never run one-time weight quantization while capturing a CUDA graph.
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.no_grad():
        weight_fp32 = weight.detach().float()
        w_scale = (
            weight_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        ).to(torch.float32)
        w_q = torch.clamp(torch.round(weight_fp32 / w_scale), -128, 127).to(torch.int8)
        lm_head._mx_w8_q_t = w_q.t()
        lm_head._mx_w8_scale = w_scale
        lm_head._mx_w8_weight_key = cache_key
    return lm_head._mx_w8_q_t, lm_head._mx_w8_scale


@patch("vllm.model_executor.layers.logits_processor", "LogitsProcessor._apply_head")
def _apply_head(
    self: LogitsProcessor,
    lm_head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
) -> torch.Tensor:
    if not _can_use_w8a8_lm_head(self, lm_head, hidden_states, embedding_bias):
        return _original_apply_head(self, lm_head, hidden_states, embedding_bias)

    # /-------------------- MetaX Modification --------------------\
    quantized = _get_or_quantize_lm_head_weight(lm_head)
    if quantized is None:
        return _original_apply_head(self, lm_head, hidden_states, embedding_bias)
    w_q_t, w_scale = quantized
    orig_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, orig_shape[-1]).contiguous()
    x_q, x_s, _ = ops.scaled_int8_quant(flat)
    out = mctlass_ops.cutlass_scaled_mm(
        x_q,
        w_q_t,
        x_s,
        w_scale,
        hidden_states.dtype,
        bias=embedding_bias,
    )
    return out.reshape(*orig_shape[:-1], -1)
    # \-------------------- MetaX Modification --------------------/
