# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch

from vllm_metax.models.glm5next.metax.ops.kpool_compress import (
    kpool_decode_update_and_maybe_write_cache_batched,
)
from vllm_metax.utils.deep_gemm import (
    bf16_mqa_logits,
    bf16_paged_mqa_logits,
    fp8_mqa_logits,
    fp8_paged_mqa_logits,
    int8_mqa_logits,
    int8_paged_mqa_logits,
)
from vllm_metax.models.glm5next.metax.kpool_bf16 import (
    gather_paged_k_bf16,
    kpool_compress_insert_bf16,
    kpool_decode_update_and_maybe_write_cache_bf16,
)
from vllm_metax.models.glm5next.metax.kpool_int8 import (
    kpool_compress_insert_int8,
    kpool_decode_update_and_maybe_write_cache_int8,
)


def kpool_decode_update(
    kv_cache: torch.Tensor,
    tail_kv_cache: torch.Tensor,
    tail_slot_mapping: torch.Tensor,
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
    head_dim: int,
    *,
    query_dtype: torch.dtype,
    round_fp8_scale: bool,
) -> None:
    """Update the BF16 tail and write completed pools in the indexer format."""
    args = (
        kv_cache,
        tail_kv_cache,
        tail_slot_mapping,
        key,
        slot_score,
        ape,
        slot_mapping,
        positions,
        pool_size,
        head_dim,
    )
    if query_dtype in (torch.bfloat16, torch.float16):
        kpool_decode_update_and_maybe_write_cache_bf16(*args)
    elif query_dtype == torch.int8:
        kpool_decode_update_and_maybe_write_cache_int8(*args)
    else:
        kpool_decode_update_and_maybe_write_cache_batched(
            *args, round_scale=round_fp8_scale
        )


def _mqa_logits_by_dtype(
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
) -> torch.Tensor:
    if isinstance(q, tuple):
        q, q_scale = q
        if q_scale is not None:
            raise NotImplementedError(
                "Scaled MXFP4 queries require FP8/FP4 logits dispatch"
            )
    if q.dtype in (torch.bfloat16, torch.float16):
        return bf16_mqa_logits(q, kv[0], weights, cu_seqlen_ks, cu_seqlen_ke)
    if q.dtype == torch.int8:
        return int8_mqa_logits(
            q,
            kv,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
        )
    return fp8_mqa_logits(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=clean_logits,
    )


def _paged_mqa_logits_by_dtype(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
) -> torch.Tensor:
    if q.dtype in (torch.bfloat16, torch.float16):
        return bf16_paged_mqa_logits(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=clean_logits,
        )
    if q.dtype == torch.int8:
        return int8_paged_mqa_logits(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=clean_logits,
        )
    return fp8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
    )
