# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from functools import cache

import torch
from vllm.utils.deep_gemm import _import_deep_gemm
from vllm_metax.utils.deep_gemm import _lazy_init, _missing


@cache
def _region_op(name: str):
    _lazy_init()
    return getattr(_import_deep_gemm(), name, None)


def fp8_paged_region_indexer_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    mean_cache: torch.Tensor,
    block_table: torch.Tensor,
    table_idx: torch.Tensor | None,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    row_starts: torch.Tensor | None = None,
    q_len: int = 1,
    valid_tokens: torch.Tensor | None = None,
    backend: str = "maca_c",
) -> None:
    impl = _region_op("fp8_paged_region_indexer_logits")
    if impl is None:
        _missing()
    impl(
        q,
        weights,
        mean_cache,
        block_table,
        table_idx,
        row_ends,
        out,
        row_starts=row_starts,
        q_len=q_len,
        valid_tokens=valid_tokens,
        backend=backend,
    )


def fp8_region_indexer_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    out: torch.Tensor,
    clean_logits: bool = False,
) -> None:
    impl = _region_op("fp8_region_indexer_logits")
    if impl is None:
        raise NotImplementedError(
            "deep_gemm fp8_region_indexer_logits is unavailable in this build"
        )
    return impl(
        q,
        kv,
        weights,
        cu_seq_len_k_start,
        cu_seq_len_k_end,
        out,
        clean_logits=clean_logits,
    )


def has_fp8_region_indexer_logits() -> bool:
    return _region_op("fp8_region_indexer_logits") is not None


def has_fp8_paged_region_indexer_logits() -> bool:
    return _region_op("fp8_paged_region_indexer_logits") is not None


def support_fp8_mma() -> bool:
    try:
        from deep_gemm._common import support_fp8_mma as _support_fp8_mma
    except ImportError:
        return False
    return bool(_support_fp8_mma())


def fp32_indexer_topk_selector_region_pack(
    scores,
    length,
    topk,
    q_positions,
    block_table,
    cu_seqlens_row,
    max_seq_len=None,
):
    impl = _region_op("fp32_indexer_topk_selector_region_pack")
    if impl is None:
        _missing()
    pack_args = {"backend": "maca_c"}
    if max_seq_len is not None:
        pack_args["max_seq_len"] = max_seq_len
    return impl(
        scores,
        length,
        topk,
        q_positions,
        block_table,
        cu_seqlens_row,
        **pack_args,
    )


@cache
def mqa_logits_use_mx_scales() -> bool:
    """Whether the target MQA kernels require MX-scaled inputs.

    MACA keeps the installed DeepGEMM FP8/INT8 contracts; the target's SM100
    MX-scale path is not a CUDA capability proxy for MACA.
    """
    return False
