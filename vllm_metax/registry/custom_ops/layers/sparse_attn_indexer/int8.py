# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Custom Sparse Attention Indexer layers."""

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from vllm_metax.utils.deep_gemm import (
    int8_mqa_logits,
    int8_paged_mqa_logits,
)

from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm_metax.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.workspace import current_workspace_manager
from vllm.model_executor.layers.sparse_attn_indexer import (
    kv_cache_as_quant_view,
    _merge_dcp_topk_global,
)

from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.layers.sparse_attn_indexer import dcp_gather_kv_rows
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    get_indexer_topk,
)


def _gather_workspace_shapes_int8(
    total_seq_lens: int,
    head_dim: int,
    int8_dtype: torch.dtype,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace."""
    return (
        ((total_seq_lens, head_dim), int8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


@triton.jit
def _indexer_k_quant_and_cache_int8_kernel(
    k_ptr,
    kv_cache_int8_ptr,
    kv_cache_fp32_ptr,
    slot_mapping_ptr,
    head_dim,
    block_size,
    page_stride,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    token_idx = tl.program_id(0)
    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < head_dim
    values = tl.load(
        k_ptr + token_idx * head_dim + dim_offsets,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)

    absmax = tl.maximum(tl.max(tl.abs(values), axis=0), EPS)
    scale = absmax / 127.0
    quantized = tl.clamp(values / scale, -128.0, 127.0).to(tl.int8)

    slot = tl.load(slot_mapping_ptr + token_idx).to(tl.int64)
    valid = slot >= 0
    page = slot // block_size
    page_offset = slot % block_size

    value_offsets = page * page_stride + page_offset * head_dim + dim_offsets
    tl.store(
        kv_cache_int8_ptr + value_offsets,
        quantized,
        mask=valid & dim_mask,
    )

    scale_offset = (
        (page * page_stride + block_size * head_dim) // 4 + page_offset
    )
    tl.store(kv_cache_fp32_ptr + scale_offset, scale, mask=valid)


def _indexer_k_quant_and_cache_int8(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size: int,
    head_dim: int,
) -> None:
    """Quantize one INT8 scale group per indexer K row and insert it."""
    if k.ndim != 2 or k.shape[1] != head_dim:
        raise ValueError(f"Expected K [tokens, {head_dim}], got {tuple(k.shape)}")
    if k.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"INT8 indexer K must be BF16/FP16, got {k.dtype}")
    if not k.is_contiguous():
        raise ValueError("INT8 indexer K must be contiguous")
    if kv_cache.ndim != 3 or kv_cache.dtype != torch.uint8:
        raise ValueError(
            "INT8 indexer cache must be a uint8 [pages, block, width] tensor"
        )
    if quant_block_size != head_dim:
        raise ValueError(
            "INT8 indexer cache requires quant_block_size == head_dim, "
            f"got {quant_block_size} and {head_dim}"
        )
    if kv_cache.shape[-1] != head_dim + 4:
        raise ValueError(
            f"INT8 indexer cache width must be {head_dim + 4}, "
            f"got {kv_cache.shape[-1]}"
        )

    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return

    block_size = kv_cache.shape[1]
    page_stride = kv_cache.stride(0)
    _indexer_k_quant_and_cache_int8_kernel[(num_tokens,)](
        k,
        kv_cache.view(torch.int8),
        kv_cache.view(torch.float32),
        slot_mapping,
        head_dim,
        block_size,
        page_stride,
        BLOCK_D=triton.next_power_of_2(head_dim),
        EPS=1e-4,
        num_warps=1,
    )



@triton.jit
def _round_indexer_q_int8(x):
    return tl.where(x >= 0.0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


@triton.jit
def _quantize_indexer_q_int8(x, scale):
    q = _round_indexer_q_int8(x / scale)
    return tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)


# V2 indexer Q is [RoPE, NoPE], unlike the V4 [NoPE, RoPE] shared kernel.
@triton.jit
def _fused_indexer_q_rope_int8_quant_kernel(
    positions_ptr,
    q_ptr,
    q_stride0,
    q_stride1,
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    half_rot_dim: tl.constexpr,
    q_int8_ptr,
    q_int8_stride0,
    q_int8_stride1,
    head_dim: tl.constexpr,
    weights_ptr,
    weights_stride,
    softmax_scale,
    head_scale,
    weights_out_ptr,
    weights_out_stride,
    IS_NEOX: tl.constexpr,
):
    rot_dim: tl.constexpr = 2 * half_rot_dim
    nope_dim: tl.constexpr = head_dim - rot_dim
    tl.static_assert(nope_dim >= 0)

    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    position = tl.load(positions_ptr + token_idx)

    half_offsets = tl.arange(0, half_rot_dim)
    cache_base = cos_sin_cache_ptr + position * cos_sin_cache_stride
    cos = tl.load(cache_base + half_offsets).to(tl.float32)
    sin = tl.load(cache_base + half_rot_dim + half_offsets).to(tl.float32)

    q_base = q_ptr + token_idx * q_stride0 + head_idx * q_stride1
    if IS_NEOX:
        x_first = tl.load(q_base + half_offsets).to(tl.float32)
        x_second = tl.load(q_base + half_rot_dim + half_offsets).to(tl.float32)
    else:
        x_first = tl.load(q_base + half_offsets * 2).to(tl.float32)
        x_second = tl.load(q_base + half_offsets * 2 + 1).to(tl.float32)

    rotated_first = (x_first * cos - x_second * sin).to(tl.bfloat16).to(tl.float32)
    rotated_second = (x_second * cos + x_first * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(
        tl.max(tl.abs(rotated_first)),
        tl.max(tl.abs(rotated_second)),
    )

    nope_offsets = tl.arange(0, nope_dim)
    nope = tl.load(q_base + rot_dim + nope_offsets).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(nope)))
    q_scale = tl.where(amax > 0.0, amax / 127.0, 1.0)

    q_int8_base = (
        q_int8_ptr + token_idx * q_int8_stride0 + head_idx * q_int8_stride1
    )
    if IS_NEOX:
        tl.store(
            q_int8_base + half_offsets,
            _quantize_indexer_q_int8(rotated_first, q_scale),
        )
        tl.store(
            q_int8_base + half_rot_dim + half_offsets,
            _quantize_indexer_q_int8(rotated_second, q_scale),
        )
    else:
        tl.store(
            q_int8_base + half_offsets * 2,
            _quantize_indexer_q_int8(rotated_first, q_scale),
        )
        tl.store(
            q_int8_base + half_offsets * 2 + 1,
            _quantize_indexer_q_int8(rotated_second, q_scale),
        )
    tl.store(
        q_int8_base + rot_dim + nope_offsets,
        _quantize_indexer_q_int8(nope, q_scale),
    )

    weight = tl.load(
        weights_ptr + token_idx * weights_stride + head_idx
    ).to(tl.float32)
    tl.store(
        weights_out_ptr + token_idx * weights_out_stride + head_idx,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_int8_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox_style: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse DeepSeek V2 indexer Q RoPE, INT8 quantization, and weight scaling."""
    if positions.ndim != 1 or q.ndim != 3 or cos_sin_cache.ndim != 2:
        raise ValueError("fused indexer Q expects 1-D positions and 2-D/3-D tensors")
    if q.shape[-1] != 128 or cos_sin_cache.shape[-1] != 64:
        raise ValueError(
            "fused indexer Q requires head_dim=128 and rope_dim=64, "
            f"got {q.shape[-1]} and {cos_sin_cache.shape[-1]}"
        )

    q_int8 = torch.empty_like(q, dtype=torch.int8)
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    _fused_indexer_q_rope_int8_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        cos_sin_cache.shape[-1] // 2,
        q_int8,
        q_int8.stride(0),
        q_int8.stride(1),
        q.shape[-1],
        weights,
        weights.stride(0),
        softmax_scale,
        head_scale,
        weights_out,
        weights_out.stride(0),
        IS_NEOX=is_neox_style,
        num_warps=1,
    )
    return q_int8, weights_out



@eager_break_during_capture
def sparse_attn_indexer_int8(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata

    # ----------------------------------------------
    # Metax Note: we use int8 here
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes_int8(
            total_seq_lens, head_dim, torch.int8
        )
        profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ]
        if use_pcp and dcp_world_size > 1:
            # The PCP+DCP path takes an all-gather destination and a
            # de-interleaved result.
            gather_spec = _gather_workspace_shapes_int8(
                total_seq_lens, head_dim, torch.int8
            )
            profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)

        # Dummy allocation to simulate for peak logits tensor memory during inference.
        # INT8 elements so elements == bytes
        max_logits_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_int8_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 and INT8
    # paths fold the Q scale into `weights`.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        # MTP draft decodes are replicated and use an unexpanded slot mapping.
        if use_pcp and num_tokens > k.shape[0]:
            num_tokens //= get_pcp_group().world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert k is not None, "must set skip_k_cache_insert=True for k is None"
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            use_pcp,
        )
        assert scale_fmt == "int8"
        _indexer_k_quant_and_cache_int8(
            k,
            kv_cache,
            slot_mapping_for_cache,
            quant_block_size,
            head_dim,
        )

    # The indexer and main MLA may classify the same short extend differently
    # because they use independent decode thresholds. Only the main MLA route
    # can determine whether the top-k indices will be consumed.
    if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            prefill_metadata = getattr(mla_metadata, "prefill", None)
            if (
                getattr(prefill_metadata, "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Deliberately leave the buffer untouched. Dense MHA does not
                # consume top-k indices for this batch; clearing it would be
                # unnecessary work.
                return topk_indices_buffer

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None

        # Get the full shared workspace buffers once (will allocate on first use).
        # INT8 prefill gather exposes separate value and FP32-scale workspaces.
        # The paged source keeps the same data block-segregated: all values in
        # a page precede all scales.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes_int8(
            total_seq_lens, head_dim, torch.int8
        )
        # PCP + DCP needs two more pairs: the rank-major all-gather destination
        # and the de-interleaved result.
        pcp_chunks = [
            (c, c.pcp_deinterleave_idx)
            for c in prefill_metadata.chunks
            if c.pcp_deinterleave_idx is not None
        ]
        gather_specs: list[tuple[tuple[int, int], torch.dtype]] = []
        if pcp_chunks:
            gathered_rows = max(
                dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
            )
            deinterleaved_rows = max(idx.shape[0] for _, idx in pcp_chunks)
            for rows in (gathered_rows, deinterleaved_rows):
                gather_specs.extend(
                    _gather_workspace_shapes_int8(rows, head_dim, torch.int8)
                )
        k_quant_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
            *gather_specs,
        )
        for chunk in prefill_metadata.chunks:
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

            # PCP + DCP KV all-gather.
            deinterleave_idx = chunk.pcp_deinterleave_idx
            if deinterleave_idx is not None:
                # local_total_seq_lens is the PCP-padded extent here, so every
                # rank contributes an identically shaped shard.
                gathered_values, gathered_scales, out_values, out_scales = gather_bufs
                shard = k_quant[: chunk.local_total_seq_lens]
                k_quant = dcp_gather_kv_rows(
                    shard, deinterleave_idx, gathered_values, out_values
                )
                k_scale = dcp_gather_kv_rows(
                    k_scale[: chunk.local_total_seq_lens],
                    deinterleave_idx,
                    gathered_scales,
                    out_scales,
                )

            q_slice = q_quant[chunk.token_start : chunk.token_end]
            q_scale_slice = (  # noqa: F841
                q_scale[chunk.token_start : chunk.token_end]
                if q_scale is not None
                else None
            )
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]

            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(torch.int8)
                    k_quant_cast = k_quant.view(torch.int8)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
                logits = int8_mqa_logits(
                    # --------------------------------------
                    # Note(Metax): int8_mqa_logits only support int8
                    q_slice_cast,
                    (k_quant_cast, k_scale_cast),
                    weights[chunk.token_start : chunk.token_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    clean_logits=False,
                )
                num_rows = logits.shape[0]
                if candidate_blocks is not None:
                    # Two-level selection (v4.1): the candidate source
                    # publishes its top blocks; later indexers mask their
                    # scores to them. Both before the row top-k.
                    chunk_candidates = candidate_blocks[
                        chunk.token_start : chunk.token_end
                    ]
                    if candidate_write:
                        _select_candidate_blocks(
                            logits,
                            cu_seqlen_ks,
                            cu_seqlen_ke,
                            chunk_candidates.shape[1],
                            candidate_block_size,
                            chunk_candidates,
                        )
                    else:
                        _apply_candidate_mask(
                            logits,
                            cu_seqlen_ks,
                            cu_seqlen_ke,
                            chunk_candidates,
                            candidate_block_size,
                        )
                ops.top_k_per_row_prefill(
                    logits,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )

            if deinterleave_idx is None:
                # Under the PCP path the top-k already ran over the whole
                # context.
                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=chunk.cu_seqlen_ks,
                )

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, False)
        decode_lens = decode_metadata.decode_lens
        if num_decode_tokens == 0:
            padded_q_quant_decode_tokens = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
            padded_q_scale = (
                q_scale[:1].reshape(1, 1, *q_scale.shape[1:])
                if q_scale is not None
                else None
            )
        elif decode_metadata.requires_padding:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens).
            # FP8 Q is float8_e4m3fn (pack_seq_triton's fp32 pad path is OK —
            # downstream context_lens masks stale slots). MXFP4 Q is two
            # uint8 tensors (values + ue8m0 scales) — use the dedicated uint8
            # packer with pad_byte=0 so padded slots dequantize to 0 and
            # can't produce NaN/Inf in the logits kernel.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None  # noqa: F841
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        logits = int8_paged_mqa_logits(
            # --------------------------------------
            # Note(Metax): int8_paged_mqa_logits only support int8
            padded_q_quant_cast,
            kv_cache,
            weights[:num_padded_tokens],
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=False,
            indices=decode_metadata.indices,
        )
        num_rows = logits.shape[0]
        if candidate_blocks is not None:
            # Two-level selection (v4.1) on the decode logits; columns are
            # request-local compressed positions. seq_lens is (B, next_n)
            # for native spec decode (per-row effective lens) and (B, 1)
            # otherwise.
            vis = seq_lens.reshape(-1)
            row_repeat = next_n if vis.numel() != num_rows else 1
            vis = vis[:num_rows]
            decode_candidates = candidate_blocks[:num_rows]
            if candidate_write:
                _select_candidate_blocks(
                    logits,
                    None,
                    vis,
                    decode_candidates.shape[1],
                    candidate_block_size,
                    decode_candidates,
                    row_repeat,
                )
            else:
                _apply_candidate_mask(
                    logits,
                    None,
                    vis,
                    decode_candidates,
                    candidate_block_size,
                    row_repeat,
                )
        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        # The backend comes from the layer (config is only readable at model
        # construction); dispatchers are cached per backend.
        get_indexer_topk(topk_backend)(
            logits,
            seq_lens,
            next_n,
            topk_indices,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )

        if decode_metadata.global_seq_lens is not None:
            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
            )

        if decode_metadata.requires_padding:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer


def sparse_attn_indexer_int8_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="mx_sparse_attn_indexer_int8",
    op_func=sparse_attn_indexer_int8,
    mutates_args=["topk_indices_buffer", "candidate_blocks"],
    fake_impl=sparse_attn_indexer_int8_fake,
    dispatch_key=current_platform.dispatch_key,
)
