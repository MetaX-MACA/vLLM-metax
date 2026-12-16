# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    current_stream,
    is_quantized_kv_cache,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroup,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    request_row_bounds,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    reshape_attn_output_for_spec_decode,
    reshape_query_for_spec_decode,
    split_prefill_chunks,
)
from vllm_metax.v1.attention.ops.flashmla import (
    FlashMLASchedMeta,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.workspace import current_workspace_manager
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

if TYPE_CHECKING:
    from vllm_metax.models.deepseek_v2 import Indexer

logger = init_logger(__name__)

# For FP8 sparse attention we have two implementations:
# 1. Mixed batch mode: use the FP8 decode kernel for both prefill and decode this is
#    done by treating all tokens as single batch.
# 2. Separate prefill and decode mode: use the BF16 prefill kernel for prefill
#    (upconverting the FP8 cache to BF16 then calling the prefill kernel) and using
#    the FP8 decode kernel for decode.
# Currently we use #1 when the number of heads per rank is low (i.e. TP) since the BF16
# prefill kernel requires padding the number of heads to 128 while the decode does not
# so when the per-rank head count is below MIN_HEADS_FOR_BF16_PREFILL we use the mixed
# batch mode (#1).
MIN_HEADS_FOR_BF16_PREFILL = 32

"""
NOTE: FlashMLA Sparse uses an fp8 cache with the following format

For DeepSeek V3.2, in the "FP8 with scale" format, each token's KV cache is 656
Bytes, structured as:
-   **First 512 bytes:** The "quantized NoPE" part, containing 512
    `float8_e4m3` values.
-   **Next 16 bytes:** Scale factors, containing 4 `float32` values.
    The first `float32` is the scale for the first 128 `float8_e4m3` values,
    the second for the next 128, and so on.
-   **Last 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.

For DeepSeek V4, in the "FP8 with scale" format, each token's KV cache is 584
Bytes, structured as:
-   **First 448 bytes:** The "quantized NoPE" part, containing 448
    `float8_e4m3` values.
-   **Next 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.
-   **Last 8 bytes:** Scale factors, containing 7 `ue8m0` values + 1B pad.
    The first `ue8m0` is the scale for the first 64 `float8_e4m3` values,
    the second for the next 64, and so on.

For DeepSeek V4.1, each token's KV cache is 528 Bytes, structured as:
-   **First 512 bytes:** all 512 dims as `float8_e4m3`. Unlike V4 the 64 RoPE
    dims are quantized too, so there is no `bfloat16` part.
-   **Last 16 bytes:** Scale factors, containing 16 `ue8m0` values, one per 32
    consecutive `float8_e4m3` values (i.e. MXFP8).

The V4 and V4.1 records are not laid out token-by-token within a page: a page
holds all its data rows first and all its scale rows after, so a page is
`block_size * bytes_per_token` bytes rounded up to the decode kernel's TMA
stride (576 B for V4, 512 B for V4.1).

In the "nvfp4_ds_mla" format (SM100 only, DeepSeek V3.2 geometry), each
token's KV cache is 352 Bytes, structured as:
-   **First 256 bytes:** 512 `e2m1` NoPE values packed 2/byte (low nibble =
    even element).
-   **Next 64 bytes:** 64 `float8_e4m3` RoPE values. These carry no scale
    factor: `e4m3`'s 4 exponent bits span the RoPE magnitude range unaided.
-   **Last 32 bytes:** 32 `float8_e4m3` NoPE scale factors, one per 16
    elements, stored permuted (an 8x4 -> 4x8 transpose: the scale for element
    block `s` lives at byte `8 * (s & 3) + (s >> 2)`) so that the 8 scales one
    FlashMLA dequant thread needs are contiguous. See the layout comment in
    `csrc/cache_kernels.cu`.

"""

# Quantized DS-MLA cache formats served by the FP8/NVFP4 sparse decode kernel
# path (as opposed to the plain bf16 cache). FlashMLA infers which of these the
# cache holds from its bytes-per-token, so nothing else needs to be passed down.
QUANTIZED_DS_MLA_CACHE_FORMATS: frozenset[str] = frozenset({"fp8_ds_mla"})


# RoPE dims in an fp8_ds_mla row (the bf16 tail of the 656B layout).
FP8_DS_MLA_ROPE_DIM = 64


def _fp8_kv_pages(
    kv_cache: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, int | None]:
    """The cache as the fp8 kernel's 64-token pages, and the block stride in
    rows when a block spans several pages."""
    if block_size == 64:
        return kv_cache, None
    rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
    return rows.view(-1, 64, rows.shape[-1]), block_stride_rows


@register_backend(AttentionBackendEnum.FLASHMLA_SPARSE)
class MacaFlashMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
        # "int8",  # to be added in future when int8 support is ready
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # NOTE(metax): The installed MACA sparse FlashMLA kernel uses fixed 64-token pages.
        return [MultipleOf(64)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["FlashMLASparseMetadataBuilder"]:
        cache_dtype = get_current_vllm_config().cache_config.cache_dtype
        if cache_dtype in ("auto", "bfloat16"):
            return FlashMLASparseBF16MetadataBuilder
        return FlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["FlashMLASparseImpl"]:
        return FlashMLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V3.2: 512 NoPE + 64 RoPE = 576; GLM5Next NoPE: 512.
        return [576, 512]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: "CacheDType | None",
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if head_size == 512:
            # GLM5Next NoPE (qk_rope_head_dim == 0, kv_lora_rank == 512) has
            # head_size 512 and is served here on SM90, either by the direct
            # 512-wide bf16 cache or by the 576 fp8_ds_mla layout with a zero
            # RoPE slot (see FlashMLASparseImpl.q_head_size). Plain fp8,
            # SM100, and rope-carrying 512 models must fall through to
            # FlashInfer/TRITON.
            if kv_cache_dtype in (None, "auto", "bfloat16", "float16", "fp8_ds_mla"):
                # NoPE-512 is only correct for rope-free models.
                # Precedent for reading hf_text_config in supports_combination:
                # flashinfer_mla_sparse.py.
                from vllm.config import get_current_vllm_config

                vllm_config = get_current_vllm_config()
                if vllm_config.model_config is not None:
                    hf_text_config = vllm_config.model_config.hf_text_config
                    if getattr(hf_text_config, "qk_rope_head_dim", 64) != 0:
                        return (
                            "FLASHMLA_SPARSE supports head_size 512 only for "
                            "rope-free (NoPE) models"
                        )
            else:
                return (
                    "FLASHMLA_SPARSE supports head_size 512 only with bf16 or "
                    "fp8_ds_mla kv-cache on SM90 (NoPE), got "
                    f"kv_cache_dtype={kv_cache_dtype}, "
                    f"capability={device_capability}"
                )
        if kv_cache_dtype == "nvfp4_ds_mla":
            return (
                f"FLASHMLA_SPARSE does not support the {kv_cache_dtype} kv-cache "
                "dtype on Maca"
            )
        return None


def gathered_prefill_shards(
    row_req_idx: np.ndarray, row_shard_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Under PCP+DCP, group this rank's prefill rows by request and take each
    request's slice of this rank's KV shard.

    PCP gives a rank two adjacent chunk rows of a split prefill; they share
    one context, so the workspace holds it once. ``row_shard_rows`` is
    ``CommonAttentionMetadata.dcp_local_seq_lens_cpu_upper_bound``: the
    largest DCP shard of the whole request on every row, identical on every
    PCP rank, so the all-gather is shaped the same everywhere.

    Returns the request row bounds and, per request, its shard rows.
    """
    row_bounds = request_row_bounds(row_req_idx)
    shard_rows = row_shard_rows[row_bounds[:-1]].astype(np.int64)
    assert np.all(shard_rows > 0), (
        f"PCP+DCP prefill got an empty context: {shard_rows.tolist()}"
    )
    return row_bounds, shard_rows


@dataclass
class FlashMLASparseMetadata(SparseMLACommonMetadata):
    @dataclass
    class FP8KernelMetadata:
        scheduler_metadata: FlashMLASchedMeta
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor

    @dataclass
    class FP8SeparatePrefillDecode:
        @dataclass
        class Decode:
            seq_lens: torch.Tensor
            kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata"
            decode_query_len: int  # needed for reshape in spec decode

        @dataclass
        class Prefill:
            # Request ID for each token: -1 for decode tokens, request index
            # (0, 1, 2, ...) for prefill tokens.
            # Shape: [num_actual_tokens]
            request_ids: torch.Tensor

            # Workspace start offsets for all prefill requests
            # Shape: [num_prefill_reqs], adjusted in-place per chunk to be
            # 0-indexed within each chunk. Used to map prefill tokens to workspace
            # offsets in convert_logical_index_to_physical_index
            workspace_starts: torch.Tensor

            @dataclass
            class Chunk:
                """Metadata for a chunk of prefill requests.

                Prefill requests may be chunked to fit within the fixed workspace size.
                """

                tokens_slice: slice
                block_table: torch.Tensor
                req_start_idx: int
                workspace_starts: torch.Tensor
                chunk_tot_seqlen: int
                seq_lens: torch.Tensor | None = None

            chunks: list[Chunk]

        num_prefills: int = 0
        num_decodes: int = 0
        num_prefill_tokens: int = 0
        num_decode_tokens: int = 0

        decode: Decode | None = None
        prefill: Prefill | None = None

    fp8_extra_metadata: FP8SeparatePrefillDecode | FP8KernelMetadata | None = None
    fp8_use_mixed_batch: bool = False


@dataclass
class FlashMLASparseBF16Metadata(SparseMLACommonMetadata):
    """MetaX BF16-cache metadata, independent of the upstream FP8 schema.

    BF16 reads cache rows directly without FP8 upconversion. PCP+DCP alone
    needs chunks to gather the BF16 shards. Separate decode may flatten variable
    queries into token rows, while common metadata retains request counts.
    """

    @dataclass
    class GatherChunk:
        # Each request's local KV shard is packed once, even if PCP gives
        # that request two query segments. cu_seq_lens includes a sentinel.
        tokens_slice: slice
        block_table: torch.Tensor
        cu_seq_lens: torch.Tensor
        request_ids: torch.Tensor
        shard_rows: int

    # Only PCP+DCP prefills need a gathered workspace. Ordinary BF16
    # prefills still read zero-copy cache rows; no FP8 upconversion fields.
    pcp_prefill_chunks: list[GatherChunk] | None = None

    @dataclass
    class BF16KernelMetadata:
        scheduler_metadata: FlashMLASchedMeta
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor

    @dataclass
    class BF16SeparatePrefillDecode:
        @dataclass
        class Decode:
            seq_lens: torch.Tensor
            kernel_metadata: "FlashMLASparseBF16Metadata.BF16KernelMetadata"
            decode_query_len: int  # needed for reshape in spec decode

        num_prefills: int = 0
        num_decodes: int = 0
        num_prefill_tokens: int = 0
        num_decode_tokens: int = 0

        decode: Decode | None = None

    bf16_extra_metadata: BF16SeparatePrefillDecode | BF16KernelMetadata | None = None
    bf16_use_mixed_batch: bool = False
    # Refreshed by the producer on every invocation, including same-size batches.
    decode_group_padding: torch.Tensor | None = None


def get_prefill_workspace_size(vllm_config: VllmConfig) -> int:
    # Memory usage: factor * max_model_len * 576 * 2 bytes
    #   Example: DeepSeek-V3.2 with max_model_len=163840 and the default factor ->
    #            5 * 163840 * 576 * 2 = ~900 MB
    # This fits nicely below the typical MoE workspace size of >2GB so this is "free"
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor


class FlashMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[FlashMLASparseMetadata | FlashMLASparseBF16Metadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    require_uniform_decodes: ClassVar[bool] = True
    metadata_cls: type[FlashMLASparseMetadata | FlashMLASparseBF16Metadata] = (
        FlashMLASparseMetadata
    )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config

        num_q_heads = self.model_config.get_num_attention_heads(parallel_config)
        if current_platform.is_device_capability_family(100):
            threshold = {8: 128, 16: 128, 32: 128, 64: 256, 128: 1024}.get(
                num_q_heads, 1024
            )
        else:
            threshold = {16: 128, 32: 128, 64: 256, 128: 256}.get(num_q_heads, 256)
        self.use_hisparse = vllm_config.attention_config.hisparse_config is not None
        if self.use_hisparse:
            threshold = 1
        # Varlen decodes are safe under DCP: causality comes from the
        # indexer's top-k indices, not from the kernel metadata.
        self._init_reorder_batch_threshold(
            threshold,
            supports_spec_as_decode=True,
            supports_dcp_with_varlen=(parallel_config.cp_kv_cache_interleave_size == 1),
        )

        sm_count = num_compute_units(device.index)

        self.num_heads = self.model_config.get_num_attention_heads(parallel_config)
        # FP8 decode kernel only supports h_q = 64 or 128, so we need to pad
        self.fp8_decode_padded_heads = (
            FlashMLASparseImpl._compute_fp8_decode_padded_heads(self.num_heads)
        )

        self.use_fp8_kv_cache = (
            cache_config.cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS
        )
        self.use_bf16_kv_cache = cache_config.cache_dtype in ("auto", "bfloat16")
        # self.use_int8_kv_cache = cache_config.cache_dtype == "int8"
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        # Variable-length BF16 decode flattens [request, query] to one
        # single-query batch row per token. FP8 keeps uniform request rows.
        max_decode_rows = (
            max(max_num_seqs, vllm_config.scheduler_config.max_num_batched_tokens)
            if self.use_bf16_kv_cache
            else max_num_seqs
        )
        # Shape: [max_num_seqs], all elements = topk_tokens (constant for full-CG)
        self.topk_tokens_tensor = torch.full(
            (max_num_seqs,), self.topk_tokens, device=device, dtype=torch.int32
        )
        # Shape: [max_decode_rows], all elements = max_model_len.
        self.max_model_len_tensor = torch.full(
            (max_decode_rows,),
            self.model_config.max_model_len,
            device=device,
            dtype=torch.int32,
        )
        # this is ignored by `flash_mla_with_kvcache` if indices not None
        self.dummy_block_table = torch.empty(
            (max_decode_rows, 1), dtype=torch.int32, device=self.device
        )

        # Equation taken from FlashMLA/csrc/api/sparse_decode.h
        # For sparse FP8 decode, the formula depends on architecture:
        # - SM90 (Hopper): num_sm_parts = num_sms / s_q / (h_q/64)
        # - SM100 (Blackwell head64/head64x2): num_sm_parts = num_sms / s_q
        # - SM100 (Blackwell head128): num_sm_parts = num_sms / s_q / 2
        # For max buffer size, use s_q = 1 (the case that produces largest output)
        # Use padded head count since that's what will be passed to the kernel
        h_q = self.fp8_decode_padded_heads
        if current_platform.is_device_capability_family(100):
            # SM100 head64 or head64x2 uses full SM count
            max_num_sm_parts = sm_count
        else:
            # SM90 uses h_q/64 divisor
            max_num_sm_parts = sm_count // max(1, h_q // 64)
        self.tile_scheduler_metadata_buffer = torch.empty(
            # TileSchedulerMetaDataSize = 8
            # see: FlashMLA/csrc/params.h
            (max_num_sm_parts, 8),
            dtype=torch.int32,
            device=device,
        )
        # Sized for per-request batching (num_decodes + 1)
        self.num_splits_buffer = torch.empty(
            (max_num_seqs + 1,),
            dtype=torch.int32,
            device=device,
        )

        # PCP+DCP attends prefill rows over the DCP-gathered KV, which only the
        # separate prefill/decode path can do.
        self.pcp_dcp_kv_gather = self.use_pcp and self.dcp_world_size > 1
        self.fp8_use_mixed_batch = (
            self.num_heads < MIN_HEADS_FOR_BF16_PREFILL
            and not self.use_hisparse
            and not self.pcp_dcp_kv_gather
        )

        if self.use_bf16_kv_cache and (self.dcp_world_size > 1 or self.use_pcp):
            if self.use_hisparse:
                raise NotImplementedError(
                    "BF16 sparse CP does not support HiSparse host cache"
                )
            if self.dcp_world_size > 1 and parallel_config.dcp_comm_backend != "ag_rs":
                raise NotImplementedError("BF16 sparse DCP requires ag_rs")
            gathered_num_heads = self.num_heads * (
                parallel_config.tensor_parallel_size
                if self.use_pcp and self.dcp_world_size > self.pcp_world_size
                else 1
                if self.use_pcp
                else self.dcp_world_size
            )
            if gathered_num_heads > 128:
                raise NotImplementedError(
                    "BF16 sparse CP supports at most 128 gathered query heads"
                )
        elif parallel_config.decode_context_parallel_size > 1:
            if parallel_config.dcp_comm_backend != "ag_rs":
                raise NotImplementedError(
                    "DCP for FlashMLA sparse is only validated with the "
                    "default 'ag_rs' DCP comm backend; got "
                    f"'{parallel_config.dcp_comm_backend}'"
                )
            if self.pcp_dcp_kv_gather and cache_config.cache_dtype != "fp8_ds_mla":
                raise NotImplementedError(
                    "PCP+DCP sparse prefill gathers the KV through the fp8_ds_mla "
                    f"upconvert; got a {cache_config.cache_dtype} cache"
                )
            if not self.fp8_use_mixed_batch and not self.pcp_dcp_kv_gather:
                raise NotImplementedError(
                    "DCP for FlashMLA sparse is only supported on the "
                    "mixed-batch fp8 path (num_heads < "
                    f"{MIN_HEADS_FOR_BF16_PREFILL}); the separate "
                    "prefill/decode path returns the LSE for decode tokens "
                    "only, while the DCP merge needs it for every token"
                )
            # Head padding (and the tile-scheduler metadata sized from it) is
            # computed from the local head count, but the kernel runs on the
            # DCP-gathered heads.
            if self.use_pcp:
                gathered_num_heads = (
                    self.num_heads * parallel_config.tensor_parallel_size
                    if self.dcp_world_size > self.pcp_world_size
                    else self.num_heads
                )
            else:
                gathered_num_heads = (
                    self.num_heads * parallel_config.decode_context_parallel_size
                )
            gathered_padded_heads = FlashMLASparseImpl._compute_fp8_decode_padded_heads(
                gathered_num_heads
            )
            if self.fp8_decode_padded_heads != gathered_padded_heads:
                raise NotImplementedError(
                    "DCP for FlashMLA sparse requires the local and "
                    "DCP-gathered head counts to pad to the same fp8 decode "
                    f"kernel envelope; got {self.num_heads} local heads "
                    f"(pad to {self.fp8_decode_padded_heads}) vs "
                    f"{gathered_num_heads} gathered heads (pad to "
                    f"{gathered_padded_heads})"
                )

    def _build_fp8_mixed_decode_prefill(
        self,
    ) -> FlashMLASparseMetadata.FP8KernelMetadata:
        """Build FP8 metadata treating MQA tokens as one batch.

        The scheduler initializes lazily from the runtime query shape, which may
        be the full batch or only decodes when prefills use dense MHA. This avoids
        the BF16 prefill kernel's head-padding overhead at high TP.
        """
        scheduler_metadata, _ = get_mla_metadata()
        return FlashMLASparseMetadata.FP8KernelMetadata(
            scheduler_metadata=scheduler_metadata,
            cache_lens=self.max_model_len_tensor[:1],
            dummy_block_table=self.dummy_block_table[:1],
        )

    def _build_fp8_separate_prefill_decode(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        metadata: FlashMLASparseMetadata,
    ) -> "FlashMLASparseMetadata.FP8SeparatePrefillDecode":
        num_tokens = common_attn_metadata.num_actual_tokens

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            metadata.num_decodes,
            metadata.num_prefills,
            metadata.num_decode_tokens,
            num_tokens - metadata.num_decode_tokens,
        )

        FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
        # PCP decode sharding can leave a rank with only its collective-padding
        # row when the global decode batch is smaller than the PCP world size.
        # The row has no actual query tokens and must not be interpreted as a
        # zero-length decode request by the sparse FP8 metadata builder.
        if num_tokens == 0:
            return FP8Meta()

        decode_query_len = 0
        active_num_decodes = num_decodes
        if num_decodes > 0:
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            decode_query_len = (query_start_loc_cpu[1] - query_start_loc_cpu[0]).item()
            assert decode_query_len > 0
            active_num_decodes = num_decode_tokens // decode_query_len
            assert active_num_decodes * decode_query_len == num_decode_tokens

        fp8_metadata = FP8Meta(
            num_decodes=active_num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
        )

        # Extract prefill sequence lengths (context + query, not just query)
        # Decode requests come first in the batch, prefill requests follow
        prefill_request_id = None
        prefill_workspace_starts = None
        prefill_chunks = None

        # For pure decode batches, prefill_request_id will be None
        # For mixed batches, it will have -1 for decode and request_id for prefill
        if num_prefills > 0:
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below), so no D2H sync is needed.
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

            prefill_seq_lens_cpu = seq_lens_cpu[num_decodes:]
            # Chunk prefill requests to fit within workspace size
            max_prefill_buffer_size = get_prefill_workspace_size(self.vllm_config)
            # Workspace rows per entry, and the prefill rows each entry covers.
            workspace_rows = prefill_seq_lens_cpu
            row_bounds = np.arange(num_prefills + 1)
            prefill_block_table = common_attn_metadata.block_table_tensor[num_decodes:]
            prefill_seq_lens = common_attn_metadata.seq_lens[num_decodes:]
            if self.pcp_dcp_kv_gather:
                # One entry per request, holding this rank's KV shard: the
                # all-gather of every rank's shard is the whole context.
                # A dummy batch bypasses the PCP manager: one row per request,
                # so the row's own extent is the request's.
                row_req_idx = common_attn_metadata.req_idx
                if row_req_idx is None:
                    row_req_idx = np.arange(common_attn_metadata.num_reqs)
                shard_rows_cpu = common_attn_metadata.dcp_local_seq_lens_cpu_upper_bound
                if shard_rows_cpu is None:
                    shard_rows_cpu = get_dcp_local_seq_lens(
                        seq_lens_cpu,
                        self.dcp_world_size,
                        0,
                        self.cp_kv_cache_interleave_size,
                    )
                row_bounds, rows_per_rank = gathered_prefill_shards(
                    row_req_idx[num_decodes:], shard_rows_cpu[num_decodes:].numpy()
                )
                workspace_rows = torch.from_numpy(rows_per_rank.astype(np.int32))
                max_prefill_buffer_size //= self.dcp_world_size
                entry_rows = async_tensor_h2d(row_bounds[:-1], device=self.device)
                prefill_block_table = prefill_block_table.index_select(0, entry_rows)
                prefill_seq_lens = prefill_seq_lens.index_select(0, entry_rows)
            num_entries = len(workspace_rows)

            # Build prefill_request_id: -1 for decode, request index for
            # prefill. This enables a single
            # convert_logical_index_to_physical_index call for all tokens
            prefill_request_id = torch.full(
                (num_tokens,), -1, dtype=torch.int32, device=self.device
            )
            # Map prefill tokens to their request IDs (0, 1, 2, ...)
            for req_idx in range(num_entries):
                # Get query token range for this prefill request
                req_query_start = query_start_loc_cpu[
                    num_decodes + int(row_bounds[req_idx])
                ]
                req_query_end = query_start_loc_cpu[
                    num_decodes + int(row_bounds[req_idx + 1])
                ]
                prefill_request_id[req_query_start:req_query_end] = req_idx

            # will be adjusted by chunk loop
            prefill_workspace_starts_cpu = torch.zeros(
                num_entries, dtype=torch.int32, pin_memory=True
            )
            prefill_workspace_starts_cpu[1:] = torch.cumsum(workspace_rows[:-1], dim=0)
            # populated by non-blocking copy after prefill_workspace_starts_cpu is
            # updated by each chunk
            prefill_workspace_starts = torch.empty(
                num_entries, dtype=torch.int32, device=self.device
            )

            chunk_bounds = split_prefill_chunks(workspace_rows, max_prefill_buffer_size)

            prefill_chunks = []
            for chunk_start, chunk_end in chunk_bounds:
                # Adjust workspace_starts in-place per chunk to be
                # 0-indexed within each chunk
                # Example: seq_lens=[10,15,20,5], chunks=[[0,2],[2,4]]
                #   Initial: workspace_starts=[0,10,25,45]
                #   After:   workspace_starts=[0,10,0,20]
                #           (chunk 0 starts at 0, chunk 1 starts at 0)
                offset = prefill_workspace_starts_cpu[chunk_start].item()
                prefill_workspace_starts_cpu[chunk_start:chunk_end] -= offset

                chunk_tot_seqlen = workspace_rows[chunk_start:chunk_end].sum()
                token_start = query_start_loc_cpu[
                    num_decodes + int(row_bounds[chunk_start])
                ].item()
                token_end = query_start_loc_cpu[
                    num_decodes + int(row_bounds[chunk_end])
                ].item()
                tokens_slice = slice(token_start, token_end)

                # Create chunk view of gpu tensor
                chunk_workspace_starts = prefill_workspace_starts[chunk_start:chunk_end]
                chunk_block_table = prefill_block_table[chunk_start:chunk_end]
                chunk_seq_lens = prefill_seq_lens[chunk_start:chunk_end]

                prefill_chunks.append(
                    FP8Meta.Prefill.Chunk(
                        tokens_slice=tokens_slice,
                        block_table=chunk_block_table,
                        req_start_idx=chunk_start,
                        workspace_starts=chunk_workspace_starts,
                        chunk_tot_seqlen=chunk_tot_seqlen,
                        seq_lens=chunk_seq_lens,
                    )
                )

            prefill_workspace_starts.copy_(
                prefill_workspace_starts_cpu, non_blocking=True
            )

            fp8_metadata.prefill = FP8Meta.Prefill(
                request_ids=prefill_request_id,
                workspace_starts=prefill_workspace_starts,
                chunks=prefill_chunks,
            )

        if num_decodes > 0:
            if self.pcp_dcp_kv_gather:
                # Decode rows take the mixed-batch kernel call, which returns
                # the LSE the DCP merge needs.
                kernel_meta = self._build_fp8_mixed_decode_prefill()
            else:
                # Use padded head count since that's what the kernel will see
                scheduler_metadata, _ = get_mla_metadata()

                kernel_meta = FlashMLASparseMetadata.FP8KernelMetadata(
                    scheduler_metadata=scheduler_metadata,
                    dummy_block_table=self.dummy_block_table[:active_num_decodes],
                    cache_lens=self.max_model_len_tensor[:active_num_decodes],
                )
            fp8_metadata.decode = FP8Meta.Decode(
                seq_lens=common_attn_metadata.seq_lens[:active_num_decodes],
                kernel_metadata=kernel_meta,
                decode_query_len=decode_query_len,
            )

        return fp8_metadata

    def _build_bf16_separate_prefill_decode(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        metadata: FlashMLASparseBF16Metadata,
    ) -> "FlashMLASparseBF16Metadata.BF16SeparatePrefillDecode":
        num_tokens = common_attn_metadata.num_actual_tokens

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            metadata.num_decodes,
            metadata.num_prefills,
            metadata.num_decode_tokens,
            num_tokens - metadata.num_decode_tokens,
        )
        BF16Meta = FlashMLASparseBF16Metadata.BF16SeparatePrefillDecode
        if num_tokens == 0:
            return BF16Meta()

        # Preserve native uniform MTP, but never infer uniformity from the
        # first row or total token count. Padding may be zero-length, and the
        # v0.30.0 builder can classify short variable extends as decode.
        decode_query_len = 0
        active_num_decodes = 0
        decode_seq_lens = None
        if num_decode_tokens > 0:
            # Uniform, unpadded decode rows are already a contiguous prefix.
            # Avoid a CPU row-index upload and GPU gather in this common case;
            # retain the generic mapping for variable/padded decode batches.
            query_starts_np = common_attn_metadata.query_start_loc_cpu[
                : num_decodes + 1
            ].numpy()
            uniform_query_len = (
                int(query_starts_np[1] - query_starts_np[0])
                if num_decodes > 0 and query_starts_np.size == num_decodes + 1
                else 0
            )
            uniform_unpadded = (
                uniform_query_len > 0
                and uniform_query_len * num_decodes == num_decode_tokens
                and bool(np.all(np.diff(query_starts_np) == uniform_query_len))
            )
            if uniform_unpadded:
                decode_query_len = uniform_query_len
                active_num_decodes = num_decodes
                decode_seq_lens = common_attn_metadata.seq_lens[:num_decodes]
            else:
                query_lens = torch.diff(
                    common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
                )
                active_reqs = torch.nonzero(query_lens > 0).flatten()
                active_lens = query_lens[active_reqs]
                # NOTE(metax): The runner includes graph padding in
                # num_decode_tokens, while padded requests have zero query
                # length. Keep those token rows in the kernel shape.
                mapped_decode_tokens = int(active_lens.sum())
                assert mapped_decode_tokens <= num_decode_tokens
                uniform = mapped_decode_tokens == num_decode_tokens and bool(
                    torch.all(active_lens == active_lens[0])
                )
                decode_query_len = int(active_lens[0]) if uniform else 1
                active_num_decodes = num_decode_tokens // decode_query_len
                # These lengths are informational for sparse decode (the kernel
                # uses top-k slots), but keep them aligned with the flattened
                # rows.
                row_reqs = (
                    active_reqs
                    if uniform
                    else metadata.req_id_per_token[:num_decode_tokens]
                )
                decode_seq_lens = common_attn_metadata.seq_lens.index_select(
                    0, row_reqs.to(device=self.device, non_blocking=True)
                )
                # FULL graphs include padding tokens in num_decode_tokens,
                # while zero-length padding requests contribute no CPU query
                # tokens. Keep the kernel-facing row count aligned by filling
                # the trailing padded rows with zero seq_lens.
                num_padding_rows = active_num_decodes - row_reqs.numel()
                if num_padding_rows > 0:
                    decode_seq_lens = torch.cat(
                        (
                            decode_seq_lens,
                            decode_seq_lens.new_zeros(num_padding_rows),
                        )
                    )

        bf16_metadata = BF16Meta(
            num_decodes=active_num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
        )

        if num_decode_tokens > 0:
            scheduler_metadata, _ = get_mla_metadata()

            kernel_meta = FlashMLASparseBF16Metadata.BF16KernelMetadata(
                scheduler_metadata=scheduler_metadata,
                dummy_block_table=self.dummy_block_table[:active_num_decodes],
                cache_lens=self.max_model_len_tensor[:active_num_decodes],
            )
            assert decode_seq_lens is not None
            bf16_metadata.decode = BF16Meta.Decode(
                seq_lens=decode_seq_lens,
                kernel_metadata=kernel_meta,
                decode_query_len=decode_query_len,
            )

        return bf16_metadata

    def _build_bf16_pcp_chunks(
        self,
        common: CommonAttentionMetadata,
        metadata: FlashMLASparseBF16Metadata,
    ) -> list[FlashMLASparseBF16Metadata.GatherChunk]:
        if not metadata.num_prefills:
            return []
        nd = metadata.num_decodes
        seq_lens_cpu = common.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        req_idx = common.req_idx
        if req_idx is None:
            req_idx = np.arange(common.num_reqs)
        shard_lengths = common.dcp_local_seq_lens_cpu_upper_bound
        if shard_lengths is None:
            shard_lengths = get_dcp_local_seq_lens(
                seq_lens_cpu,
                self.dcp_world_size,
                0,
                self.cp_kv_cache_interleave_size,
            )
        row_bounds, rows_per_request = gathered_prefill_shards(
            req_idx[nd:],
            shard_lengths[nd:].numpy(),
        )
        capacity = get_prefill_workspace_size(self.vllm_config) // self.dcp_world_size
        chunks = []
        rows = torch.from_numpy(rows_per_request.astype(np.int32))
        qsl = common.query_start_loc_cpu
        for start, end in split_prefill_chunks(rows, capacity):
            token_start = int(qsl[nd + int(row_bounds[start])])
            token_end = int(qsl[nd + int(row_bounds[end])])
            offsets = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int32),
                    rows[start:end].cumsum(0, dtype=torch.int32),
                )
            )
            request_ids = torch.empty(token_end - token_start, dtype=torch.int32)
            for entry in range(start, end):
                lo = int(qsl[nd + int(row_bounds[entry])]) - token_start
                hi = int(qsl[nd + int(row_bounds[entry + 1])]) - token_start
                request_ids[lo:hi] = entry - start
            entry_rows = async_tensor_h2d(
                row_bounds[start:end] + nd, device=self.device
            )
            chunks.append(
                FlashMLASparseBF16Metadata.GatherChunk(
                    tokens_slice=slice(token_start, token_end),
                    block_table=common.block_table_tensor.index_select(0, entry_rows),
                    cu_seq_lens=offsets.to(self.device, non_blocking=True),
                    request_ids=request_ids.to(self.device, non_blocking=True),
                    shard_rows=int(offsets[-1]),
                )
            )
        return chunks

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
    ) -> FlashMLASparseMetadata | FlashMLASparseBF16Metadata:
        if draft_index == 1:
            # The second draft uses one query row per request.
            # Discard the row mapping built for the first draft.
            common_attn_metadata._token_to_req_indices_cache = None

        return super().build_for_drafting(
            common_attn_metadata=common_attn_metadata,
            draft_index=draft_index,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashMLASparseMetadata | FlashMLASparseBF16Metadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)

        if isinstance(metadata, FlashMLASparseMetadata):
            metadata.fp8_use_mixed_batch = self.fp8_use_mixed_batch
            if metadata.fp8_use_mixed_batch:
                metadata.fp8_extra_metadata = self._build_fp8_mixed_decode_prefill()
            else:
                metadata.fp8_extra_metadata = self._build_fp8_separate_prefill_decode(
                    common_attn_metadata, metadata
                )
        else:
            # HiSparse uses host-cache staging through the mixed BF16 path.
            metadata.bf16_use_mixed_batch = self.use_hisparse
            if self.dcp_world_size > 1 or self.use_pcp:
                scheduler_metadata, _ = get_mla_metadata()
                metadata.bf16_extra_metadata = (
                    FlashMLASparseBF16Metadata.BF16KernelMetadata(
                        scheduler_metadata=scheduler_metadata,
                        dummy_block_table=self.dummy_block_table[:1],
                        cache_lens=self.max_model_len_tensor[:1],
                    )
                )
                if self.pcp_dcp_kv_gather:
                    metadata.pcp_prefill_chunks = self._build_bf16_pcp_chunks(
                        common_attn_metadata, metadata
                    )
            elif not metadata.bf16_use_mixed_batch:
                metadata.bf16_extra_metadata = self._build_bf16_separate_prefill_decode(
                    common_attn_metadata, metadata
                )

        return metadata


class FlashMLASparseBF16MetadataBuilder(FlashMLASparseMetadataBuilder):
    metadata_cls = FlashMLASparseBF16Metadata
    # Sparse causality is encoded in each token's top-k. BF16 decode can
    # flatten variable query lengths to independent single-query rows.
    # Keep this a class-level policy, as required by the upstream base class.
    require_uniform_decodes: ClassVar[bool] = False


class FlashMLASparseImpl(
    SparseMLACommonImpl[FlashMLASparseMetadata | FlashMLASparseBF16Metadata]
):
    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    @staticmethod
    def _compute_fp8_decode_padded_heads(num_heads: int) -> int:
        # FP8 decode kernel only supports h_q = 64 or 128
        # Compute padded head count for decode
        return 64 if num_heads <= 64 else 128

    @staticmethod
    def _compute_bf16_decode_padded_heads(num_heads: int) -> int:
        # BF16 decode kernel only supports h_q = 64 or 128
        # Compute padded head count for decode
        return 64 if num_heads <= 64 else 128

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        # Read once before graph capture; unset/0 retains upstream behavior.
        self._sparse_mla_index_group_use_main_stream = (
            os.getenv("VLLM_METAX_SPARSE_MLA_INDEX_GROUP_USE_MAIN_STREAM", "1") == "1"
        )
        self.softmax_scale = scale
        # Prefill BF16 kernel requires 64 heads on Hopper and Blackwell.
        self.prefill_padding = 64
        self.fp8_decode_padded_heads = self._compute_fp8_decode_padded_heads(num_heads)

        self.bf16_decode_padded_heads = self._compute_bf16_decode_padded_heads(
            num_heads
        )
        # The kernels read queries as wide as the cache rows. A NoPE model on
        # fp8_ds_mla keeps the DeepSeek 576 layout: the cache writer zero-fills
        # the RoPE slot and forward_mqa zero-pads q_pe to match (q_pe . 0 = 0).
        self.q_head_size = head_size
        if kv_cache_dtype == "fp8_ds_mla" and self.qk_rope_head_dim == 0:
            self.q_head_size = self.kv_lora_rank + FP8_DS_MLA_ROPE_DIM
            # Dense-MHA prefill would gather the cache into a
            # kv_lora_rank-wide workspace, too narrow for the 576 rows.
            self.supports_dense_mha_prefill = False

        vllm_config = get_current_vllm_config()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        q_concat_heads = num_heads
        if not is_quantized_kv_cache(kv_cache_dtype):
            q_concat_heads = (
                (num_heads + self.prefill_padding - 1)
                // self.prefill_padding
                * self.prefill_padding
            )
        q_concat_shape = (max_tokens, q_concat_heads, self.q_head_size)
        if is_quantized_kv_cache(kv_cache_dtype):
            assert kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS, (
                "FlashMLA Sparse Attention backend only supports the "
                f"{sorted(QUANTIZED_DS_MLA_CACHE_FORMATS)} quantized kv-cache "
                f"dtypes, got {kv_cache_dtype}"
            )

        self.workspace_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            (q_concat_shape, torch.bfloat16)
        ]
        if kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS:
            # Reserve workspace during initialization
            assert vllm_config is not None and vllm_config.model_config is not None
            prefill_workspace_size = get_prefill_workspace_size(vllm_config)
            parallel_config = vllm_config.parallel_config
            self.pcp_dcp_kv_gather = (
                parallel_config.prefill_context_parallel_size > 1
                and parallel_config.decode_context_parallel_size > 1
            )
            shard_rows = prefill_workspace_size
            if self.pcp_dcp_kv_gather:
                # PCP+DCP upconverts this rank's KV shard, then all-gathers the
                # shards into a workspace of the full prefill size.
                shard_rows //= parallel_config.decode_context_parallel_size
            self.prefill_workspace_shape = (shard_rows, self.q_head_size)
            self.workspace_specs.append((self.prefill_workspace_shape, torch.bfloat16))
            if self.pcp_dcp_kv_gather:
                self.workspace_specs.append(
                    ((prefill_workspace_size, self.q_head_size), torch.bfloat16)
                )
            prefill_query_heads = num_heads
            if self.pcp_dcp_kv_gather and self.dcp_world_size > self.pcp_world_size:
                prefill_query_heads *= parallel_config.tensor_parallel_size
            padded_prefill_query_heads = round_up(
                prefill_query_heads, self.prefill_padding
            )
            self.workspace_specs.extend(
                (shape, torch.bfloat16)
                for shape in (
                    (max_tokens, padded_prefill_query_heads, self.q_head_size),
                    (max_tokens, padded_prefill_query_heads, self.kv_lora_rank),
                    (max_tokens, prefill_query_heads, self.kv_lora_rank),
                )
            )
        else:
            parallel_config = vllm_config.parallel_config
            self.pcp_dcp_kv_gather = (
                parallel_config.prefill_context_parallel_size > 1
                and parallel_config.decode_context_parallel_size > 1
            )
            self.workspace_specs = [(q_concat_shape, torch.bfloat16)]
            if self.pcp_dcp_kv_gather:
                workspace_rows = get_prefill_workspace_size(vllm_config)
                shard_rows = workspace_rows // self.dcp_world_size
                self.workspace_specs.extend(
                    [
                        ((shard_rows, head_size), torch.bfloat16),
                        ((shard_rows * self.dcp_world_size, head_size), torch.bfloat16),
                    ]
                )
        # Reserve capacity without retaining views that prevent old storage
        # from being released when another layer grows the shared workspace.
        current_workspace_manager().get_simultaneous(*self.workspace_specs)

    def _forward_bf16_cp(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk: torch.Tensor,
        metadata: FlashMLASparseBF16Metadata,
        actual_num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Natural-log local partials; PCP prefills instead use gathered KV.

        The caller merges all MQA rows for DCP, but only the replicated decode
        prefix for PCP+DCP: prefill queries differ across PCP ranks.
        """
        num_local_rows = (
            min(metadata.num_decode_tokens, q.shape[0])
            if self.pcp_dcp_kv_gather
            else q.shape[0]
        )
        out = q.new_empty((q.shape[0], actual_num_heads, self.kv_lora_rank))
        lse = torch.empty(
            (num_local_rows, actual_num_heads), device=q.device, dtype=torch.float32
        )
        if num_local_rows:
            indices, counts = triton_filter_and_convert_dcp_index(
                metadata.req_id_per_token[:num_local_rows],
                metadata.block_table,
                topk[:num_local_rows],
                self.dcp_world_size,
                self.dcp_rank,
                cp_kv_cache_interleave_size=metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=metadata.block_size,
                NUM_TOPK_TOKENS=topk.shape[1],
                return_valid_counts=True,
            )
            # MetaX's flat BF16 kernel can read row zero for masked slots:
            # an uninitialized row can poison even nonempty partials with NaNs.
            # The paged kernel masks these loads and understands cache strides.
            # Use one sequence of independent sparse queries; indices are paged
            # slots, and the scheduler belongs to this batch's metadata.
            kernel_metadata = metadata.bf16_extra_metadata
            assert isinstance(
                kernel_metadata, FlashMLASparseBF16Metadata.BF16KernelMetadata
            )
            partial, partial_lse = self._bf16_flash_mla_kernel_with_kvcache(
                q[:num_local_rows].unsqueeze(0),
                kv_cache,
                indices.unsqueeze(0),
                kernel_metadata,
                actual_num_heads,
            )
            partial = partial.squeeze(0)
            partial_lse = partial_lse.squeeze(0).transpose(0, 1)
            # A rank with no selected KV contributes the merge identity.
            empty = counts == 0
            partial.masked_fill_(empty[:, None, None], 0)
            partial_lse.masked_fill_(empty[:, None], -float("inf"))
            out[:num_local_rows] = partial
            lse.copy_(partial_lse)
        if self.pcp_dcp_kv_gather and q.shape[0] > num_local_rows:
            assert metadata.pcp_prefill_chunks is not None
            # NOTE(metax): Other layers can grow the shared allocation after
            # initialization. Reacquire views, as on the upstream FP8 path.
            _, shard_workspace, gathered_workspace = (
                current_workspace_manager().get_simultaneous(*self.workspace_specs)
            )
            for chunk in metadata.pcp_prefill_chunks:
                shard = shard_workspace[: chunk.shard_rows]
                ops.cp_gather_cache(
                    kv_cache,
                    shard,
                    chunk.block_table,
                    chunk.cu_seq_lens,
                    chunk.block_table.shape[0],
                )
                gathered = gathered_workspace[: chunk.shard_rows * self.dcp_world_size]
                dist.all_gather_into_tensor(
                    gathered, shard, group=get_dcp_group().device_group
                )
                tokens = chunk.tokens_slice
                if tokens.start == tokens.stop:
                    continue
                indices, counts = triton_convert_req_index_to_global_index(
                    metadata.req_id_per_token[tokens],
                    metadata.block_table,
                    topk[tokens],
                    BLOCK_SIZE=metadata.block_size,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    HAS_PREFILL_WORKSPACE=True,
                    prefill_workspace_request_ids=chunk.request_ids,
                    prefill_workspace_starts=chunk.cu_seq_lens[:-1],
                    prefill_workspace_rank_stride=chunk.shard_rows,
                    dcp_size=self.dcp_world_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=metadata.cp_kv_cache_interleave_size,
                    return_valid_counts=True,
                )
                result, _ = self._bf16_flash_mla_kernel(
                    q[tokens],
                    gathered,
                    indices,
                    counts,
                    actual_num_heads,
                )
                result.masked_fill_((counts == 0)[:, None, None], 0)
                out[tokens] = result
        return out, lse

    def _main_stream_group(
        self, metadata: FlashMLASparseMetadata | FlashMLASparseBF16Metadata, count: int
    ) -> SparseMLAIndexGroup | None:
        group = self.index_group
        if (
            self._sparse_mla_index_group_use_main_stream
            and type(group) is SparseMLAIndexGroup
            and type(metadata) is FlashMLASparseBF16Metadata
            and metadata.num_prefills == 0
            and count <= group.physical_topk_indices.shape[0]
        ):
            return group
        return None

    def _convert_logical_to_physical_topk(
        self,
        logical_topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata | FlashMLASparseBF16Metadata,
        *,
        block_stride_rows: int | None,
        return_valid_counts: bool,
        decode_padding: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_tokens = logical_topk_indices.shape[0]
        if decode_padding is not None:
            assert not return_valid_counts
            assert num_tokens == attn_metadata.num_actual_tokens
        group = self._main_stream_group(attn_metadata, num_tokens)
        if group is None:
            result = super()._convert_logical_to_physical_topk(
                logical_topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=return_valid_counts,
            )
            if decode_padding is not None:
                assert isinstance(result, torch.Tensor)
                return result.masked_fill(decode_padding[:, None], -1)
            return result

        assert self.dcp_world_size == 1
        physical_topk_indices = group.physical_topk_indices[:num_tokens]
        valid_topk_counts = group.valid_topk_counts[:num_tokens]
        # Keep one conversion per index group and its persistent output buffers.
        # In BF16 pure decode the producer and consumer use the current stream;
        # other metadata types and HiSparse retain upstream stream/event logic.
        if self.index_group_index == 0:
            triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_tokens],
                attn_metadata.block_table,
                logical_topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=logical_topk_indices.shape[1],
                return_valid_counts=return_valid_counts,
                out=physical_topk_indices,
                valid_counts_out=(valid_topk_counts if return_valid_counts else None),
            )
            # The producer finishes the shared slots before any consumer reads them.
            if decode_padding is not None:
                physical_topk_indices.masked_fill_(decode_padding[:, None], -1)
        if return_valid_counts:
            return physical_topk_indices, valid_topk_counts
        return physical_topk_indices

    # Mixed batch for bf16
    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseBF16Metadata,
        actual_num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        index_group = self.index_group
        if isinstance(index_group, HiSparseMLAIndexGroup):
            cache = index_group.cache(self.index_group_index)
        else:
            cache = None
        block_table = attn_metadata.block_table
        # req_id_per_token covers the whole batch; slice it to the MQA tokens
        # (q may exclude prefill tokens routed to dense MHA).
        req_id_per_token = attn_metadata.req_id_per_token[: topk_indices.shape[0]]
        decode_out: torch.Tensor | None = None
        if cache is not None:
            assert isinstance(index_group, HiSparseMLAIndexGroup)
            num_decode_tokens = attn_metadata.num_decode_tokens
            if num_decode_tokens > 0:
                decode_topk, decode_lengths = (
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices[:num_decode_tokens],
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=True,
                    )
                )
                decode_out, _ = self._bf16_flash_mla_kernel(
                    q[:num_decode_tokens],
                    index_group.physical_kv_cache(self.index_group_index),
                    decode_topk,
                    decode_lengths,
                    actual_num_heads,
                )
                if num_decode_tokens == q.shape[0]:
                    return decode_out, None
                q = q[num_decode_tokens:]
                topk_indices = topk_indices[num_decode_tokens:]
            kv_c_and_k_pe_cache, block_table, req_id_per_token = (
                index_group.stage_prefill_rows(
                    self.index_group_index, kv_c_and_k_pe_cache, attn_metadata
                )
            )
        # Convert per-request indices to global slots (decode) or workspace offsets.
        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        decode_only = (
            attn_metadata.num_decode_tokens
            == attn_metadata.num_actual_tokens
            == topk_indices.shape[0]
        )
        uses_host_cache = isinstance(index_group, HiSparseMLAIndexGroup)
        if not uses_host_cache and decode_only:
            topk_indices, topk_length = self._convert_logical_to_physical_topk(
                topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        else:
            topk_indices, topk_length = triton_convert_req_index_to_global_index(
                req_id_per_token,
                block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                return_valid_counts=True,
            )

        attn_out, lse = self._bf16_flash_mla_kernel(
            q,
            kv_rows,
            topk_indices,
            topk_length,
            actual_num_heads,
        )
        if decode_out is None:
            return attn_out, lse
        return torch.cat([decode_out, attn_out], dim=0), None

    def _gather_prefill_chunk(
        self,
        chunk: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill.Chunk",
        shard: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        prefill_meta: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All-gather this rank's upconverted KV shard so the chunk's rows attend
        the whole context, and map their top-k onto the rank-major result."""
        shard_rows = int(chunk.chunk_tot_seqlen)
        _, _, gathered_kv_workspace, *_ = current_workspace_manager().get_simultaneous(
            *self.workspace_specs
        )
        gathered_kv = gathered_kv_workspace[: self.dcp_world_size * shard_rows]
        dist.all_gather_into_tensor(
            gathered_kv, shard, group=get_dcp_group().device_group
        )

        tokens = chunk.tokens_slice
        topk_indices, topk_length = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[tokens],
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=prefill_meta.request_ids[tokens],
            prefill_workspace_starts=prefill_meta.workspace_starts,
            prefill_workspace_rank_stride=shard_rows,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
            return_valid_counts=True,
        )
        return gathered_kv, topk_indices, topk_length

    def _decode_row_padding(
        self, metadata: FlashMLASparseBF16Metadata, count: int, device: torch.device
    ) -> torch.Tensor:
        # A leader always refreshes the boundary on device, even on graph replay.
        extra = metadata.bf16_extra_metadata
        shared = (
            self._main_stream_group(metadata, count) is not None
            and type(extra) is FlashMLASparseBF16Metadata.BF16SeparatePrefillDecode
            and not metadata.bf16_use_mixed_batch
            and count == metadata.num_actual_tokens == extra.num_decode_tokens
        )
        if shared and self.index_group_index != 0:
            mask = metadata.decode_group_padding
            if mask is not None and mask.shape[0] == count and mask.device == device:
                return mask
        mask = torch.arange(count, device=device) >= metadata.query_start_loc[-1]
        if shared and self.index_group_index == 0:
            metadata.decode_group_padding = mask
        return mask

    def _forward_bf16_kv_separate_prefill_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseBF16Metadata,
        actual_num_heads: int,
        row_padding: torch.Tensor,
    ) -> torch.Tensor:
        """Use the paged decode kernel and the flat BF16 prefill kernel.

        As in the FP8 split path, q contains either the decode prefix or all
        tokens; prefills handled by dense MHA are absent. Unlike FP8 prefills,
        BF16 prefills read the cache directly through a zero-copy flat view.
        Decode indices encode (page, offset), while prefill indices must use
        the physical row stride when cache pages are not contiguous.

        actual_num_heads excludes any padding already in q_concat_buffer.
        Both kernels must trim that padding before returning or merging outputs.
        """
        bf16_metadata = attn_metadata.bf16_extra_metadata
        assert isinstance(
            bf16_metadata, FlashMLASparseBF16Metadata.BF16SeparatePrefillDecode
        )
        num_decodes = bf16_metadata.num_decodes
        num_mqa_tokens = q.shape[0]
        num_decode_tokens = bf16_metadata.num_decode_tokens
        num_prefill_tokens = num_mqa_tokens - num_decode_tokens
        assert num_prefill_tokens in (0, bf16_metadata.num_prefill_tokens), (
            "BF16 sparse MLA expects either the decode subset or the full batch"
        )
        if num_mqa_tokens == 0:
            return q.new_empty((0, actual_num_heads, self.kv_lora_rank))

        decode_indices = None
        if num_decode_tokens > 0:
            # The paged kernel handles cache strides; decode indices encode
            # page * block_size + offset. Preserve the original request-local
            # topk_indices for the separate prefill physical-row conversion.
            if num_decode_tokens == attn_metadata.num_actual_tokens:
                # v0.30.0 shares one conversion among layers consuming the
                # same indexer result. Decode uses paged slots, not flat rows.
                decode_indices = self._convert_logical_to_physical_topk(
                    topk_indices[:num_decode_tokens],
                    attn_metadata,
                    block_stride_rows=None,
                    return_valid_counts=False,
                    decode_padding=row_padding[:num_decode_tokens],
                )
                assert isinstance(decode_indices, torch.Tensor)
            else:
                decode_indices = triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:num_decode_tokens],
                    attn_metadata.block_table,
                    topk_indices[:num_decode_tokens],
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                )
                # Mixed batch: the decode prefix uses a private conversion.
                decode_indices = decode_indices.masked_fill(
                    row_padding[:num_decode_tokens, None], -1
                )

        def _bf16_decode(q: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
            # Reshape q: (num_decode_tokens, num_heads, head_dim)
            #         -> (num_decodes, seq_len, num_heads, head_dim)
            q = reshape_query_for_spec_decode(q, num_decodes)
            seq_len = q.shape[1]
            # Reshape topk_indices: (num_decode_tokens, topk)
            #                    -> (num_decodes, seq_len, topk)
            topk_indices = topk_indices.view(num_decodes, seq_len, -1)
            assert bf16_metadata.decode is not None
            assert seq_len == bf16_metadata.decode.decode_query_len

            attn_out, _ = self._bf16_flash_mla_kernel_with_kvcache(
                q=q,
                kv_c_and_k_pe_cache=kv_c_and_k_pe_cache,
                topk_indices=topk_indices,
                kernel_metadata=bf16_metadata.decode.kernel_metadata,
                actual_num_heads=actual_num_heads,
            )

            # Reshape output: (num_decodes, seq_len, num_heads, head_dim_v)
            #              -> (num_decode_tokens, num_heads, head_dim_v)
            return reshape_attn_output_for_spec_decode(attn_out)

        # Pure decode: direct call without allocation
        if num_decode_tokens > 0 and num_prefill_tokens == 0:
            assert bf16_metadata.decode is not None
            assert decode_indices is not None
            attn_out = _bf16_decode(q, decode_indices)
        else:
            # Mixed or pure prefill: allocate output tensor
            attn_out = q.new_empty(
                (num_mqa_tokens, actual_num_heads, self.kv_lora_rank),
                dtype=q.dtype,
                device=q.device,
            )

            if num_decode_tokens > 0:
                assert decode_indices is not None
                attn_out[:num_decode_tokens] = _bf16_decode(
                    q[:num_decode_tokens], decode_indices
                )

            if num_prefill_tokens > 0:
                # Keep the cache in place: flattening the original paged
                # tensor with view/reshape can copy the entire cache.
                kv_rows, block_stride_rows = flat_kv_row_view(
                    kv_c_and_k_pe_cache, attn_metadata.block_size
                )
                prefill_indices, topk_length = triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[num_decode_tokens:num_mqa_tokens],
                    attn_metadata.block_table,
                    topk_indices[num_decode_tokens:],
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                    return_valid_counts=True,
                )
                prefill_out, _ = self._bf16_flash_mla_kernel(
                    q[num_decode_tokens:],
                    kv_rows,
                    prefill_indices,
                    topk_length=topk_length,
                    actual_num_heads=actual_num_heads,
                )
                attn_out[num_decode_tokens:] = prefill_out

        return attn_out

    def _forward_fp8_kv_separate_prefill_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The lse covers the decode rows and is only returned under PCP+DCP."""
        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)
        num_decodes = fp8_metadata.num_decodes
        num_mqa_tokens = q.shape[0]
        num_decode_tokens = fp8_metadata.num_decode_tokens
        num_prefill_tokens = num_mqa_tokens - num_decode_tokens
        assert num_prefill_tokens in (0, fp8_metadata.num_prefill_tokens), (
            "FP8 sparse MLA expects either the decode subset or the full batch"
        )

        decode_topk: torch.Tensor | None = None
        index_group = self.index_group
        uses_host_cache = isinstance(index_group, HiSparseMLAIndexGroup)
        if uses_host_cache and num_decode_tokens > 0:
            decode_topk = topk_indices[:num_decode_tokens]

        prefill_ready = None
        if num_prefill_tokens > 0 and uses_host_cache:
            assert fp8_metadata.prefill is not None
            first_chunk = fp8_metadata.prefill.chunks[0]
            assert isinstance(index_group, HiSparseMLAIndexGroup)
            _, prefill_bf16_workspace, *_ = (
                current_workspace_manager().get_simultaneous(*self.workspace_specs)
            )
            prefill_ready = index_group.gather_fp8_prefill(
                self.index_group_index,
                kv_c_and_k_pe_cache,
                prefill_bf16_workspace[: first_chunk.chunk_tot_seqlen],
                first_chunk.block_table,
                first_chunk.workspace_starts,
                len(first_chunk.block_table),
                attn_metadata,
                first_chunk.req_start_idx,
            )

        prefill_request_ids = None
        prefill_workspace_starts = None
        has_prefill_workspace = False
        if num_prefill_tokens > 0:
            assert fp8_metadata.prefill is not None
            prefill_request_ids = fp8_metadata.prefill.request_ids
            prefill_workspace_starts = fp8_metadata.prefill.workspace_starts
            has_prefill_workspace = True

        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        # For FP8 cache: prefill uses workspace mapping (upconverted to BF16)
        # For BF16 cache: always use global cache slots (no workspace)
        # prefill_workspace_starts has been adjusted in-place per chunk so
        # prefill indices automatically come out chunk-local
        # Under PCP+DCP the decode rows are converted by the mixed-batch call
        # and the prefill rows per chunk, against the gathered workspace.
        lse: torch.Tensor | None = None
        topk_length: torch.Tensor | None = None
        kv_pages, block_stride_rows = _fp8_kv_pages(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if self.pcp_dcp_kv_gather:
            pass
        elif num_prefill_tokens == 0 and not uses_host_cache:
            topk_indices, topk_length = self._convert_logical_to_physical_topk(
                topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        elif num_prefill_tokens > 0:
            topk_indices, topk_length = triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[: topk_indices.shape[0]],
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                HAS_PREFILL_WORKSPACE=has_prefill_workspace,
                prefill_workspace_request_ids=prefill_request_ids,
                prefill_workspace_starts=prefill_workspace_starts,
                return_valid_counts=True,
            )

        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)

        def _fp8_decode(
            q: torch.Tensor,
            topk_indices: torch.Tensor,
        ) -> torch.Tensor:
            assert fp8_metadata.decode is not None
            if self.pcp_dcp_kv_gather:
                # Attend this rank's KV shard; the LSE feeds the DCP merge.
                nonlocal lse
                out, lse = self._forward_fp8_kv_mixed_batch(
                    q,
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    attn_metadata,
                    kernel_metadata=fp8_metadata.decode.kernel_metadata,
                )
                return out
            if uses_host_cache:
                return self._host_backed_fp8_decode(
                    q,
                    topk_indices,
                    attn_metadata,
                    fp8_metadata.decode.kernel_metadata,
                    num_decodes,
                )
            # Reshape q: (num_decode_tokens, num_heads, head_dim)
            #         -> (num_decodes, seq_len, num_heads, head_dim)
            q = reshape_query_for_spec_decode(q, num_decodes)
            seq_len = q.shape[1]
            # Reshape topk_indices: (num_decode_tokens, topk)
            #                    -> (num_decodes, seq_len, topk)
            topk_indices = topk_indices.view(num_decodes, seq_len, -1)
            attn_out, _ = self._fp8_flash_mla_kernel(
                q=q,
                kv_c_and_k_pe_cache=kv_pages,
                topk_indices=topk_indices,
                kernel_metadata=fp8_metadata.decode.kernel_metadata,
            )
            # Reshape output: (num_decodes, seq_len, num_heads, head_dim_v)
            #              -> (num_decode_tokens, num_heads, head_dim_v)
            return reshape_attn_output_for_spec_decode(attn_out)

        # Pure decode: direct call without allocation
        if num_decode_tokens > 0 and num_prefill_tokens == 0:
            assert fp8_metadata.decode is not None
            attn_out = _fp8_decode(
                q, decode_topk if decode_topk is not None else topk_indices
            )
        else:
            _, prefill_bf16_workspace, *_, padded_out, compact_out = (
                current_workspace_manager().get_simultaneous(*self.workspace_specs)
            )
            attn_out = compact_out[:num_mqa_tokens]

            if num_decode_tokens > 0:
                attn_out[:num_decode_tokens] = _fp8_decode(
                    q[:num_decode_tokens],
                    decode_topk
                    if decode_topk is not None
                    else topk_indices[:num_decode_tokens],
                )

            assert fp8_metadata.prefill is not None
            for chunk_index, chunk in enumerate(fp8_metadata.prefill.chunks):
                chunk_workspace = prefill_bf16_workspace[: chunk.chunk_tot_seqlen]
                if uses_host_cache and chunk_index > 0:
                    assert isinstance(index_group, HiSparseMLAIndexGroup)
                    prefill_ready = index_group.gather_fp8_prefill(
                        self.index_group_index,
                        kv_c_and_k_pe_cache,
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                        attn_metadata,
                        chunk.req_start_idx,
                    )
                if uses_host_cache:
                    assert prefill_ready is not None
                    current_stream().wait_event(prefill_ready)
                elif self.kv_cache_dtype == "fp8_ds_mla":
                    ops.cp_gather_and_upconvert_fp8_kv_cache(
                        kv_c_and_k_pe_cache,
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                    )
                else:
                    ops.cp_gather_and_upconvert_nvfp4_kv_cache(
                        kv_c_and_k_pe_cache.view(torch.uint8),
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                    )

                chunk_q = q[chunk.tokens_slice]
                if self.pcp_dcp_kv_gather:
                    chunk_workspace, chunk_topk_indices_workspace, chunk_topk_length = (
                        self._gather_prefill_chunk(
                            chunk,
                            chunk_workspace,
                            topk_indices[chunk.tokens_slice],
                            attn_metadata,
                            fp8_metadata.prefill,
                        )
                    )
                else:
                    chunk_topk_indices_workspace = topk_indices[chunk.tokens_slice]
                    assert topk_length is not None
                    chunk_topk_length = topk_length[chunk.tokens_slice]

                chunk_out, chunk_lse = self._bf16_flash_mla_kernel(
                    chunk_q,
                    chunk_workspace,
                    chunk_topk_indices_workspace,
                    chunk_topk_length,
                    out=padded_out[chunk.tokens_slice],
                )
                attn_out[chunk.tokens_slice].copy_(chunk_out)
                del chunk_out, chunk_lse

        if self.pcp_dcp_kv_gather and lse is None:
            # No decode rows: the DCP merge still expects an LSE, of no rows.
            lse = q.new_empty((0, q.shape[1]), dtype=torch.float32)
        return attn_out, lse

    def _forward_fp8_kv_mixed_batch(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata | None" = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mixed batch FP8 forward path that treats all tokens as one batch.

        This is equivalent to main branch's approach and avoids the BF16
        prefill kernel which has head padding overhead when num_heads is small.
        Used when use_mixed_batch is True.

        The lse is only returned when DCP needs it, otherwise None.
        """
        fp8_metadata = kernel_metadata or attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8KernelMetadata)

        block_table = attn_metadata.block_table
        # req_id_per_token covers the whole batch; slice it to the MQA tokens
        # (q may exclude prefill tokens routed to dense MHA).
        req_id_per_token = attn_metadata.req_id_per_token[: topk_indices.shape[0]]
        kv_pages, block_stride_rows = _fp8_kv_pages(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if self.dcp_world_size > 1:
            # The indexer emits global token ids; keep this rank's shard and
            # convert to local slots. compact_valid_to_front=False keeps the
            # scattered -1s, which the fp8 kernel masks natively and the
            # empty-row neutralization below relies on. req_id is sliced to
            # topk_indices rows (the converter grids from req_id).
            topk_indices = triton_filter_and_convert_dcp_index(
                req_id_per_token,
                block_table,
                topk_indices,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                compact_valid_to_front=False,
            )
        else:
            # Convert per-request indices to global slots (decode) or workspace
            # offsets (prefill).
            decode_only = (
                attn_metadata.num_decode_tokens
                == attn_metadata.num_actual_tokens
                == topk_indices.shape[0]
            )
            if decode_only:
                topk_indices = self._convert_logical_to_physical_topk(
                    topk_indices,
                    attn_metadata,
                    block_stride_rows=block_stride_rows,
                    return_valid_counts=False,
                )
            else:
                topk_indices = triton_convert_req_index_to_global_index(
                    req_id_per_token,
                    block_table,
                    topk_indices,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                )

        _attn_out, _lse = self._fp8_flash_mla_kernel(
            q=q.unsqueeze(0),  # unsqueeze to add batch_dim: (T, H, D) -> (1, T, H, D)
            kv_c_and_k_pe_cache=kv_pages,
            topk_indices=topk_indices.unsqueeze(0),  # (T, topk) -> (1, T, topk)
            kernel_metadata=fp8_metadata,
        )
        # Output is (1, T, H, D_v), squeeze back to (T, H, D_v)
        out = _attn_out.squeeze(0)

        if not self.need_to_return_lse_for_decode:
            return out, None

        # Kernel LSE is (1, H, T); the DCP merge consumes (T, H).
        lse = _lse.squeeze(0).transpose(0, 1)
        # Rows where this rank owns none of the selected tokens (all indices
        # -1) have undefined out/lse; (0, -inf) is the identity element of the
        # cross-rank LSE merge, so it drops this rank from those rows.
        empty_rows = (topk_indices == -1).all(dim=-1)
        out.masked_fill_(empty_rows.view(-1, 1, 1), 0.0)
        lse.masked_fill_(empty_rows.view(-1, 1), float("-inf"))
        # The head-padding slice above can leave `out` non-contiguous, and the
        # merge feeds it to reduce_scatter.
        return out.contiguous(), lse

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q shape: (batch, seq_len, num_heads, head_dim)
        actual_num_heads = q.size(2)
        padded_num_heads = self.fp8_decode_padded_heads

        # Pad query if needed (kernel only supports h_q = 64 or 128)
        if actual_num_heads < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for FP8 sparse decode kernel"
            )
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_num_heads, q.size(3)))
            q_padded[:, :, :actual_num_heads, :] = q
            q = q_padded

        out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
        )

        # Slice output and lse back to actual head count if we padded
        if actual_num_heads < padded_num_heads:
            out = out[:, :, :actual_num_heads, :]
            lse = lse[:, :actual_num_heads, :]

        return out, lse

    def _host_backed_fp8_decode(
        self,
        q: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
        num_decodes: int,
    ) -> torch.Tensor:
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        physical_topk = self.index_group.convert_logical_to_physical_topk(
            self.index_group_index,
            topk_indices,
            attn_metadata,
            block_stride_rows=None,
            return_valid_counts=False,
        )
        assert isinstance(physical_topk, torch.Tensor)
        q = reshape_query_for_spec_decode(q, num_decodes)
        physical_topk = physical_topk.view(num_decodes, q.shape[1], -1)
        output, _ = self._fp8_flash_mla_kernel(
            q=q,
            kv_c_and_k_pe_cache=self.index_group.physical_kv_cache(
                self.index_group_index
            ),
            topk_indices=physical_topk,
            kernel_metadata=kernel_metadata,
        )
        return reshape_attn_output_for_spec_decode(output)

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        actual_num_heads: int | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        # NOTE(Chen): kernel requires num_local_head to be a multiple of 64.
        # Pad from q's head count, not self.num_heads: under DCP the heads are
        # all-gathered before this.
        if actual_num_heads is None:
            actual_num_heads = q.shape[1]
        padded_num_heads = (
            (actual_num_heads + self.prefill_padding - 1)
            // self.prefill_padding
            * self.prefill_padding
        )
        if q.shape[1] < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for BF16 sparse prefill kernel"
            )
            if out is None:
                q_padded = q.new_empty((q.shape[0], padded_num_heads, q.shape[2]))
            else:
                *_, q_padded, _, _ = current_workspace_manager().get_simultaneous(
                    *self.workspace_specs
                )
                q_padded = q_padded[:num_tokens]
                q_padded[:, actual_num_heads:].zero_()
            q_padded[:, :actual_num_heads, :] = q
            q = q_padded

        topk_indices = topk_indices.view(num_tokens, 1, -1)
        output, _, lse = flash_mla_sparse_fwd(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            self.softmax_scale,
            topk_length=topk_length,
            out=out,
        )

        output = output[:, :actual_num_heads, :]
        lse = lse[:, :actual_num_heads]
        return output, lse

    # This used bf16 decode kernel which keep the same logic as _fp8_flash_mla_kernel
    def _bf16_flash_mla_kernel_with_kvcache(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseBF16Metadata.BF16KernelMetadata,
        actual_num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q shape: (batch, seq_len, num_heads, head_dim)
        # MetaX BF16 DCP receives gathered heads: these can cross the 64-head
        # boundary even when the local TP head count fits in 64.
        padded_num_heads = self._compute_bf16_decode_padded_heads(q.size(2))

        # Pad query if needed (kernel only supports h_q = 64 or 128)
        if q.size(2) < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for BF16 sparse decode kernel"
            )
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_num_heads, q.size(3)))
            q_padded[:, :, :actual_num_heads, :] = q
            q = q_padded

        attn_out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            cache_seqlens=kernel_metadata.cache_lens,
            head_dim_v=512,
            tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
            softmax_scale=self.softmax_scale,
            indices=topk_indices,
        )

        attn_out = attn_out[:, :, :actual_num_heads, :]
        lse = lse[:, :actual_num_heads, :]
        return attn_out, lse

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata | FlashMLASparseBF16Metadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode

        # Concatenate q if it's a tuple (ql_nope, q_pe)
        actual_num_heads = self.num_heads
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q_concat_buffer, *_ = current_workspace_manager().get_simultaneous(
                *self.workspace_specs
            )
            q = q_concat_buffer[: ql_nope.shape[0]]
            if q_pe.size(-1) == 0:
                # NoPE (GLM5Next): concat_mla_q requires rope_dim == 64,
                # copy directly into the head-padded buffer instead.
                q[:, : ql_nope.shape[1], : self.kv_lora_rank].copy_(ql_nope)
                if self.q_head_size > self.kv_lora_rank:
                    q[..., self.kv_lora_rank :].zero_()
            else:
                ops.concat_mla_q(ql_nope, q_pe, q)
            # NOTE(metax): concat_mla_q writes only real heads. The BF16
            # kernels also read the padded heads from this shared workspace.
            q[:, ql_nope.shape[1] :].zero_()
        else:
            actual_num_heads = q.shape[1]
            if q.shape[-1] < self.q_head_size:
                # DCP gathers the unpadded NoPE query.
                q = F.pad(q, (0, self.q_head_size - q.shape[-1]))

        num_actual_toks = q.shape[0]

        # Get topk indices
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]

        use_fp8_cache = self.kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS

        if not use_fp8_cache:
            # NOTE(metax): num_actual_tokens can include the graph bucket tail.
            # Mask on device so replay follows updated request boundaries and
            # cannot interpret stale indexer rows as cache slots for request 0.
            assert isinstance(attn_metadata, FlashMLASparseBF16Metadata)
            is_padding = self._decode_row_padding(
                attn_metadata, num_actual_toks, q.device
            )
            if isinstance(
                attn_metadata.bf16_extra_metadata,
                FlashMLASparseBF16Metadata.BF16KernelMetadata,
            ):
                # CP converts directly on the current stream. The ordinary
                # decode path masks after its shared side-stream conversion.
                topk_indices = topk_indices.masked_fill(is_padding[:, None], -1)

        lse: torch.Tensor | None = None

        if not use_fp8_cache:  # bf16 cache
            if isinstance(
                attn_metadata.bf16_extra_metadata,
                FlashMLASparseBF16Metadata.BF16KernelMetadata,
            ):
                attn_out, lse = self._forward_bf16_cp(
                    q,
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    attn_metadata,
                    actual_num_heads,
                )
                return attn_out, lse if self.dcp_world_size > 1 else None
            if attn_metadata.bf16_use_mixed_batch:
                attn_out, bf16_lse = self._forward_bf16_kv(
                    q,
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    attn_metadata,
                    actual_num_heads,
                )
                if self.need_to_return_lse_for_decode:
                    lse = bf16_lse
            else:
                attn_out = self._forward_bf16_kv_separate_prefill_decode(
                    q,
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    attn_metadata,
                    actual_num_heads,
                    row_padding=is_padding,
                )
            attn_out.masked_fill_(is_padding[:, None, None], 0)
        elif use_fp8_cache:
            assert isinstance(attn_metadata, FlashMLASparseMetadata)
            if attn_metadata.fp8_use_mixed_batch:
                attn_out, lse = self._forward_fp8_kv_mixed_batch(
                    q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
                )
            else:
                attn_out, lse = self._forward_fp8_kv_separate_prefill_decode(
                    q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
                )

        return attn_out, lse
