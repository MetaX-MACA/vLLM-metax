# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""

import copy
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    canonicalize_singleton_dim_strides,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
)
from vllm_metax.third_party.fa_interface import (
    is_fa2_head_size_supported,
    FA_KERNEL_BLOCK_SIZES,
    is_fa_kernel_block_size_supported,
)
from vllm_metax.v1.attention.backends.fa_utils import (
    flash_attn_supports_kv_cache_dtype,
    flash_attn_supports_quant_query_input,
    get_flash_attn_version,
    is_fa_version_supported,
    is_flash_attn_varlen_func_available,
    uses_fa4_hd256_kernel,
    FA3_SUPPORTED_HDIM_FP8,
)
from vllm.v1.attention.backends.utils import (
    fill_mm_prefix_query_ranges,
    get_dcp_local_seq_lens,
    get_num_attention_heads_from_layers,
)
from vllm.v1.attention.ops.dcp import (
    cp_lse_ag_out_rs,
    dcp_a2a_lse_reduce,
)

# --------------------------------------------------------------
# Note: use Maca's merge_attn_states to get cuda kernel invoked
# --------------------------------------------------------------
from vllm_metax.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)
from vllm.v1.worker.workspace import current_workspace_manager

if is_flash_attn_varlen_func_available():
    from vllm_metax.v1.attention.backends.fa_utils import (
        flash_attn_supports_sinks,
        flash_attn_varlen_func,
        get_scheduler_metadata,
        reshape_and_cache_flash,
        flash_attn_with_kvcache,  # used for prefill decode split
    )
import vllm.envs as envs
from vllm.config import (
    VllmConfig,
    get_current_vllm_config_or_none,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dcp_world_size_and_rank,
)
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,  # used for prefill decode split
    reshape_attn_output_for_spec_decode,  # used for prefill decode split with mtp
    reshape_query_for_spec_decode,  # used for prefill decode split with mtp
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.cp_utils import (
    should_skip_dcp_context_attention,
    should_split_fa2_dcp_context_attention,
    split_dcp_context_queries,
)
from vllm_metax.v1.attention.backends.cp_utils import (
    run_split_fa2_dcp_context_attention,
)

# --------------------------------------------------------------
# Note: used for prefill decode split with mtp on maca
# --------------------------------------------------------------
from vllm_metax.model_executor.layers.attention.mla_attention import QueryLenSupport
import vllm_metax.envs as mx_envs
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend


logger = init_logger(__name__)


@register_backend(AttentionBackendEnum.FLASH_ATTN)
class MacaFlashAttentionBackend(AttentionBackend):
    supports_kv_cache_update_bypass: bool = True

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]
    head_size_v: int | None = None

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        if kv_cache_spec is not None and is_fa_kernel_block_size_supported(
            kv_cache_spec.block_size
        ):
            return [kv_cache_spec.block_size]
        return list(FA_KERNEL_BLOCK_SIZES)

    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        # MetaX FA2 cannot express the prefix-visible R-SWA mask. Let the
        # selector choose the Triton/Flex implementation instead.
        return False

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """FlashAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        fa_version = get_flash_attn_version()
        return fa_version is not None and fa_version >= 3

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["FlashAttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return (
            is_fa_version_supported(2) and is_fa2_head_size_supported(head_size)
        ) or (is_fa_version_supported(3) and head_size in FA3_SUPPORTED_HDIM_FP8)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return True
        if kv_cache_dtype not in cls.supported_kv_cache_dtypes:
            return False
        if is_quantized_kv_cache(kv_cache_dtype):
            return flash_attn_supports_kv_cache_dtype(kv_cache_dtype)
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # NOTE(MetaX): FA2 launches do not consume mm_prefix_query_range_tensor.
        # Reject PrefixLM until its bidirectional mask is implemented here.
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        if not is_flash_attn_varlen_func_available():
            return False
        return flash_attn_supports_sinks()

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if use_mm_prefix:
            return (
                "MetaX FlashAttention does not support mm_prefix attention masks, "
                "please switch to triton attention backend"
            )

        if has_sink and (dtype != torch.bfloat16 or head_size not in (64, 192)):
            return "MetaX FlashAttention sinks require BF16 and head_size 64 or 192"

        if (
            get_flash_attn_version(
                kv_cache_dtype=kv_cache_dtype,
                head_size=head_size,
                head_size_v=cls.head_size_v,
                has_sinks=has_sink,
                device_capability=device_capability,
            )
            is None
        ):
            return "No MetaX FlashAttention version supports these dimensions, dtype, and features"

        return None


@dataclass
class FlashAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    # /------------------------  Metax Modification -------------------------\
    # For the non-DCP split-forward path.
    split_decode_num_reqs: int
    split_decode_num_tokens: int
    split_decode_seq_lens: torch.Tensor | None
    split_decode_block_table: torch.Tensor | None
    split_decode_bucket_query_lens: tuple[int, ...] | None
    split_decode_bucket_req_bounds: tuple[tuple[int, int], ...] | None
    split_decode_bucket_token_bounds: tuple[tuple[int, int], ...] | None

    split_prefill_num_reqs: int
    split_prefill_num_tokens: int
    split_prefill_query_start_loc: torch.Tensor | None
    split_prefill_max_seq_len: int
    split_prefill_block_table: torch.Tensor | None
    # [split_prefill_num_reqs + 1], cumulative full KV lengths.
    split_prefill_cu_seqlens_k: torch.Tensor | None
    # \------------------------- Metax Modification -------------------------/

    # For GQA DCP
    max_dcp_context_kv_len: int | None = None
    # [num_reqs], rank-local context KV lengths; aligned with upstream vLLM.
    dcp_context_kv_lens: torch.Tensor | None = None
    # [num_reqs + 1], cumulative form required by the MetaX FlashAttention API.
    dcp_context_cu_seqlens_k: torch.Tensor | None = None
    # calc the max query length for DCP context attention in split
    dcp_context_prefill_max_query_len: int = 0

    # Split counts for FA2 DCP context attention. num_prefill_* tracks
    # context-bearing extend rows; pure prefills do not attend to DCP context.
    num_decode_reqs: int = 0
    num_prefill_reqs: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    max_num_splits: int = 0

    causal: bool | torch.Tensor = True

    # PrefixLM bidirectional range containing each scheduled query token.
    # Shape: (num_actual_tokens, 2) int32, absolute [start, end] bounds;
    # (-1, -1) for query tokens outside every multimodal range.
    mm_prefix_query_range_tensor: torch.Tensor | None = None

    # Reference Sliding Window Attention (R-SWA) fields.
    # rswa_prefix_lens:  per-request prompt lengths [num_reqs], int32, CUDA.
    # rswa_window:       sliding window size (scalar int, for logic checks).
    # rswa_window_tensor: [1] int32 CUDA tensor — pre-allocated in build() so
    #   no CPU→CUDA copy is needed inside forward() during CUDA graph capture.
    # Only populated when the model uses R-SWA (Unlimited-OCR).
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None
    rswa_window_tensor: torch.Tensor | None = None


def _get_sliding_window_configs(
    vllm_config: VllmConfig,
) -> set[tuple[int, int] | None]:
    """Get the set of all sliding window configs used in the model.

    Only inspects FlashAttentionImpl layers, including implementations wrapped
    by a composite backend. Other backends (e.g. TurboQuant, MLA) use their own
    metadata builders and are skipped.
    """
    sliding_window_configs: set[tuple[int, int] | None] = set()
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    for layer in layers.values():
        for impl in layer.impl.get_impl_variants():
            if isinstance(impl, FlashAttentionImpl):
                sliding_window_configs.add(impl.sliding_window)
    return sliding_window_configs


def _maybe_symmetrize_window(
    window: tuple[int, int] | None,
    causal: bool | torch.Tensor,
) -> tuple[int, int] | None:
    """Make a causal sliding window ``(w, 0)`` symmetric ``(w, w)`` when attention
    is non-causal, so bidirectional queries attend in both directions. Leaves
    full-attention ``(-1, -1)`` and already-symmetric windows untouched.
    """
    non_causal = isinstance(causal, torch.Tensor) or causal is False
    if window is not None and window[0] >= 0 and window[1] == 0 and non_causal:
        return (window[0], window[0])
    return window


def _build_decode_query_len_buckets(
    query_start_loc_cpu: torch.Tensor,
    num_decodes: int,
    num_decode_tokens: int,
) -> tuple[
    tuple[int, ...] | None,
    tuple[tuple[int, int], ...] | None,
    tuple[tuple[int, int], ...] | None,
]:
    """Build contiguous decode buckets keyed by query length.

    Groups consecutive requests with the same query length into buckets,
    excluding padding requests (query_len == 0).
    """
    if num_decodes <= 1:
        return None, None, None

    decode_query_lens = (
        query_start_loc_cpu[1 : num_decodes + 1] - query_start_loc_cpu[:num_decodes]
    ).tolist()

    # Validate token count consistency
    if num_decode_tokens != sum(decode_query_lens):
        padded_query_len, remainder = divmod(num_decode_tokens, num_decodes)
        # Only uniform padding is supported
        if remainder != 0 or any(
            query_len not in (0, padded_query_len) for query_len in decode_query_lens
        ):
            raise RuntimeError(
                "FLASH_ATTN decode bucketing only supports padded decode batches "
                "when they are padded to a uniform query length."
            )
        return None, None, None

    # Early exit if all query lengths are uniform (no bucketing needed)
    first_query_len = decode_query_lens[0]
    if all(query_len == first_query_len for query_len in decode_query_lens):
        return None, None, None

    # Group consecutive requests by query length
    bucket_query_lens: list[int] = []
    bucket_req_bounds: list[tuple[int, int]] = []
    bucket_token_bounds: list[tuple[int, int]] = []

    # [len=1, len=1, len=0(padding), len=2, len=2]
    # bucket(1): bucket_query_lens=(1,), bucket_req_bounds=(0,2), token_bounds=(0,2)
    # bucket(2): bucket_query_lens=(2,), bucket_req_bounds=(3,5), token_bounds=(2,4)
    req_idx = 0
    while req_idx < num_decodes:
        query_len = decode_query_lens[req_idx]
        if query_len == 0:
            # Skip padding requests
            req_idx += 1
            continue

        # Find the end of this bucket (contiguous requests with same query_len)
        bucket_start = req_idx
        while req_idx < num_decodes and decode_query_lens[req_idx] == query_len:
            req_idx += 1

        bucket_query_lens.append(query_len)
        bucket_req_bounds.append((bucket_start, req_idx))
        bucket_token_bounds.append(
            (
                int(query_start_loc_cpu[bucket_start].item()),
                int(query_start_loc_cpu[req_idx].item()),
            )
        )

    if not bucket_query_lens:
        return None, None, None

    return (
        tuple(bucket_query_lens),
        tuple(bucket_req_bounds),
        tuple(bucket_token_bounds),
    )


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):
    # /------------------------  Metax Modification -------------------------\
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    # Defines the level of query length support for this backend.
    # - SINGLE_ONLY: Only single-token queries (no spec decode support)
    # - UNIFORM: Supports uniform multi-token queries (spec decode with uniform lengths)
    # - VARLEN: Supports variable-length queries (spec decode with mixed lengths)
    # If set to UNIFORM or VARLEN, this will increase `reorder_batch_threshold` when
    # speculative decoding is enabled.
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.UNIFORM
    group_decodes_by_query_len: bool = True

    # The threshold for reordering the batch into decode and prefill requests.
    # If > 1, the batch will be reordered such that requests with
    # query length <= threshold are classified as decode requests.
    # Use `query_len_support` (above) to set this automatically
    # when speculative decoding is enabled.
    reorder_batch_threshold: int = 1  # process small prefills with decode pathway
    # \------------------------- Metax Modification -------------------------/

    supports_update_block_table: bool = True

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: "KVCacheSpec",
    ) -> AttentionCGSupport:
        return cls._cudagraph_support

    def _get_scheduler_metadata(
        self,
        *,
        aot_schedule: bool,
        batch_size: int,
        cu_query_lens: torch.Tensor,
        max_query_len: int,
        seqlens: torch.Tensor,
        max_seq_len: int,
        causal: bool | torch.Tensor,
        max_num_splits: int,
    ) -> torch.Tensor | None:
        if not aot_schedule:
            return None

        cache_dtype = self.cache_config.cache_dtype
        if is_quantized_kv_cache(cache_dtype):
            qkv_dtype = current_platform.fp8_dtype()
        else:
            qkv_dtype = self.kv_cache_dtype
        return get_scheduler_metadata(  # type: ignore[func-returns-value]
            batch_size=batch_size,
            max_seqlen_q=max_query_len,
            max_seqlen_k=max_seq_len,
            num_heads_q=self.num_heads_q * self.dcp_world_size,
            num_heads_kv=self.num_heads_kv,
            headdim=self.headdim,
            cache_seqlens=seqlens,
            qkv_dtype=qkv_dtype,
            cu_seqlens_q=cu_query_lens,
            page_size=self.block_size,
            causal=causal,
            window_size=_maybe_symmetrize_window(self.aot_sliding_window, causal),
            num_splits=max_num_splits,
        )

    def _store_scheduler_metadata(
        self, scheduler_metadata: torch.Tensor | None
    ) -> torch.Tensor | None:
        if self.use_full_cuda_graph and scheduler_metadata is not None:
            n = scheduler_metadata.shape[0]
            assert self.scheduler_metadata is not None
            self.scheduler_metadata[:n] = scheduler_metadata
            # NOTE(woosuk): We should zero out the rest of the scheduler
            # metadata to guarantee the correctness. Otherwise, some thread
            # blocks may use the invalid scheduler metadata and overwrite the
            # output buffer.
            self.scheduler_metadata[n:] = 0
            return self.scheduler_metadata[:n]
        return scheduler_metadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.attention_config = vllm_config.attention_config

        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or self.model_config.get_num_attention_heads(self.parallel_config)
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.kv_cache_dtype = kv_cache_spec.dtype
        self.headdim = kv_cache_spec.head_size
        self.block_size = kv_cache_spec.block_size

        self.max_num_splits = 0  # No upper bound on the number of splits.
        # NOTE(metax): still we don't support aot on FA3
        self.aot_schedule = False

        if not self._is_kernel_block_size_supported():
            raise ValueError(
                f"Unsupported FlashAttention kernel block size {self.block_size}; "
                f"expected a power of two of at least {FA_KERNEL_BLOCK_SIZES[0]}"
            )
        self.fa4_hd256 = False

        # /------------------------  Metax Modification -------------------------\
        # In order to support the variable-length query in speculative decoding efficiently,
        # we need to reorder the batch such that decode requests are grouped by their query lengths.
        # This allows FlashAttention to bucket queries of similar lengths together, which
        # is important for performance.
        #
        # The `reorder_batch_threshold` is set to 1 by default to allow small prefill requests
        # to be processed through the decode pathway, which can be more efficient for short sequences.
        # If `group_decodes_by_query_len` is False, we will not perform this reordering and all decode
        # requests will be treated the same regardless of their query length, which may lead to suboptimal
        # performance for variable-length decode batches.
        #
        # By setting `query_len_support` to VARLEN, we indicate that this backend can handle variable-length
        # queries, and we adjust the batch reordering logic accordingly in `_may_reorder_batch`, which is hooked
        # in vllm_metax/patch/optimizations/speculative_decode_perf.py.
        self.group_decodes_by_query_len = (
            self.vllm_config.speculative_config.num_speculative_tokens > 0
            if self.vllm_config.speculative_config is not None
            else False
        )
        FlashAttentionMetadataBuilder.query_len_support = (
            QueryLenSupport.VARLEN
            if self.group_decodes_by_query_len
            else QueryLenSupport.UNIFORM
        )

        self._init_reorder_batch_threshold(self.reorder_batch_threshold, True)
        # \------------------------- Metax Modification -------------------------/

        self.dcp_world_size, self.dcp_rank = get_dcp_world_size_and_rank(
            kv_cache_spec.dcp_sharded
        )

        # Fused draft decode reuses the captured metadata object across draft
        # steps. For DCP, build-time host-side decisions such as
        # skip_dcp_context_attention() can change the metadata shape/control
        # path (for example max_dcp_context_kv_len), and those Python-side
        # fields are not refreshed in-place between graph replays. Keep the
        # fused path disabled until DCP gets a full replay-safe refresh model.
        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1

        self.cp_kv_cache_interleave_size = (
            self.parallel_config.cp_kv_cache_interleave_size
        )

        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        self.max_cudagraph_size = self.compilation_config.max_cudagraph_capture_size

        # Keep split-prefill K offsets at a stable address.
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self._split_prefill_cu_seqlens_k = torch.zeros(
            max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )

        if self.use_full_cuda_graph and self.aot_schedule:
            # FA3 scheduler_metadata size: 1 + round_up(batch_size, 4) * 4
            # The +1 is for the tile_count_semaphore (synchronization).
            # The 4 slots per batch element (num_prepare_batch_vectors) are:
            #   prepare_varlen + dynamic_split + sort_batches + head_swizzle
            # See: https://github.com/vllm-project/flash-attention/blob/5824e6e/hopper/flash_api.cpp#L664-L671  # noqa: E501
            max_batch_size = max(
                vllm_config.scheduler_config.max_num_seqs,
                self.max_cudagraph_size or 0,
            )
            self.scheduler_metadata = torch.zeros(
                1 + round_up(max_batch_size, 4) * 4,
                dtype=torch.int32,
                device=self.device,
            )
            # When using cuda graph, we need to set the upper bound of the
            # number of splits so that large enough intermediate buffers are
            # pre-allocated during capture.
            self.max_num_splits = (
                self.attention_config.flash_attn_max_num_splits_for_cuda_graph
            )

        if self.dcp_world_size > 1:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self._dcp_context_kv_lens = torch.zeros(
                max_num_reqs,
                dtype=torch.int32,
                device=self.device,
            )
            self._dcp_context_cu_seqlens_k = torch.zeros(
                max_num_reqs + 1,
                dtype=torch.int32,
                device=self.device,
            )

        # Sliding window size to be used with the AOT scheduler will be
        # populated on first build() call.
        self.aot_sliding_window: tuple[int, int] | None = None

        # R-SWA: persistent CUDA-graph-safe buffers owned by this builder.
        self.rswa_window: int | None = self.model_config.rswa_window
        if self.rswa_window is not None:
            raise NotImplementedError("MetaX FlashAttention does not support R-SWA")
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        self.persistent_rswa_window_tensor: torch.Tensor | None = None
        if self.rswa_window is not None:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.persistent_rswa_prefix_lens = torch.zeros(
                max_num_reqs, dtype=torch.int32, device=self.device
            )
            self.persistent_rswa_window_tensor = torch.tensor(
                [self.rswa_window], dtype=torch.int32, device=self.device
            )

        # mm_prefix: persistent staging + device buffers owned by this builder,
        # sized by scheduled query tokens so build() never allocates.
        self.mm_prefix_query_ranges_cpu: torch.Tensor | None = None
        self.mm_prefix_query_ranges_np: np.ndarray | None = None
        self.mm_prefix_query_ranges_gpu: torch.Tensor | None = None
        if self.model_config.is_mm_prefix_lm:
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.mm_prefix_query_ranges_cpu = torch.empty(
                (max_num_tokens, 2), dtype=torch.int32, pin_memory=PIN_MEMORY
            )
            self.mm_prefix_query_ranges_np = self.mm_prefix_query_ranges_cpu.numpy()
            self.mm_prefix_query_ranges_gpu = torch.empty(
                (max_num_tokens, 2), dtype=torch.int32, device=self.device
            )

    def _is_kernel_block_size_supported(self) -> bool:
        """Return whether the metadata builder accepts ``self.block_size``.

        FlashAttention backends normally require a power-of-two kernel-facing
        page size. Subclasses that consume manager pages directly (for example
        Qwen4Exp QSA Triton, which gets a 16-aligned hybrid block size) may
        override this instead of relaxing the shared validator for every backend.
        """
        return is_fa_kernel_block_size_supported(self.block_size)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        """fast_build disables AOT scheduling, used when there will be few
        iterations i.e. spec-decode
        """
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping
        causal = common_attn_metadata.causal

        # /------------------------  Metax Modification -------------------------\
        (
            split_decode_num_reqs,
            split_prefill_num_reqs,
            split_decode_num_tokens,
            split_prefill_num_tokens,
        ) = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold,
            require_uniform=(self.query_len_support != QueryLenSupport.VARLEN),
        )

        assert split_decode_num_tokens + split_prefill_num_tokens == num_actual_tokens
        assert split_decode_num_reqs + split_prefill_num_reqs == num_reqs
        # \------------------------- Metax Modification -------------------------/

        # Disable AOT schedule for spec-decode proposer (not worth the overhead)
        # and for batch invariance (schedule varies with max_seqlen_q/k).
        aot_schedule = (
            self.aot_schedule and not fast_build and not envs.VLLM_BATCH_INVARIANT
        )

        if self.aot_sliding_window is None:
            self.aot_sliding_window = (-1, -1)
            # For the AOT scheduler we need the sliding window value to be
            # constant for all layers to. We have to populate this on the first
            # build() call so the layers are constructed (cannot populate)
            # in __init__.
            if aot_schedule:
                sliding_window_configs = _get_sliding_window_configs(self.vllm_config)
                if len(sliding_window_configs) == 1:
                    sliding_window_config = sliding_window_configs.pop()
                    if sliding_window_config is not None:
                        self.aot_sliding_window = sliding_window_config
                elif len(sliding_window_configs) > 1:
                    self.aot_schedule = False
                    aot_schedule = False

        max_num_splits = 0  # 0 means use FA3's heuristics, not CG compatible
        if (
            self.use_full_cuda_graph
            and self.max_cudagraph_size is not None
            and num_actual_tokens <= self.max_cudagraph_size
        ):
            # NOTE(woosuk): Setting num_splits > 1 may increase the memory
            # usage, because the intermediate buffers of size [num_splits,
            # num_heads, num_tokens, head_size] are allocated. Therefore,
            # we only set num_splits when using cuda graphs.
            max_num_splits = self.max_num_splits

        # /------------------------  Metax Modification -------------------------\
        # For the non-DCP split-forward path.
        if split_decode_num_reqs > 0:
            split_decode_seq_lens = common_attn_metadata.seq_lens[
                :split_decode_num_reqs
            ]
            split_decode_block_table = common_attn_metadata.block_table_tensor[
                :split_decode_num_reqs
            ]
            # If grouping decodes by query length, build buckets for the decode requests.
            # Each bucket will contain requests with the same query length.
            if self.group_decodes_by_query_len:
                (
                    split_decode_bucket_query_lens,
                    split_decode_bucket_req_bounds,
                    split_decode_bucket_token_bounds,
                ) = _build_decode_query_len_buckets(
                    common_attn_metadata.query_start_loc_cpu,
                    split_decode_num_reqs,
                    split_decode_num_tokens,
                )
            else:
                split_decode_bucket_query_lens = None
                split_decode_bucket_req_bounds = None
                split_decode_bucket_token_bounds = None
        else:
            split_decode_seq_lens = None
            split_decode_block_table = None
            split_decode_bucket_query_lens = None
            split_decode_bucket_req_bounds = None
            split_decode_bucket_token_bounds = None

        if split_prefill_num_reqs > 0:
            split_prefill_query_start_loc = (
                common_attn_metadata.query_start_loc[
                    split_decode_num_reqs : num_reqs + 1
                ]
                - common_attn_metadata.query_start_loc[split_decode_num_reqs]
            )
            split_prefill_seq_lens = common_attn_metadata.seq_lens[
                split_decode_num_reqs:num_reqs
            ]
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            split_prefill_max_seq_len = (
                int(seq_lens_cpu[split_decode_num_reqs:num_reqs].max().item())
                if seq_lens_cpu is not None
                else common_attn_metadata.max_seq_len
            )
            split_prefill_block_table = common_attn_metadata.block_table_tensor[
                split_decode_num_reqs:num_reqs
            ]
            split_prefill_cu_seqlens_k = self._split_prefill_cu_seqlens_k[
                : split_prefill_num_reqs + 1
            ]
            split_prefill_cu_seqlens_k[:1].zero_()
            torch.cumsum(
                split_prefill_seq_lens,
                dim=0,
                dtype=torch.int32,
                out=split_prefill_cu_seqlens_k[1:],
            )
        else:
            split_prefill_query_start_loc = None
            split_prefill_max_seq_len = 0
            split_prefill_block_table = None
            split_prefill_cu_seqlens_k = None
        # \------------------------- Metax Modification -------------------------/

        if envs.VLLM_BATCH_INVARIANT:
            max_num_splits = 1

        max_dcp_context_kv_len = 0
        dcp_context_kv_lens = None
        num_decode_reqs = 0
        num_prefill_reqs = 0
        num_decode_tokens = 0
        num_prefill_tokens = 0

        # --------------------
        # For metax GQA DCP
        dcp_context_cu_seqlens_k = None
        dcp_context_prefill_max_query_len = 0

        if self.dcp_world_size > 1:
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            context_kv_lens = seq_lens - query_lens
            local_context_kv_lens = get_dcp_local_seq_lens(
                context_kv_lens,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            self._dcp_context_kv_lens[:num_reqs] = local_context_kv_lens
            self._dcp_context_kv_lens[num_reqs:] = 0
            dcp_context_kv_lens = self._dcp_context_kv_lens[:num_reqs]

            skip_dcp_context_attention = False
            if common_attn_metadata.seq_lens_cpu_upper_bound is not None:
                query_lens_cpu = (
                    common_attn_metadata.query_start_loc_cpu[1 : num_reqs + 1]
                    - common_attn_metadata.query_start_loc_cpu[:num_reqs]
                )
                context_kv_lens_cpu = (
                    common_attn_metadata.seq_lens_cpu_upper_bound[:num_reqs]
                    - query_lens_cpu
                )
                skip_dcp_context_attention = should_skip_dcp_context_attention(
                    context_kv_lens_cpu
                )

            if max_query_len > 1:
                (
                    num_decode_reqs,
                    num_prefill_reqs,
                    num_decode_tokens,
                    num_prefill_tokens,
                ) = split_dcp_context_queries(
                    common_attn_metadata.query_start_loc_cpu,
                    common_attn_metadata.seq_lens_cpu_upper_bound,
                    max_query_len,
                    num_actual_tokens,
                )

                if num_prefill_reqs > 0:
                    prefill_q_lens_cpu = (
                        common_attn_metadata.query_start_loc_cpu[
                            num_decode_reqs + 1 : num_decode_reqs + num_prefill_reqs + 1
                        ]
                        - common_attn_metadata.query_start_loc_cpu[
                            num_decode_reqs : num_decode_reqs + num_prefill_reqs
                        ]
                    )
                    dcp_context_prefill_max_query_len = int(
                        prefill_q_lens_cpu.max().item()
                    )

            # After DCP distribution, the maximum number of tokens for any rank is
            # ceil(L / (N * I)) * I, where L is max_seq_len, N is dcp_world_size,
            # and I is cp_kv_cache_interleave_size.
            # This eliminates GPU->CPU sync while minimizing workspace over-allocation.
            if skip_dcp_context_attention:
                max_dcp_context_kv_len = 0
                scheduler_metadata = None
            else:
                num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
                max_dcp_context_kv_len = (
                    (max_seq_len + num_partitions - 1) // num_partitions
                ) * self.cp_kv_cache_interleave_size

                scheduler_metadata = self._get_scheduler_metadata(
                    aot_schedule=aot_schedule,
                    batch_size=num_reqs,
                    cu_query_lens=query_start_loc,
                    max_query_len=max_query_len,
                    seqlens=dcp_context_kv_lens,
                    max_seq_len=max_dcp_context_kv_len,
                    causal=False,
                    max_num_splits=max_num_splits,
                )
                # --------------------
                # For metax GQA DCP
                # Keep K offsets in persistent storage so full cudagraph replay
                # sees the runtime-updated DCP prefix sums.
                self._dcp_context_cu_seqlens_k[: num_reqs + 1].zero_()
                torch.cumsum(
                    dcp_context_kv_lens,
                    dim=0,
                    dtype=torch.int32,
                    out=self._dcp_context_cu_seqlens_k[1 : num_reqs + 1],
                )
                # Note(Metax): maca need it as its varlen func
                dcp_context_cu_seqlens_k = self._dcp_context_cu_seqlens_k[
                    : num_reqs + 1
                ]
        else:
            scheduler_metadata = self._get_scheduler_metadata(
                aot_schedule=aot_schedule,
                batch_size=num_reqs,
                cu_query_lens=query_start_loc,
                max_query_len=max_query_len,
                seqlens=seq_lens,
                max_seq_len=max_seq_len,
                causal=causal,
                max_num_splits=max_num_splits,
            )
        scheduler_metadata = self._store_scheduler_metadata(scheduler_metadata)

        if isinstance(causal, torch.Tensor) and causal.dtype != torch.int32:
            raise ValueError(
                f"Per-request causal tensor must be int32, got {causal.dtype}. "
                "Casting here would allocate a fresh tensor each build() and "
                "break FULL CUDA graph replay; allocate the buffer as int32."
            )

        attn_metadata = FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            # /------------------------  Metax Modification -------------------------\
            # For the non-DCP split-forward path.
            split_decode_num_reqs=split_decode_num_reqs,
            split_decode_num_tokens=split_decode_num_tokens,
            split_decode_seq_lens=split_decode_seq_lens,
            split_decode_block_table=split_decode_block_table,
            split_decode_bucket_query_lens=split_decode_bucket_query_lens,
            split_decode_bucket_req_bounds=split_decode_bucket_req_bounds,
            split_decode_bucket_token_bounds=split_decode_bucket_token_bounds,
            split_prefill_num_reqs=split_prefill_num_reqs,
            split_prefill_num_tokens=split_prefill_num_tokens,
            split_prefill_query_start_loc=split_prefill_query_start_loc,
            split_prefill_max_seq_len=split_prefill_max_seq_len,
            split_prefill_block_table=split_prefill_block_table,
            split_prefill_cu_seqlens_k=split_prefill_cu_seqlens_k,
            # \------------------------- Metax Modification -------------------------/
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            max_dcp_context_kv_len=max_dcp_context_kv_len,
            dcp_context_kv_lens=dcp_context_kv_lens,
            dcp_context_cu_seqlens_k=dcp_context_cu_seqlens_k,
            dcp_context_prefill_max_query_len=dcp_context_prefill_max_query_len,
            num_decode_reqs=num_decode_reqs,
            num_prefill_reqs=num_prefill_reqs,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            scheduler_metadata=scheduler_metadata,
            max_num_splits=max_num_splits,
            causal=causal,
        )

        # Compute mm_prefix range tensor if the batch contains
        # multimodal tokens with bidirectional ranges.  Built for every FA
        # group; Gemma4 nulls the field for its non-sliding layers.
        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None and self.mm_prefix_query_ranges_np is not None:
            # The upper bound is exact for prefill rows, which is where
            # mm_prefix ranges live; decode rows only ever get an optimistic
            # (larger) context, moving them further past every range.
            assert common_attn_metadata.seq_lens_cpu_upper_bound is not None, (
                "mm_prefix requires seq_lens_cpu_upper_bound"
            )
            num_mm_tokens = fill_mm_prefix_query_ranges(
                self.mm_prefix_query_ranges_np,
                mm_ranges,
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.seq_lens_cpu_upper_bound,
            )
            if num_mm_tokens > 0:
                assert self.mm_prefix_query_ranges_cpu is not None
                assert self.mm_prefix_query_ranges_gpu is not None
                mm_query_ranges = self.mm_prefix_query_ranges_gpu[:num_mm_tokens]
                mm_query_ranges.copy_(
                    self.mm_prefix_query_ranges_cpu[:num_mm_tokens],
                    non_blocking=True,
                )
                attn_metadata.mm_prefix_query_range_tensor = mm_query_ranges

        # R-SWA: copy prefix lengths into persistent buffers (outside the
        # compiled region) so forward() never allocates during CUDA graph
        # capture.  rswa_window is a static model config scalar read here.
        if (
            self.rswa_window is not None
            and common_attn_metadata.rswa_prefix_lens is not None
        ):
            assert self.persistent_rswa_prefix_lens is not None
            assert self.persistent_rswa_window_tensor is not None
            src = common_attn_metadata.rswa_prefix_lens
            rswa_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            rswa_prefix_lens.copy_(src[:num_reqs], non_blocking=True)
            attn_metadata.rswa_prefix_lens = rswa_prefix_lens
            attn_metadata.rswa_window = self.rswa_window
            attn_metadata.rswa_window_tensor = self.persistent_rswa_window_tensor

        return attn_metadata

    def update_block_table(
        self,
        metadata: FlashAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> FlashAttentionMetadata:
        new_metadata = copy.copy(metadata)
        new_metadata.block_table = blk_table
        new_metadata.split_prefill_block_table = (
            blk_table[metadata.split_decode_num_reqs :]
            if metadata.split_prefill_num_reqs > 0
            else None
        )
        new_metadata.split_decode_block_table = (
            blk_table[: metadata.split_decode_num_reqs]
            if metadata.split_decode_num_reqs > 0
            else None
        )
        new_metadata.slot_mapping = slot_mapping
        return new_metadata

    def update_draft_decode_metadata(self, metadata: FlashAttentionMetadata) -> None:
        if metadata.scheduler_metadata is None:
            return

        num_reqs = metadata.num_decode_reqs or metadata.seq_lens.shape[0]

        assert self.dcp_world_size == 1

        scheduler_metadata = self._get_scheduler_metadata(
            aot_schedule=True,
            batch_size=num_reqs,
            cu_query_lens=metadata.query_start_loc,
            max_query_len=metadata.max_query_len,
            seqlens=metadata.seq_lens,
            max_seq_len=metadata.max_seq_len,
            causal=metadata.causal,
            max_num_splits=metadata.max_num_splits,
        )

        metadata.scheduler_metadata = self._store_scheduler_metadata(scheduler_metadata)


class FlashAttentionImpl(AttentionImpl):
    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True

    _flash_attn_varlen = staticmethod(flash_attn_varlen_func)

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return kv_cache.transpose(1, 2).split(self.head_size, dim=-1)

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        vllm_config = get_current_vllm_config_or_none()
        uses_kv_cache = attn_type not in (
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        )
        # The final KV cache block size is unavailable during construction.
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
            head_size_v=getattr(self, "head_size_v", None),
            has_sinks=sinks is not None,
            kv_cache_dtype=kv_cache_dtype,
        )
        if self.vllm_flash_attn_version is None:
            if (
                vllm_config is not None
                and vllm_config.attention_config.flash_attn_version == 2
                and kv_cache_dtype in ("fp8", "fp8_e4m3")
            ):
                raise ValueError(
                    "FP8 KV cache requires FA3, but flash_attn_version=2 "
                    "was explicitly requested."
                )
            raise ValueError(
                "No compatible MetaX FlashAttention version for this layer"
            )
        if (
            is_quantized_kv_cache(kv_cache_dtype)
            and vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
        ):
            # NOTE(metax): DCP mixes FP8 Q/cache with unquantized new K/V;
            # its scale and mixed-dtype contracts are not implemented yet.
            raise NotImplementedError(
                "MetaX FlashAttention FP8 KV with DCP is not implemented"
            )
        self.fa4_hd256 = self.vllm_flash_attn_version == 4 and uses_fa4_hd256_kernel(
            head_size
        )
        if self.fa4_hd256 and not uses_kv_cache and sliding_window is not None:
            # The hd256 kernel requires seqused_k for local attention.
            logger.warning_once(
                "FA4's Blackwell head_size=256 kernel does not support local "
                "attention on encoder inputs, defaulting to FA version 2."
            )
            self.vllm_flash_attn_version = 2
            self.fa4_hd256 = False
        logger.info_once(
            "Using FlashAttention version %s",
            self.vllm_flash_attn_version,
        )
        # Cache the batch invariant result for use in forward passes
        self.batch_invariant_enabled = envs.VLLM_BATCH_INVARIANT

        if is_quantized_kv_cache(
            self.kv_cache_dtype
        ) and not flash_attn_supports_kv_cache_dtype(
            self.kv_cache_dtype,
            requires_alibi=alibi_slopes is not None,
            head_size=head_size,
            has_sinks=sinks is not None,
        ):
            raise NotImplementedError(
                f"FlashAttention does not support {self.kv_cache_dtype}"
                " kv-cache on this device."
            )

        self.sinks = sinks
        if self.sinks is not None:
            if self.sinks.dtype != torch.bfloat16 or head_size not in (64, 192):
                raise ValueError(
                    "MetaX FlashAttention requires BF16 sinks and head_size 64 or 192"
                )
            assert flash_attn_supports_sinks(self.vllm_flash_attn_version)
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )

        self.supports_quant_query_input = flash_attn_supports_quant_query_input(
            self.vllm_flash_attn_version
        )

        dcp_a2a = (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.dcp_comm_backend == "a2a"
        )
        self.dcp_combine = dcp_a2a_lse_reduce if dcp_a2a else cp_lse_ag_out_rs

        self._dcp_dtype: torch.dtype | None = None
        self._dcp_max_num_tokens: int = 0
        if vllm_config is not None and self.dcp_world_size > 1:
            self._dcp_dtype = vllm_config.model_config.dtype
            self._dcp_max_num_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )

    def _forward_decode_with_query_len_bucketing(
        self,
        decode_query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> None:
        assert self.vllm_flash_attn_version is not None
        assert attn_metadata.split_decode_seq_lens is not None
        assert attn_metadata.split_decode_block_table is not None
        assert attn_metadata.split_decode_bucket_query_lens is not None
        assert attn_metadata.split_decode_bucket_req_bounds is not None
        assert attn_metadata.split_decode_bucket_token_bounds is not None

        decode_output = output[: attn_metadata.split_decode_num_tokens]
        window = self.sliding_window

        sliding_window_size = list(window) if window is not None else None

        for bucket_query_len, bucket_req_bounds, bucket_token_bounds in zip(
            attn_metadata.split_decode_bucket_query_lens,
            attn_metadata.split_decode_bucket_req_bounds,
            attn_metadata.split_decode_bucket_token_bounds,
            strict=False,
        ):
            req_start, req_end = bucket_req_bounds
            token_start, token_end = bucket_token_bounds
            if req_start == req_end or token_start == token_end:
                continue

            # Same as `reshape_query_for_spec_decode` but with bucket_query_len
            bucket_query = decode_query[token_start:token_end].view(
                req_end - req_start,
                bucket_query_len,
                decode_query.shape[1],
                decode_query.shape[2],
            )

            bucket_output_unreshape = flash_attn_with_kvcache(
                q=bucket_query,
                k_cache=key_cache,
                v_cache=value_cache,
                block_table=attn_metadata.split_decode_block_table[req_start:req_end],
                cache_seqlens=attn_metadata.split_decode_seq_lens[req_start:req_end],
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=sliding_window_size,
                alibi_slopes=self.alibi_slopes,
                softcap=self.logits_soft_cap,
                s_aux=self.sinks,
                num_splits=1 if self.batch_invariant_enabled else 0,
                fa_version=self.vllm_flash_attn_version,
                q_descale=q_descale[req_start:req_end]
                if q_descale is not None
                else None,
                k_descale=k_descale[req_start:req_end]
                if k_descale is not None
                else None,
                v_descale=v_descale[req_start:req_end]
                if v_descale is not None
                else None,
            )
            decode_output[token_start:token_end] = reshape_attn_output_for_spec_decode(
                bucket_output_unreshape
            )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization; not supported
                by this backend.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values

        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for FlashAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        attn_type = self.attn_type

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        # Fix degenerate strides on size-1 dims (e.g. num_kv_heads=1 with TP).
        # FA3/4 on H100+ uses TMA, which requires ≥16-byte stride alignment.
        # See vllm.utils.torch_utils.canonicalize_singleton_dim_strides.
        fixed_k = canonicalize_singleton_dim_strides(key_cache)
        fixed_v = canonicalize_singleton_dim_strides(value_cache)
        if fixed_k is not key_cache or fixed_v is not value_cache:
            logger.debug(
                "Canonicalized degenerate KV cache strides (FlashAttention): "
                "shape=%s, key strides before=%s after=%s, "
                "value strides before=%s after=%s",
                key_cache.shape,
                key_cache.stride(),
                fixed_k.stride(),
                value_cache.stride(),
                fixed_v.stride(),
            )
        key_cache, value_cache = fixed_k, fixed_v

        if is_quantized_kv_cache(self.kv_cache_dtype):
            # queries are quantized in the attention layer
            key_cache = key_cache.view(current_platform.fp8_dtype())
            value_cache = value_cache.view(current_platform.fp8_dtype())

        # NOTE(metax): FA2 uses cumulative KV lengths and returns allocated outputs.
        cu_seqlens_q = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        descale_shape = (cu_seqlens_q.shape[0] - 1, self.num_kv_heads)

        q_descale = (
            layer._q_scale.expand(descale_shape)
            if self.supports_quant_query_input
            else None
        )
        k_descale = layer._k_scale.expand(descale_shape)
        v_descale = layer._v_scale.expand(descale_shape)

        if self.dcp_world_size > 1:
            self._forward_with_dcp(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                key_cache,
                value_cache,
                output[:num_actual_tokens],
                attn_metadata,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
            return output
        else:
            causal = attn_metadata.causal
            is_dynamic_causal = isinstance(causal, torch.Tensor)

            # The layer's own window wins over the group's: one KV cache
            # group can hold both windowed and global layers (e.g. Gemma-3
            # with the hybrid KV cache manager disabled), and the group spec
            # cannot describe both.
            window = _maybe_symmetrize_window(self.sliding_window, causal)
            sliding_window_size: list[int] | None = (
                list(window) if window is not None else None
            )

            if is_dynamic_causal:
                raise NotImplementedError(
                    "MetaX FlashAttention does not support per-sequence causal tensors"
                )
            mm_prefix_query_ranges = attn_metadata.mm_prefix_query_range_tensor
            mm_mask_mod = None  # noqa: F841
            mm_aux = None  # noqa: F841
            if (
                mm_prefix_query_ranges is not None
                and not is_dynamic_causal
                and causal is True
                and self.vllm_flash_attn_version == 4
            ):
                raise NotImplementedError(
                    "FA4 is not yet supported for FlashAttentionImpl"
                )

            # R-SWA: use CuTE-DSL mask_mod on FA4 for exact token-level
            # mask without block-size approximation.  The mask_mod encodes
            # "causal AND (kv < prefix_len OR q - kv < rswa_window)", which
            # supersedes any FA-layer sliding_window_size parameter.
            rswa_mask_mod_fn = None  # noqa: F841
            rswa_aux = None  # noqa: F841
            if (
                attn_metadata.rswa_prefix_lens is not None
                and self.vllm_flash_attn_version == 4
                and not is_dynamic_causal
            ):
                raise NotImplementedError(
                    "FA4 is not yet supported for FlashAttentionImpl"
                )

            if mx_envs.VLLM_METAX_ENABLE_FA_SPLIT_FORWARD:
                # ┌------------------------  Metax Modification -------------------------┐
                # For handling prefill decode split
                split_decode_num_tokens = attn_metadata.split_decode_num_tokens
                if attn_metadata.split_prefill_num_reqs > 0:
                    if self.vllm_flash_attn_version == 3:
                        # NOTE(metax): FA3 varlen cannot read paged KV, including cached prefixes.
                        num_decodes = attn_metadata.split_decode_num_reqs
                        flash_attn_with_kvcache(
                            q=query[split_decode_num_tokens:num_actual_tokens],
                            k_cache=key_cache,
                            v_cache=value_cache,
                            out=output[split_decode_num_tokens:num_actual_tokens],
                            cu_seqlens_q=attn_metadata.split_prefill_query_start_loc,
                            max_seqlen_q=max_seqlen_q,
                            cache_seqlens=attn_metadata.seq_lens[num_decodes:],
                            block_table=attn_metadata.split_prefill_block_table,
                            softmax_scale=self.scale,
                            causal=attn_metadata.causal,
                            window_size=sliding_window_size,
                            softcap=self.logits_soft_cap,
                            q_descale=q_descale[num_decodes:]
                            if q_descale is not None
                            else None,
                            k_descale=k_descale[num_decodes:]
                            if k_descale is not None
                            else None,
                            v_descale=v_descale[num_decodes:]
                            if v_descale is not None
                            else None,
                            num_splits=1 if self.batch_invariant_enabled else 0,
                            fa_version=self.vllm_flash_attn_version,
                        )
                    else:
                        output[split_decode_num_tokens:num_actual_tokens] = (
                            self._flash_attn_varlen(
                                q=query[split_decode_num_tokens:num_actual_tokens],
                                k=key_cache,
                                v=value_cache,
                                cu_seqlens_q=(
                                    attn_metadata.split_prefill_query_start_loc
                                ),
                                cu_seqlens_k=attn_metadata.split_prefill_cu_seqlens_k,
                                max_seqlen_q=attn_metadata.max_query_len,
                                max_seqlen_k=attn_metadata.split_prefill_max_seq_len,
                                softmax_scale=self.scale,
                                causal=attn_metadata.causal,
                                alibi_slopes=self.alibi_slopes,
                                window_size=sliding_window_size,
                                block_table=attn_metadata.split_prefill_block_table,
                                softcap=self.logits_soft_cap,
                                s_aux=self.sinks,
                                fa_version=self.vllm_flash_attn_version,
                            )
                        )
                if attn_metadata.split_decode_num_reqs > 0:
                    decode_query = query[:split_decode_num_tokens]
                    num_decodes = attn_metadata.split_decode_num_reqs
                    decode_q_descale = (
                        q_descale[:num_decodes] if q_descale is not None else None
                    )
                    decode_k_descale = (
                        k_descale[:num_decodes]
                        if self.vllm_flash_attn_version == 3 and k_descale is not None
                        else None
                    )
                    decode_v_descale = (
                        v_descale[:num_decodes]
                        if self.vllm_flash_attn_version == 3 and v_descale is not None
                        else None
                    )
                    # Use flash_attn_with_kvcache for normal decoding.
                    if attn_metadata.split_decode_bucket_req_bounds is not None:
                        self._forward_decode_with_query_len_bucketing(
                            decode_query,
                            key_cache,
                            value_cache,
                            output,
                            attn_metadata,
                            q_descale=decode_q_descale,
                            k_descale=decode_k_descale,
                            v_descale=decode_v_descale,
                        )
                    else:
                        decode_query = reshape_query_for_spec_decode(
                            decode_query,
                            attn_metadata.split_decode_num_reqs,
                        )
                        output_unreshape = flash_attn_with_kvcache(
                            q=decode_query,
                            k_cache=key_cache,
                            v_cache=value_cache,
                            block_table=attn_metadata.split_decode_block_table,
                            cache_seqlens=attn_metadata.split_decode_seq_lens,
                            softmax_scale=self.scale,
                            causal=causal,
                            window_size=sliding_window_size,
                            alibi_slopes=self.alibi_slopes,
                            softcap=self.logits_soft_cap,
                            s_aux=self.sinks,
                            num_splits=1 if self.batch_invariant_enabled else 0,
                            fa_version=self.vllm_flash_attn_version,
                            q_descale=decode_q_descale,
                            k_descale=decode_k_descale,
                            v_descale=decode_v_descale,
                        )
                        output[:split_decode_num_tokens] = (
                            reshape_attn_output_for_spec_decode(output_unreshape)
                        )
                return output
            # └------------------------- Metax Modification -------------------------┘
            else:
                if self.vllm_flash_attn_version == 3:
                    flash_attn_with_kvcache(
                        q=query[:num_actual_tokens],
                        k_cache=key_cache,
                        v_cache=value_cache,
                        out=output[:num_actual_tokens],
                        cu_seqlens_q=cu_seqlens_q,
                        max_seqlen_q=max_seqlen_q,
                        cache_seqlens=attn_metadata.seq_lens,
                        block_table=block_table,
                        softmax_scale=self.scale,
                        causal=attn_metadata.causal,
                        window_size=sliding_window_size,
                        softcap=self.logits_soft_cap,
                        q_descale=q_descale,
                        k_descale=k_descale,
                        v_descale=v_descale,
                        num_splits=1 if self.batch_invariant_enabled else 0,
                        fa_version=self.vllm_flash_attn_version,
                    )
                else:
                    # Fallback for legacy metadata paths: keep it GPU-only.
                    # TODO(hank): Currently we manually process it on forward. Move it to attention_metadata
                    cu_seqlens_k = F.pad(
                        attn_metadata.seq_lens,
                        (1, 0),
                        value=0,
                    ).cumsum(dim=0, dtype=torch.int32)

                    output[:num_actual_tokens] = self._flash_attn_varlen(
                        q=query[:num_actual_tokens],
                        k=key_cache,
                        v=value_cache,
                        cu_seqlens_q=cu_seqlens_q,
                        max_seqlen_q=max_seqlen_q,
                        cu_seqlens_k=cu_seqlens_k,
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=self.scale,
                        causal=causal,
                        alibi_slopes=self.alibi_slopes,
                        window_size=sliding_window_size,
                        block_table=block_table,
                        softcap=self.logits_soft_cap,
                        s_aux=self.sinks,
                        fa_version=self.vllm_flash_attn_version,
                    )
                return output

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return

        # Scatter write into the KV cache using slot_mapping indices.
        # No TMA kernel is invoked here, so stride canonicalization is not needed.
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        key_cache, value_cache = self._split_kv_cache(kv_cache)

        # Reshape the input keys and values and store them in the cache.
        # Skip this if sharing KV cache with an earlier attention layer.
        # NOTE(woosuk): Here, key and value are padded while slot_mapping is
        # not padded. However, we don't need to do key[:num_actual_tokens]
        # and value[:num_actual_tokens] because the reshape_and_cache_flash
        # op uses the slot_mapping's shape to determine the number of
        # actual tokens.
        # NOTE(metax): Older precompiled kernels can hang for sub-warp heads.
        cache_writer = (
            triton_reshape_and_cache_flash
            if mx_envs.USE_PRECOMPILED_KERNEL and self.head_size < 32
            else reshape_and_cache_flash
        )
        cache_writer(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def _forward_with_dcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        cu_seqlens_q = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        block_table = attn_metadata.block_table

        query = query.contiguous()
        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )
        if attn_metadata.max_dcp_context_kv_len == 0:
            query_attn_out, _ = self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_k=cu_seqlens_q,
                max_seqlen_k=max_seqlen_q,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                alibi_slopes=self.alibi_slopes,
                window_size=sliding_window_size,
                softcap=self.logits_soft_cap,
                return_attn_probs=True,
                s_aux=self.sinks,
                fa_version=self.vllm_flash_attn_version,
            )
            output.copy_(query_attn_out)
            return output

        query_across_dcp = get_dcp_group().all_gather(query, dim=1)

        n = query_across_dcp.shape[0]
        num_reqs = cu_seqlens_q.shape[0] - 1
        num_decodes = attn_metadata.num_decode_reqs
        num_context_prefills = attn_metadata.num_prefill_reqs
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_context_prefill_tokens = attn_metadata.num_prefill_tokens
        split_dcp_context = should_split_fa2_dcp_context_attention(
            self.vllm_flash_attn_version,
            max_seqlen_q,
            num_reqs,
            num_decodes,
            num_context_prefills,
        )
        dcp_context_out_tokens = max(n, self._dcp_max_num_tokens)
        dcp_context_out_spec = (
            (
                dcp_context_out_tokens,
                self.num_heads * self.dcp_world_size,
                self.head_size,
            ),
            self._dcp_dtype,
        )
        (dcp_context_out_workspace,) = current_workspace_manager().get_simultaneous(
            dcp_context_out_spec,
        )
        dcp_context_out = dcp_context_out_workspace[:n]

        assert attn_metadata.dcp_context_cu_seqlens_k is not None
        if split_dcp_context:
            # TODO: Remove this DCP + FA2 mixed decode/prefill workaround once
            # FA4 supports this Qwen3.5 shape.
            assert attn_metadata.dcp_context_kv_lens is not None
            assert attn_metadata.max_dcp_context_kv_len is not None
            context_attn_out, context_lse = run_split_fa2_dcp_context_attention(
                flash_attn_varlen_func,
                query_across_dcp,
                key_cache,
                value_cache,
                dcp_context_out,
                cu_seqlens_q,
                attn_metadata.dcp_context_prefill_max_query_len,
                attn_metadata.dcp_context_cu_seqlens_k,
                attn_metadata.max_dcp_context_kv_len,
                self.scale,
                self.alibi_slopes,
                sliding_window_size,
                block_table,
                self.logits_soft_cap,
                self.num_heads,
                self.dcp_world_size,
                num_decodes,
                num_context_prefills,
                num_decode_tokens,
                num_context_prefill_tokens,
                fa_version=self.vllm_flash_attn_version,
            )
        else:
            if self.vllm_flash_attn_version == 3:
                assert attn_metadata.dcp_context_kv_lens is not None
                context_result, context_lse = flash_attn_with_kvcache(
                    q=query_across_dcp,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=max_seqlen_q,
                    cache_seqlens=attn_metadata.dcp_context_kv_lens,
                    block_table=block_table,
                    softmax_scale=self.scale,
                    causal=False,
                    window_size=sliding_window_size,
                    softcap=self.logits_soft_cap,
                    return_softmax_lse=True,
                    fa_version=3,
                )
            else:
                context_result, context_lse = self._flash_attn_varlen(
                    q=query_across_dcp,
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=max_seqlen_q,
                    cu_seqlens_k=attn_metadata.dcp_context_cu_seqlens_k,
                    max_seqlen_k=attn_metadata.max_dcp_context_kv_len,
                    softmax_scale=self.scale,
                    causal=False,
                    alibi_slopes=self.alibi_slopes,
                    window_size=sliding_window_size,
                    block_table=block_table,
                    softcap=self.logits_soft_cap,
                    return_attn_probs=True,
                    fa_version=self.vllm_flash_attn_version,
                )
            # MetaX FlashAttention has no ``out=`` argument. Keep the DCP
            # context result in the preallocated workspace so its address is
            # stable when the forward pass is captured by a full CUDA graph.
            dcp_context_out.copy_(context_result)
            context_attn_out = dcp_context_out
        # FA returns LSE in shape [ H, B ] but DCP combine wants [ B, H ]
        context_attn_out_cor, context_lse_cor = self.dcp_combine(
            context_attn_out,
            context_lse.transpose(0, 1),
            get_dcp_group(),
            return_lse=True,
        )
        context_lse_cor = context_lse_cor.transpose(0, 1).contiguous()

        query_attn_out, query_lse = self._flash_attn_varlen(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_k=max_seqlen_q,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            return_attn_probs=True,
            s_aux=self.sinks,
            fa_version=self.vllm_flash_attn_version,
        )
        assert context_attn_out_cor.shape == query_attn_out.shape
        assert context_lse_cor.shape == query_lse.shape
        merge_attn_states(
            output,
            context_attn_out_cor,
            context_lse_cor,
            query_attn_out,
            query_lse,
        )

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer

        """
        assert self.vllm_flash_attn_version is not None, (
            "FlashAttention version not detected."
        )

        # For encoder attention, process FP8 quantization if needed
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantization is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        cu_seqlens_q = attn_metadata.query_start_loc
        cu_seqlens_k = attn_metadata.query_start_loc
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_query_len

        descale_shape = (  # noqa: F841
            cu_seqlens_q.shape[0] - 1,  # type: ignore[union-attr]
            self.num_kv_heads,
        )

        # Call flash attention directly on Q, K, V tensors
        sliding_window_size = (
            list(self.sliding_window) if self.sliding_window is not None else None
        )
        num_actual_tokens = attn_metadata.num_actual_tokens
        output[:num_actual_tokens] = self._flash_attn_varlen(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,  # Encoder attention is bidirectional
            alibi_slopes=self.alibi_slopes,
            window_size=sliding_window_size,
            softcap=self.logits_soft_cap,
            s_aux=self.sinks,
            fa_version=self.vllm_flash_attn_version,
        )

        return output
