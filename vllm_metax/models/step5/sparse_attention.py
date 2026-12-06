# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MetaX-owned Step5 GQA + DSA attention backend.

The DSA hot path calls ``vllm_metax.models.step5.step5_kernel`` directly.
It does not import NVIDIA CuTe-DSL and does not monkeypatch
``vllm.models.step5.sparse_attention``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from collections.abc import Callable
from typing import Any, ClassVar, cast

import torch
from typing_extensions import override

from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import triton
from vllm.v1.kv_cache_interface import is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
)
from vllm_metax.v1.attention.backends.flash_attn import (
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
)

from .kv_cache_config import Step5CSAOwnerSpec

from . import dsa_sparse_gqa
from .mtp_state_machine import Step5KernelPlan, build_step5_kernel_plan
from .sparse_summary_cache import (
    Step5DSAScratchWorkspace,
    Step5SparseSummaryCache,
    Step5SparseSummaryCacheConfig,
    _STEP5_DSA_BIND_CONSTANTS,
)
import vllm_metax.models.step5.envs as step5_envs
from vllm_metax.models.step5.step5_kernel import (
    Fp8KvCacheScales,
    PAGE_SIZE,
    REGION_BLOCK_SIZE,
    PagedCSALayerState,
    PagedCSAState,
    candidate_capacity as prefill_topk_candidate_capacity,
    csa_paged_begin_step,
    ensure_summary_cache_reset_override,
    get_paged_state,
    paged_summary_update,
    sparse_attention_decode,
)
from vllm_metax.v1.attention.backends.fa_utils import (
    fa_version_unsupported_reason,
    flash_attn_supports_kv_cache_dtype,
    flash_attn_supports_quant_query_input,
    get_flash_attn_version,
)
from vllm_metax.models.step5.step5_kernel.decode_summary_layout import (
    build_decode_summary_layout_step3p5,
)

from .step5_kernel.sparse_attn import _step5_flash_attn_varlen

logger = init_logger(__name__)

# Position of ``kv_cache_dtype`` in the positional argument list that
# ``Attention`` uses to build an attention impl.  Keep this in sync with
# ``vllm.model_executor.layers.attention.attention.Attention.__init__``.
_KV_CACHE_DTYPE_ARG_INDEX = 6


def _step5_dsa_parent_init_args(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any], str | None]:
    """Hide a quantized KV-cache dtype from ``FlashAttentionImpl.__init__``.

    The NVIDIA FlashAttention parent refuses quantized KV cache dtypes unless
    the installed FlashAttention build advertises support for them (FA3 on
    SM90, FA4 on SM100).  MetaX FA2 does not consume FP8 K/V, and Step5 reads
    the cache through its own DSA path, so the parent is initialized as if the
    cache were plain and ``Step5DSAAttentionImpl`` restores the requested dtype
    afterwards.

    This only skips the parent's *validation*: ``self.kv_cache_dtype`` still
    ends up holding the requested value, so ``do_kv_cache_update`` keeps
    storing FP8 (with ``_k_scale`` / ``_v_scale``) exactly as upstream does.

    Returns ``(args, kwargs, requested_kv_cache_dtype)``.
    """
    requested = kwargs.get("kv_cache_dtype")
    new_args = list(args)
    if len(new_args) > _KV_CACHE_DTYPE_ARG_INDEX:
        requested = new_args[_KV_CACHE_DTYPE_ARG_INDEX]
        if isinstance(requested, str) and is_quantized_kv_cache(requested):
            new_args[_KV_CACHE_DTYPE_ARG_INDEX] = "auto"
    elif isinstance(requested, str) and is_quantized_kv_cache(requested):
        kwargs = dict(kwargs)
        kwargs["kv_cache_dtype"] = "auto"
    return tuple(new_args), kwargs, requested


def _step5_dsa_is_cuda_graph_capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


@dataclass(frozen=True)
class Step5DSARuntimeLayout:
    token_flat_slot: torch.Tensor
    token_positions: torch.Tensor
    reset_slots: torch.Tensor
    token_valid: torch.Tensor


@dataclass
class Step5DSAStepMetadata:
    """Step-owned metadata shared by all layers in one attention group."""

    runtime_layout: Step5DSARuntimeLayout | None = None
    decode_flattened: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    ) = None
    decode_request_indices: torch.Tensor | None = None
    decode_table_indices: torch.Tensor | None = None
    decode_row_ranges: torch.Tensor | None = None
    decode_paged_summary: tuple[torch.Tensor, torch.Tensor] | None = None
    decode_topk_row_starts: torch.Tensor | None = None
    decode_topk_row_ends: torch.Tensor | None = None
    decode_batch_row_ends: torch.Tensor | None = None
    decode_logits_windows: tuple[torch.Tensor, ...] | None = None
    # Pre-flatten request boundaries. Set only when a flattened decode
    # step has max_query_len > 1; that selects the q_len=4 indexer.
    # None selects the per-token q_len=1 indexer. Cleared on every
    # q_len=1 step so a replayed metadata object cannot keep them.
    decode_group_query_start: torch.Tensor | None = None
    decode_group_valid_requests: torch.Tensor | None = None
    decode_kernel_block_table: torch.Tensor | None = None
    # Grouped decode (``index_q.shape[1] > 1``) expands one request row into
    # ``groups`` virtual q_len=1 rows. Every input of that expansion is
    # step-invariant, so the expanded tensors are built once per step and
    # shared by every DSA layer instead of once per layer.
    decode_group_meta: tuple[Any, ...] | None = None
    decode_group_kernel_block_table: torch.Tensor | None = None
    prefill_kernel_block_table: torch.Tensor | None = None
    prefill_tile_query_start_loc: torch.Tensor | None = None
    prefill_tile_seq_lens: torch.Tensor | None = None
    prefill_row_owners: torch.Tensor | None = None
    prefill_history_lengths: torch.Tensor | None = None
    prefill_q_positions: torch.Tensor | None = None
    # Tile-owned repeats of step-invariant launch outputs (prefill runs eager;
    # both maps are keyed by tile_idx and live only inside this step object).
    prefill_batch_cu_meta: (
        dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
    ) = None
    prefill_region_cu_seqlens: dict[int, torch.Tensor] | None = None
    prefill_region_history_lengths: dict[int, torch.Tensor] | None = None
    prefill_tile_capacity: int = 0
    prefill_num_tiles: int = 0
    prefill_num_reqs: int = 0
    prefill_total_tokens: int = 0


def _pad_prefill_flag(flag, rows: int):
    """Make a per-request flag vector exactly ``rows`` long.

    Padding rows carry query length 0, so they are not prefills.
    """
    import torch

    have = int(flag.numel())
    if have == rows:
        return flag
    if have > rows:
        return flag[:rows]
    return torch.cat(
        (
            flag,
            torch.zeros(rows - have, dtype=flag.dtype, device=flag.device),
        )
    )


class Step5FlashAttentionMetadataBuilder(FlashAttentionMetadataBuilder):
    def _get_scheduler_metadata(self, **kwargs: Any) -> None:
        # The MetaX FA wheel has no FA3 scheduler-metadata API.
        return None


class Step5DSAMetadataBuilder(Step5FlashAttentionMetadataBuilder):
    """FlashAttention metadata builder for the Step5 DSA sparse path.

    This keeps the main-attention request boundaries and prefill history for
    the mixed path without adding device-to-host synchronization in forward.
    Cascade attention is disabled because DSA selects sparse regions from the
    normal block table and sequence lengths instead of using cascade metadata.
    """

    # Keep the default capability narrow. The config-aware override below only
    # enables multi-row FULL replay for the validated legacy static-MTP path,
    # without adding a Step5-specific branch to the generic model runner.
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    _full_cudagraph_spec_tokens: ClassVar[int] = 3
    supports_update_block_table: bool = False
    reorder_batch_threshold: int = 1

    @override  # type: ignore[misc]
    @classmethod
    def get_cudagraph_support(
        cls: type[Step5DSAMetadataBuilder],
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        spec_config = getattr(vllm_config, "speculative_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        num_speculative_tokens = getattr(spec_config, "num_speculative_tokens", None)
        if (
            getattr(spec_config, "method", None) == "mtp"
            and num_speculative_tokens == cls._full_cudagraph_spec_tokens
            and getattr(spec_config, "num_speculative_tokens_per_batch_size", ())
            is None
            and not getattr(spec_config, "parallel_drafting", True)
            and not getattr(vllm_config, "use_v2_model_runner", True)
            and parallel_config is not None
            and not getattr(parallel_config, "use_ubatching", True)
            and getattr(parallel_config, "decode_context_parallel_size", 0) == 1
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        return cls._cudagraph_support

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dsa_valid_requests = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )
        self._dsa_valid_tokens = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )
        self._mtp_enabled = (
            getattr(self.vllm_config.speculative_config, "method", None) == "mtp"
        )
        if self._mtp_enabled:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttentionMetadata:
        metadata: Any = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build=fast_build,
        )
        actual_num_reqs = int(common_attn_metadata.num_reqs)
        actual_num_tokens = int(common_attn_metadata.num_actual_tokens)
        self._dsa_valid_requests.fill_(actual_num_reqs)
        self._dsa_valid_tokens.fill_(actual_num_tokens)
        metadata.num_actual_reqs = actual_num_reqs
        metadata.dsa_valid_requests = self._dsa_valid_requests
        metadata.dsa_valid_tokens = self._dsa_valid_tokens
        metadata.query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        # vLLM 0.33 dropped the private `_seq_lens_cpu`; fall back to the
        # scheduler-provided CPU upper bound (kept separately below too).
        metadata.seq_lens_cpu = getattr(common_attn_metadata, "_seq_lens_cpu", None)
        if metadata.seq_lens_cpu is None:
            metadata.seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        # async scheduling + speculative decode nulls `_seq_lens_cpu` (the GPU
        # lengths are authoritative) but keeps the scheduler's CPU upper bound.
        metadata.seq_lens_cpu_upper_bound = getattr(
            common_attn_metadata, "seq_lens_cpu_upper_bound", None
        )
        # ``split_decodes_and_prefills`` assumes at least one request when it
        # examines the first query length.  Empty metadata can still be
        # produced by a padded/teardown scheduler step, so keep the phase
        # contract well-defined without indexing an empty tensor.
        if actual_num_reqs == 0:
            num_decodes = 0
            num_prefills = 0
        else:
            # ``split_decodes_and_prefills`` reads two tensors of different
            # lengths: ``query_start_loc_cpu`` is padded to max_num_seqs while
            # ``is_prefilling`` is sized to the real request count. With
            # ``treat_short_extends_as_decodes=False`` it ORs them, so a batch
            # that mixes decode and prefill requests fails with "size of tensor
            # a (4) must match tensor b (3)". An all-prefill batch returns
            # before that line, which is why uniform batches never hit it.
            # Trim both to this step's requests and apply the same rule.
            qsl = common_attn_metadata.query_start_loc_cpu[: actual_num_reqs + 1]
            query_lens = qsl[1:] - qsl[:-1]
            is_prefilling = common_attn_metadata.is_prefilling
            if is_prefilling is not None:
                is_prefilling = _pad_prefill_flag(is_prefilling, actual_num_reqs)
            if common_attn_metadata.max_query_len <= self.reorder_batch_threshold:
                num_decodes, num_prefills = actual_num_reqs, 0
            elif int(query_lens[0]) > self.reorder_batch_threshold:
                num_decodes, num_prefills = 0, actual_num_reqs
            else:
                is_prefill = query_lens > self.reorder_batch_threshold
                if is_prefilling is not None:
                    is_prefill = is_prefill | is_prefilling
                if bool(is_prefill.any()):
                    num_decodes = int(is_prefill.int().argmax(dim=-1).item())
                    num_prefills = actual_num_reqs - num_decodes
                else:
                    num_decodes, num_prefills = actual_num_reqs, 0
        metadata.num_decodes = num_decodes
        metadata.num_prefills = num_prefills
        # Publish explicit phase counts for diagnostics and future consumers,
        # while preserving Step5's existing field semantics:
        # ``mtp_num_verifier_reqs`` remains absent when MTP is disabled,
        # because Step5 uses absence to fall back to ``num_decodes``.
        metadata.dsa_short_decode_reqs = num_decodes
        metadata.step5_kernel_plan = build_step5_kernel_plan(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold,
            mtp_enabled=self._mtp_enabled,
        )
        if self._mtp_enabled and actual_num_reqs > 0:
            query_lens_cpu = (
                common_attn_metadata.query_start_loc_cpu[1:]
                - common_attn_metadata.query_start_loc_cpu[:-1]
            )
            metadata.dsa_num_verifier_reqs = int(
                (query_lens_cpu[:num_decodes] > 1).sum().item()
            )
        else:
            metadata.dsa_num_verifier_reqs = 0
        if self._mtp_enabled:
            metadata.mtp_num_verifier_reqs = num_decodes
            # q1 correction uses the decode kernel with dynamic GPU seq_lens.
            # Multi-row verification stays on the causal mixed path.
            if int(getattr(metadata, "max_query_len", 0) or 0) > 1:
                metadata.num_decodes = 0
        return metadata

    def use_cascade_attention(self, *args: Any, **kwargs: Any) -> bool:
        return False


# Step5 pins a split K/V layout instead of packing both tensors into the
# content dimension. See Step5SplitKVFlashAttentionBackend for the layout
# contract.
class Step5SplitKVFlashAttentionImpl(FlashAttentionImpl):
    """FlashAttention over the Step5 KV cache layout."""

    _flash_attn_varlen = staticmethod(_step5_flash_attn_varlen)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not is_quantized_kv_cache(self.kv_cache_dtype):
            # Step5 needs MetaX FA3 for FP8 K/V only.  fp16/bf16 stays on FA2
            # so the kernels and numerics match the pre-FP8 baseline even when
            # the machine has flash_attn_3 installed (the MetaX resolver picks
            # FA3 whenever it is available, independent of the cache dtype).
            # ``forward`` passes this value to the FA2/FA3 adapter.
            self.vllm_flash_attn_version = 2

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * self.head_size:
            # vLLM 0.33 packs K and V into [pages, heads, tokens, 2 * head_size].
            return kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
            return kv_cache.unbind(0)
        # vLLM restrides the cache to blocks-first storage when several KV cache
        # groups share one allocation (``_update_hybrid_attention_mamba_layout``),
        # which moves the K/V axis to dim 1.
        if kv_cache.ndim == 5 and kv_cache.shape[1] == 2:
            return kv_cache.unbind(1)
        raise RuntimeError(
            "Step5 split KV cache is not K/V-first, blocks-first or packed: "
            f"shape={tuple(kv_cache.shape)}, head_size={self.head_size}."
        )


def _validate_step5_dsa_attention_contract(
    *,
    dtype: torch.dtype,
    head_size: int,
    q_heads_per_kv: int,
    alibi_slopes: torch.Tensor | None,
    sliding_window: tuple[int, int],
    logits_soft_cap: float,
    attn_type: str,
    kv_sharing_target_layer_name: str | None,
    sinks: torch.Tensor | None,
) -> None:
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"Step5 DSA kernels require float16 or bfloat16 activations, got {dtype}."
        )
    if int(head_size) not in (128, 192):
        raise ValueError(
            "Step5 DSA kernels require head_size in {128, 192}, got "
            f"{int(head_size)}."
        )
    if int(q_heads_per_kv) not in (4, 8, 16):
        raise ValueError(
            "Step5 DSA kernels require q_heads_per_kv in {4, 8, 16}, got "
            f"{int(q_heads_per_kv)}."
        )
    if alibi_slopes is not None:
        raise NotImplementedError("Step5 DSA does not support ALiBi.")
    if tuple(sliding_window) != (-1, -1):
        raise NotImplementedError(
            "Step5 DSA does not support sliding-window attention."
        )
    if float(logits_soft_cap) != 0.0:
        raise NotImplementedError("Step5 DSA does not support logits soft cap.")
    if attn_type != AttentionType.DECODER:
        raise NotImplementedError(
            "Step5 DSA supports causal decoder self-attention only, got "
            f"attn_type={attn_type!r}."
        )
    if kv_sharing_target_layer_name is not None:
        raise NotImplementedError("Step5 DSA does not support KV cache sharing.")
    if sinks is not None:
        raise NotImplementedError("Step5 DSA does not support attention sinks.")


class DsaBufferCache:
    """Grow-only DSA scratch buffers, keyed by name, shared by every layer.

    One pool per model: ``Step5DSAScratchWorkspace`` holds the buffers and the
    per-virtual-engine ordering token, so a layer never allocates its own. The
    buffers only grow, and :meth:`freeze` closes the pool once summary-cache
    binding has declared the largest shapes a step can ask for -- after that a
    request for more is an error rather than a silent reallocation, because the
    pointers are already baked into a captured graph.

    ``virtual_engine`` and the capture check are injected/read here rather than
    at each call site so the decode and prefill paths only need to know
    ``at_least(name, shape, device=..., dtype=...)``.
    """

    def __init__(
        self,
        workspace: Step5DSAScratchWorkspace,
        *,
        virtual_engine: Callable[[], int],
    ) -> None:
        self._workspace = workspace
        self._virtual_engine = virtual_engine
        self._frozen = False

    def rebind(
        self,
        workspace: Step5DSAScratchWorkspace,
        *,
        virtual_engine: Callable[[], int],
    ) -> None:
        """Point at a different pool and re-open it for allocation."""
        self._workspace = workspace
        self._virtual_engine = virtual_engine
        self._frozen = False

    def thaw(self) -> None:
        """Allow growth again (bind-time shape discovery)."""
        self._frozen = False

    def freeze(self) -> None:
        """Close the pool: the captured graph's pointers are final."""
        self._frozen = True

    def order_token(self, device: torch.device) -> torch.Tensor:
        """Return the model-wide per-virtual-engine ordering token."""
        return self._workspace.get_order_token(
            self._virtual_engine(),
            device=device,
        )

    def at_least(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """A ``shape``-view of the ``name`` buffer, growing it if too small."""
        virtual_engine = self._virtual_engine()
        # Allocate the ordering token alongside the profiled scratch pool.
        # Every real forward that can request a scratch buffer therefore has a
        # token ready before allocations are locked.
        self._workspace.get_order_token(virtual_engine, device=device)
        buffers = self._workspace.tensor_buffers_by_engine.setdefault(
            virtual_engine, {}
        )
        required = 1
        for dim in shape:
            required *= int(dim)
        out = buffers.get(name)
        if (
            out is None
            or out.device != device
            or out.dtype != dtype
            or int(out.numel()) < int(required)
        ):
            if self._workspace.allocations_locked or self._frozen:
                raise RuntimeError(
                    "Step5 DSA scratch capacity was exceeded after bind: "
                    f"name={name!r}, requested_shape={shape}, "
                    f"required_elements={int(required)}, "
                    f"available_elements="
                    f"{0 if out is None else int(out.numel())}, "
                    f"virtual_engine={virtual_engine}, "
                    f"device={device}, dtype={dtype}."
                )
            if _step5_dsa_is_cuda_graph_capturing():
                raise RuntimeError(
                    "Step5 DSA tensor scratch buffers must be initialized "
                    "before CUDA graph capture; "
                    f"name={name!r}, requested_shape={shape}, "
                    f"required_elements={int(required)}, "
                    f"available_elements="
                    f"{0 if out is None else int(out.numel())}, "
                    f"virtual_engine={virtual_engine}, "
                    f"device={device}, dtype={dtype}."
                )
            out = torch.empty((int(required),), device=device, dtype=dtype)
            buffers[name] = out
        return out[: int(required)].view(*shape)


class Step5DSAAttentionImpl(Step5SplitKVFlashAttentionImpl):
    """Step5 DSA backend entry.

    This backend is selected explicitly by the Step5 model when DSA is
    enabled. It executes the Step5 DSA kernel path directly.
    """

    can_return_lse_for_decode: bool = False
    supports_dcp: bool = False

    def __init__(
        self,
        *args: Any,
        sparse_config: Any | None = None,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        num_speculative_tokens: int = 0,
        **kwargs: Any,
    ) -> None:
        parent_args, parent_kwargs, requested_kv_cache_dtype = (
            _step5_dsa_parent_init_args(args, kwargs)
        )
        super().__init__(*parent_args, **parent_kwargs)
        if requested_kv_cache_dtype is not None:
            # ``_step5_dsa_parent_init_args`` may have hidden a quantized dtype
            # from the FlashAttention parent; the cache write path must still
            # see it.
            self.kv_cache_dtype = requested_kv_cache_dtype
        _validate_step5_dsa_attention_contract(
            dtype=torch.get_default_dtype(),
            head_size=self.head_size,
            q_heads_per_kv=self.num_queries_per_kv,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            attn_type=self.attn_type,
            kv_sharing_target_layer_name=self.kv_sharing_target_layer_name,
            sinks=self.sinks,
        )
        self.sparse_config = sparse_config
        ensure_summary_cache_reset_override()
        vllm_config = get_current_vllm_config_or_none()
        if (
            vllm_config is not None
            and vllm_config.parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Step5 DSA does not support decode context parallelism. "
                "Set --decode-context-parallel-size 1."
            )
        # KV-cache quantization support.  Only per-tensor FP8 is wired up: the
        # cache is stored as FP8 (uint8 storage, see
        # ``_sparse_gqa_kv_cache_for_kernel``) and the sparse kernels read it
        # back through the MetaX FA3 adapter with the layer descales.
        self.fp8_dtype = current_platform.fp8_dtype()
        self._kv_quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
        self._fp8_kv_cache = self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
        if self._kv_quant_mode not in (KVQuantMode.NONE, KVQuantMode.FP8_PER_TENSOR):
            raise NotImplementedError(
                "Step5 DSA supports only per-tensor FP8 KV-cache quantization "
                f"(auto/float16/bfloat16/fp8/fp8_e4m3); got "
                f"kv_cache_dtype={self.kv_cache_dtype!r}."
            )
        # The DSA sparse kernels run on MetaX FA2 for fp16/bf16 (unchanged
        # behaviour) and on MetaX FA3 when the cache is FP8, because FA2 has no
        # FP8 K/V input.  Resolve the fp8 combination here so a layer that
        # cannot run FP8 fails at startup with a precise message.
        self._fa_version = 3 if self._fp8_kv_cache else 2
        # The parent pinned fp16/bf16 to FA2 before the requested dtype was
        # restored above; keep the inherited field in sync with what the DSA
        # kernels actually run (FA3 for FP8).
        self.vllm_flash_attn_version = self._fa_version
        if self._fp8_kv_cache and not flash_attn_supports_kv_cache_dtype(
            self.kv_cache_dtype,
            requires_alibi=self.alibi_slopes is not None,
            head_size=self.head_size,
            head_size_v=self.head_size,
            has_sinks=self.sinks is not None,
        ):
            raise NotImplementedError(
                "Step5 DSA cannot use an FP8 KV cache here: MetaX FA3 is "
                "required for FP8 K/V (device capability >= 8.9, head_size a "
                "multiple of 16 up to 256, power-of-two block_size), got "
                f"head_size={self.head_size}, "
                f"kv_cache_dtype={self.kv_cache_dtype!r}."
            )
        # MetaX FA3 asserts that query and key share a dtype, so an FP8 KV
        # cache also needs an FP8 query.  Keeping this True makes
        # ``Attention.__init__`` build the layer's ``QuantFP8`` module, which
        # the DSA path then runs just before the kernel call (see
        # ``Fp8KvCacheScales``).  fp16/bf16 layers keep the previous
        # unquantized query.
        self.supports_quant_query_input = (
            self._fp8_kv_cache
            and flash_attn_supports_quant_query_input(self._fa_version)
        )
        self.sparse_topk = int(getattr(self.sparse_config, "topk", 0) or 0)
        self.sparse_region_block_size = int(
            getattr(self.sparse_config, "region_block_size", 1) or 1
        )
        cache_config = getattr(vllm_config, "cache_config", None)
        if (
            getattr(cache_config, "enable_prefix_caching", False)
            and not envs.VLLM_BATCH_INVARIANT
        ):
            logger.warning_once(
                "Step5 DSA prefix caching is enabled without "
                "VLLM_BATCH_INVARIANT=1. A cache hit recomputes a different "
                "token-batch shape from cold prefill, so default "
                "floating-point kernels may produce different logits (and "
                "therefore different greedy tokens). Set "
                "VLLM_BATCH_INVARIANT=1 when cold-vs-hit repeatability is "
                "required."
            )
        if not step5_envs.VLLM_STEP5_DSA_FORCE_STABLE_TOPK:
            logger.warning_once(
                "Step5 DSA stable top-k is disabled. Packed decode metadata "
                "is ordered by physical page, so prefix-cache remaps can "
                "change the packed list order. Use "
                "VLLM_STEP5_DSA_FORCE_STABLE_TOPK=1 for correctness runs; "
                "disable it only for performance experiments."
            )
        prefix_match_unit = getattr(cache_config, "prefix_match_unit", None)
        if (
            getattr(cache_config, "enable_prefix_caching", False)
            and prefix_match_unit is not None
            and int(prefix_match_unit) % self.sparse_region_block_size != 0
        ):
            raise ValueError(
                "Step5 DSA prefix_match_unit must align to the sparse region "
                f"size ({self.sparse_region_block_size}), got "
                f"{prefix_match_unit}."
            )
        self.max_model_len = int(
            max_model_len or getattr(self.sparse_config, "max_model_len", 0) or 0
        )
        self.max_num_seqs = max(
            1,
            int(max_num_seqs or getattr(self.sparse_config, "max_num_seqs", 0) or 0),
        )
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        self.max_num_batched_tokens = max(
            1,
            int(
                getattr(scheduler_config, "max_num_batched_tokens", 0)
                or self.max_num_seqs
            ),
        )
        self._decode_out_dtype: torch.dtype | None = None
        if (
            vllm_config is not None
            and getattr(vllm_config, "model_config", None) is not None
        ):
            self._decode_out_dtype = vllm_config.model_config.dtype
        self._sparse_gqa_selector_max_regions = (
            (self.max_model_len + self.sparse_region_block_size - 1)
            // self.sparse_region_block_size
            if self.max_model_len > 0
            else None
        )
        self.summary_cache_num_proxy_kv_heads = int(
            getattr(self.sparse_config, "summary_cache_num_proxy_kv_heads", 1) or 1
        )
        self._summary_cache: Step5SparseSummaryCache | None = None
        self._summary_cache_config: Step5SparseSummaryCacheConfig | None = None
        self._dsa_scratch_workspace = Step5DSAScratchWorkspace()
        self._buffers = DsaBufferCache(
            self._dsa_scratch_workspace,
            virtual_engine=self._dsa_virtual_engine,
        )
        # Speculative decoding (MTP) carries no cross-step summary transaction
        # here: verifier rows land in the paged CSA state, whose provisional
        # gate is ``_csa_mark_provisional_kernel``. Only the width is needed.
        self._num_speculative: int | None = None
        if num_speculative_tokens > 0:
            if num_speculative_tokens + 1 >= self.sparse_region_block_size:
                raise ValueError(
                    "Step5 DSA MTP verifier rows must fit one summary region "
                    "(_csa_scan_kernel only supports k <= 6; claim/closure "
                    "would share one launch otherwise): "
                    f"num_speculative_tokens={num_speculative_tokens}, "
                    f"region_block_size={self.sparse_region_block_size}."
                )
            self._num_speculative = int(num_speculative_tokens)

    def bind_scratch_workspace(
        self,
        workspace: Step5DSAScratchWorkspace,
    ) -> None:
        """Use one fixed scratch pool for every DSA layer in this model."""
        self._dsa_scratch_workspace = workspace
        self._buffers.rebind(workspace, virtual_engine=self._dsa_virtual_engine)

    def _dsa_virtual_engine(self) -> int:
        if is_forward_context_available():
            return int(getattr(get_forward_context(), "virtual_engine", 0) or 0)
        return 0

    def _get_dsa_tensor_buffer_at_least(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return self._buffers.at_least(name, shape, device=device, dtype=dtype)

    def _get_dsa_order_token(self, device: torch.device) -> torch.Tensor:
        return self._buffers.order_token(device)

    def _get_step_metadata(
        self, attn_metadata: FlashAttentionMetadata
    ) -> Step5DSAStepMetadata:
        """Get the metadata payload shared by this forward pass's layers."""
        if not is_forward_context_available():
            return Step5DSAStepMetadata()
        forward_context = get_forward_context()
        cache = forward_context.additional_kwargs.setdefault("step5_dsa_metadata", {})
        key = id(attn_metadata)
        step_metadata = cache.get(key)
        if step_metadata is None:
            step_metadata = Step5DSAStepMetadata()
            cache[key] = step_metadata
        return step_metadata

    def _dsa_max_layout_rows(self) -> int:
        """64-aligned row bound every step's runtime layout and index padding fit."""
        max_mtp_rows = 0
        if self._num_speculative is not None:
            max_mtp_rows = int(self.max_num_seqs) * (self._num_speculative + 1)
        return dsa_sparse_gqa.round_up(
            max(int(self.max_num_batched_tokens), max_mtp_rows), 64
        )

    def csa_shared_pool_plan(
        self, *, total_regions: int
    ) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Map every upstream CSA active-slot buffer this route needs.

        Always empty: request-keyed staging keeps its buffers in
        ``PagedCSAState`` / ``PagedCSALayerState``, so this route allocates no
        shared active-slot buffers and charges nothing against the KV-cache
        budget.
        """
        del total_regions
        return {}

    def bind_summary_cache(
        self,
        summary_cache: Step5SparseSummaryCache,
        *,
        initialize_runtime_state: bool = True,
    ) -> None:
        self._buffers.thaw()
        if initialize_runtime_state:
            self._summary_cache = summary_cache
            self._summary_cache_config = summary_cache.config
        # Verifier rows always land in the paged state, so the upstream
        # correction transaction has no reader and its payload stays unallocated.
        if initialize_runtime_state:
            self._initialize_csa_summary_state(summary_cache)
        max_regions = self._sparse_gqa_selector_max_regions
        if max_regions is None:
            max_regions = (
                int(summary_cache.num_pages) * int(summary_cache.page_size)
                + int(summary_cache.region_block_size)
                - 1
            ) // int(summary_cache.region_block_size)
        padded_regions = dsa_sparse_gqa.region_bucket(
            int(max_regions), self.sparse_topk
        )
        max_decode_batch = int(self.max_num_seqs)
        # q_len <= 4 decode flattens request rows to one row per query token.
        # The scratch capacity must cover that flattened layout as well as
        # ordinary one-token decode, while remaining bounded by the scheduler
        # token capacity.
        max_decode_rows = max(
            max_decode_batch,
            min(
                int(self.max_num_batched_tokens),
                max_decode_batch * dsa_sparse_gqa.SPARSE_GQA_MAX_DECODE_QUERY_LEN,
            ),
        )
        device = summary_cache.mean_cache.device
        max_layout_rows = self._dsa_max_layout_rows()
        layout_dtypes = (
            ("csa_layout_flat_slot", torch.int64),
            ("csa_layout_token_slots", torch.int64),
            ("csa_layout_token_positions", torch.int64),
            ("csa_layout_reset_slots", torch.int64),
            ("csa_layout_token_valid", torch.bool),
        )
        for name, dtype in layout_dtypes:
            self._get_dsa_tensor_buffer_at_least(
                name,
                (max_layout_rows,),
                device=device,
                dtype=dtype,
            )
        num_regions = int(padded_regions)
        regions_per_page = max(
            PAGE_SIZE // max(int(self.sparse_region_block_size), 1), 1
        )
        kernel_table_pages = (num_regions + regions_per_page - 1) // regions_per_page
        topk = dsa_sparse_gqa.topk_capacity(self.sparse_topk)
        q_heads_per_kv = int(self.num_heads) // int(self.num_kv_heads)
        block_q = 128 // q_heads_per_kv
        max_prefill_rows = dsa_sparse_gqa.round_up(int(self.max_num_batched_tokens), 4)
        if step5_envs.VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND == "triton":
            capacity = prefill_topk_candidate_capacity(topk)
            for name, shape in (
                ("prefill_topk_stats", (max_prefill_rows, 8)),
                ("prefill_topk_candidates", (max_prefill_rows, 2 * capacity)),
            ):
                self._get_dsa_tensor_buffer_at_least(
                    name,
                    shape,
                    device=device,
                    dtype=torch.int32,
                )
        sparse_logits_elements = max_prefill_rows * int(padded_regions)
        prefill_logits_rows = dsa_sparse_gqa.prefill_paged_logits_q_capacity(
            tile_rows=max_prefill_rows,
            num_prefill_reqs=int(self.max_num_seqs),
            block_q=int(block_q),
        )
        logits_elements = max(
            max_decode_rows * num_regions,
            sparse_logits_elements,
        )
        self._get_dsa_tensor_buffer_at_least(
            "sparse_logits_workspace",
            (logits_elements,),
            device=device,
            dtype=torch.float32,
        )
        # Indexer K is one shared head, but each local Q group keeps its own
        # logits. Scoring writes [tokens, groups, regions] in one launch;
        # windows stay one row per token. TP4 has one group, so these sizes
        # match the single-group path.
        local_kv_groups = int(self.num_kv_heads)
        decode_meta_rows = max_decode_rows * local_kv_groups
        self._get_dsa_tensor_buffer_at_least(
            "decode_meta_region_scores_prepared",
            (decode_meta_rows, padded_regions),
            device=device,
            dtype=torch.float32,
        )
        if local_kv_groups > 1:
            group_score_rows = max(max_decode_rows, max_prefill_rows)
            self._get_dsa_tensor_buffer_at_least(
                "sparse_logits_workspace_groups",
                (group_score_rows, local_kv_groups, int(padded_regions)),
                device=device,
                dtype=torch.float32,
            )
        max_tile_capacity = dsa_sparse_gqa.round_up(int(self.max_num_batched_tokens), 4)
        max_prefill_tiles = max(
            1,
            triton.cdiv(int(self.max_num_batched_tokens), max_tile_capacity),
        )
        max_tile_reqs = int(self.max_num_seqs)
        self._get_dsa_tensor_buffer_at_least(
            "prefill_step_tile_query_start_loc",
            (max_prefill_tiles, max_tile_reqs + 1),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_step_tile_seq_lens",
            (max_prefill_tiles, max_tile_reqs),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_step_row_owners",
            (int(self.max_num_batched_tokens),),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_step_history_lengths",
            (int(self.max_num_batched_tokens),),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_step_q_positions",
            (int(self.max_num_batched_tokens),),
            device=device,
            dtype=torch.int32,
        )
        q_capacity = prefill_logits_rows
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_q_work",
            (q_capacity, 1, q_heads_per_kv, 256),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_weights_work",
            (q_capacity, 1, q_heads_per_kv),
            device=device,
            dtype=torch.float32,
        )
        ks_buf = self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_ks",
            (q_capacity,),
            device=device,
            dtype=torch.int32,
        )
        ke_buf = self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_ke",
            (q_capacity,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_k_len",
            (q_capacity,),
            device=device,
            dtype=torch.int64,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_req",
            (q_capacity,),
            device=device,
            dtype=torch.int64,
        )
        k_scale = self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_k_scale",
            (int(max_decode_rows) * int(padded_regions),),
            device=device,
            dtype=torch.float32,
        )
        with torch.inference_mode():
            ks_buf.zero_()
            ke_buf.zero_()
            # Bind-time constant, not per-step state: the scratch reset
            # leaves it untouched from here on (see _STEP5_DSA_BIND_CONSTANTS).
            k_scale.fill_(_STEP5_DSA_BIND_CONSTANTS["prefill_paged_logits_k_scale"])
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_k_fp8",
            (int(max_decode_rows) * int(padded_regions), 256),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_k_lens",
            (max(int(self.max_num_seqs), 1),),
            device=device,
            dtype=torch.int32,
        )
        # One window row per flattened token. Both indexer paths share it.
        for win_name, win_dtype in (
            ("decode_paged_logits_ks", torch.int32),
            ("decode_paged_logits_ke", torch.int32),
            ("decode_paged_logits_starts", torch.int32),
            ("decode_paged_logits_ends", torch.int32),
            ("decode_paged_logits_req", torch.int32),
        ):
            self._get_dsa_tensor_buffer_at_least(
                win_name,
                (int(max_decode_rows),),
                device=device,
                dtype=win_dtype,
            )
        # cu_q/cu_k are the batched prefix sums over prefill requests, so they
        # need num_prefill_reqs + 1 entries.  Reserve for the worst case; the
        # old (2,) reservation only covered the single-request layout that the
        # batched logits path replaced.
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_cu_q",
            (int(self.max_num_seqs) + 1,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_paged_logits_cu_k",
            (int(self.max_num_seqs) + 1,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_meta_region_counts",
            (decode_meta_rows, 1),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_meta_request_indices",
            (max_decode_rows,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_meta_region_packed_indices",
            (decode_meta_rows, 1, topk + 1),
            device=device,
            dtype=torch.int64,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_meta_row_ranges",
            (3, dsa_sparse_gqa.round_up(int(max_decode_rows), 4)),
            device=device,
            dtype=torch.int32,
        )
        for name in ("decode_meta_topk_row_starts", "decode_meta_topk_row_ends"):
            self._get_dsa_tensor_buffer_at_least(
                name,
                (max_decode_rows,),
                device=device,
                dtype=torch.int32,
            )
        decode_batch_row_req_idx = self._get_dsa_tensor_buffer_at_least(
            "decode_batch_row_req_idx",
            (max_decode_rows,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_batch_row_ends",
            (max_decode_rows,),
            device=device,
            dtype=torch.int32,
        )
        with torch.inference_mode():
            torch.arange(max_decode_rows, out=decode_batch_row_req_idx)
        self._get_dsa_tensor_buffer_at_least(
            "decode_kernel_block_table",
            (max_decode_rows, kernel_table_pages),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "prefill_kernel_block_table",
            (int(self.max_num_seqs), kernel_table_pages),
            device=device,
            dtype=torch.int32,
        )
        logical_max_model_len = int(self.max_model_len)
        if logical_max_model_len <= 0:
            logical_max_model_len = int(summary_cache.num_pages) * int(
                summary_cache.page_size
            )
        block_table_pages = max(
            1,
            (logical_max_model_len + int(summary_cache.page_size) - 1)
            // int(summary_cache.page_size),
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_q_le4_query_start_loc",
            (max_decode_rows + 1,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_q_le4_seq_lens",
            (max_decode_rows,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_q_le4_request_indices",
            (max_decode_rows,),
            device=device,
            dtype=torch.int32,
        )
        self._get_dsa_tensor_buffer_at_least(
            "decode_q_le4_block_table",
            (max_decode_rows, block_table_pages),
            device=device,
            dtype=torch.int32,
        )
        if self._num_speculative is not None:
            # MTP verify packs each request into one q_len=4 band. Reserve a
            # slot for every captured request even when a step mixes lengths 1..4.
            q4_rows = max_decode_batch * dsa_sparse_gqa.SPARSE_GQA_MAX_DECODE_QUERY_LEN
            q4_groups = int(self.num_kv_heads)
            self._get_dsa_tensor_buffer_at_least(
                "q4_query",
                (q4_rows, q4_groups, 4, 256),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self._get_dsa_tensor_buffer_at_least(
                "q4_weights",
                (q4_rows, q4_groups, 4),
                device=device,
                dtype=torch.float32,
            )
            self._get_dsa_tensor_buffer_at_least(
                "q4_table",
                (max_decode_batch,),
                device=device,
                dtype=torch.int32,
            )
            self._get_dsa_tensor_buffer_at_least(
                "q4_starts",
                (q4_rows,),
                device=device,
                dtype=torch.int32,
            )
            self._get_dsa_tensor_buffer_at_least(
                "q4_ends",
                (q4_rows,),
                device=device,
                dtype=torch.int32,
            )
            self._get_dsa_tensor_buffer_at_least(
                "q4_scores",
                (q4_rows, q4_groups, num_regions),
                device=device,
                dtype=torch.float32,
            )
        self._buffers.freeze()

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        dsa_proxy_query: torch.Tensor | None = None,
        dsa_proxy_key: torch.Tensor | None = None,
        dsa_proxy_weights: torch.Tensor | None = None,
        dsa_proxy_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "Step5 DSA attention does not support fused output quantization."
            )
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None:
            return output.zero_()
        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        step_metadata = self._get_step_metadata(attn_metadata)
        with torch.profiler.record_function("step5_dsa.summary_update"):
            summary_cache = self._maybe_update_summary_cache(
                proxy_key=dsa_proxy_key,
                attn_metadata=attn_metadata,
                num_actual_tokens=num_actual_tokens,
                proxy_z=dsa_proxy_z,
                step_metadata=step_metadata,
            )
        with torch.profiler.record_function("step5_dsa.sparse_gqa"):
            return self._forward_sparse_gqa(
                query=query,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                output=output,
                summary_cache=summary_cache,
                proxy_query=dsa_proxy_query,
                proxy_weights=dsa_proxy_weights,
                step_metadata=step_metadata,
                # FP8 KV-cache context (query quantizer + q/k/v descales);
                # ``None`` for fp16/bf16 layers.
                layer=layer,
            )

    def _get_or_build_runtime_layout(
        self,
        *,
        summary_cache: Step5SparseSummaryCache,
        attn_metadata: FlashAttentionMetadata,
        num_actual_tokens: int,
        padded_rows: int | None = None,
    ) -> Step5DSARuntimeLayout:
        live_tokens = int(num_actual_tokens)
        if padded_rows is None:
            padded_rows = dsa_sparse_gqa.round_up(live_tokens, 64)
        else:
            padded_rows = int(padded_rows)
            if padded_rows < live_tokens:
                raise ValueError(
                    "padded_rows must be greater than or equal to "
                    f"num_actual_tokens ({padded_rows} < {live_tokens})"
                )
        # Runtime layout is owned by Step5DSAStepMetadata, which is scoped to
        # one forward pass. Do not attach a shape-only cache to
        # ``attn_metadata``: CUDA-graph and piecewise paths may reuse the same
        # metadata object while updating slot_mapping/seq_lens in place, and a
        # cached layout would then retain stale physical slots or reset rows.
        device = attn_metadata.slot_mapping.device
        token_flat_slot = self._get_dsa_tensor_buffer_at_least(
            "csa_layout_flat_slot",
            (padded_rows,),
            device=device,
            dtype=torch.int64,
        )
        token_slots = self._get_dsa_tensor_buffer_at_least(
            "csa_layout_token_slots",
            (padded_rows,),
            device=device,
            dtype=torch.int64,
        )
        token_positions = self._get_dsa_tensor_buffer_at_least(
            "csa_layout_token_positions",
            (padded_rows,),
            device=device,
            dtype=torch.int64,
        )
        reset_slots = self._get_dsa_tensor_buffer_at_least(
            "csa_layout_reset_slots",
            (padded_rows,),
            device=device,
            dtype=torch.int64,
        )
        token_valid = self._get_dsa_tensor_buffer_at_least(
            "csa_layout_token_valid",
            (padded_rows,),
            device=device,
            dtype=torch.bool,
        )
        (
            token_flat_slot,
            token_slots,
            token_positions,
            reset_slots,
            token_valid,
        ) = build_decode_summary_layout_step3p5(
            attn_metadata.slot_mapping,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            num_actual_tokens=live_tokens,
            num_pages=int(summary_cache.num_pages),
            page_size=int(summary_cache.page_size),
            region_block_size=int(summary_cache.region_block_size),
            summaries_per_page=int(summary_cache.summaries_per_page),
            padded_rows=padded_rows,
            out_flat_slot=token_flat_slot,
            out_token_slots=token_slots,
            out_token_positions=token_positions,
            out_reset_slots=reset_slots,
            out_token_valid=token_valid,
        )
        layout = Step5DSARuntimeLayout(
            token_flat_slot=token_flat_slot,
            token_positions=token_positions,
            reset_slots=reset_slots,
            token_valid=token_valid,
        )
        return layout

    def _update_summary_cache_with_padded_layout(
        self,
        *,
        summary_cache: Step5SparseSummaryCache,
        layout: Step5DSARuntimeLayout,
        index_k: torch.Tensor,
        num_actual_tokens: int,
        proxy_dim: int,
        use_decode_update: bool = False,
        index_z: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        step_metadata: Step5DSAStepMetadata | None = None,
    ) -> None:
        live_tokens = int(num_actual_tokens)
        if live_tokens <= 0:
            return
        # The model-side sparse indexer already produces contiguous
        # [token, kv_head, proxy_dim] tensors. Keep the producer layout and
        # only create the fixed padded view below when the consumer requires
        # the 64-row layout.
        csa_index_k = index_k[:live_tokens, :, :proxy_dim]
        csa_index_z = index_z[:live_tokens, :, :proxy_dim]
        with torch.profiler.record_function("step5_dsa.summary.csa_update"):
            self._update_csa_summary_cache_with_padded_layout(
                summary_cache=summary_cache,
                layout=layout,
                index_k=csa_index_k,
                index_z=csa_index_z,
                live_tokens=live_tokens,
                use_decode_update=use_decode_update,
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                step_metadata=step_metadata,
            )

    def _initialize_csa_summary_state(
        self,
        summary_cache: Step5SparseSummaryCache,
    ) -> None:
        """Allocate the shared CSA runtime buffers for the paged route.

        Shapes come from :meth:`csa_shared_pool_plan`, which is also what the
        KV-cache byte budget reports, so allocation and accounting cannot drift.
        Backends that key region ownership in their own ``PagedCSAState``
        declare no pool rows and allocate nothing beyond the device-side
        allocation flag.
        """
        if int(summary_cache.proxy_dim) != 256:
            raise RuntimeError(
                "Step5 CSA paged update is specialized for proxy_dim 256, "
                f"got {summary_cache.proxy_dim}."
            )
        device = summary_cache.mean_cache.device
        total_regions = int(summary_cache.num_pages) * int(
            summary_cache.summaries_per_page
        )
        plan = self.csa_shared_pool_plan(total_regions=total_regions)
        stage_dtype = self._decode_out_dtype or torch.bfloat16
        logger.info_once(
            "Step5 CSA request_slot paged route (%d regions): "
            "no shared active-slot buffers to allocate.",
            total_regions,
        )
        assert plan == {}, "paged route keeps no shared-pool rows"
        setattr(
            summary_cache,
            "_step5_csa_paged_layer",
            PagedCSALayerState(
                max_num_seqs=int(self.max_num_seqs),
                window=2,
                device=device,
                dtype=stage_dtype,
                num_kv_heads=int(getattr(summary_cache, "num_kv_heads", 1) or 1),
            ),
        )

    @staticmethod
    def _csa_summary_state(
        summary_cache: Step5SparseSummaryCache,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """The shared active-slot pool, or None entries for a pool-free route.

        The paged route keeps region ownership in ``PagedCSAState`` and fails
        closed on a missing pool. Every other consumer already tolerates None
        (the CUDA-graph side-effect operands are optional).
        """
        return (
            getattr(summary_cache, "_step5_csa_active_region_ids", None),
            getattr(summary_cache, "_step5_csa_active_slot_by_region", None),
            getattr(summary_cache, "_step5_csa_numerator_cache", None),
            getattr(summary_cache, "_step5_csa_denominator_cache", None),
            getattr(summary_cache, "_step5_csa_max_cache", None),
        )

    def _get_or_attach_paged_state(
        self, summary_cache: Step5SparseSummaryCache
    ) -> PagedCSAState | None:
        """Resolve (and cache on the layer) the model-shared paged CSA state.

        Only the layer that runs the step-once block creates it; every other
        layer hits the registry and, by attaching it locally, also gives the
        page-recycle reset hook its route to the shared ownership tables.
        Returns None while the first step has not reached the once block.
        """
        if getattr(summary_cache, "_step5_csa_paged_layer", None) is None:
            return None
        state = getattr(summary_cache, "_step5_csa_paged_state", None)
        if state is None:
            state = get_paged_state(
                workspace=self._dsa_scratch_workspace,
                virtual_engine=self._dsa_virtual_engine(),
                num_pages=int(summary_cache.num_pages),
                summaries_per_page=int(summary_cache.summaries_per_page),
                max_num_seqs=int(self.max_num_seqs),
                max_rows=self._dsa_max_layout_rows(),
                device=summary_cache.mean_cache.device,
                provisional=self._num_speculative is not None,
                num_kv_heads=int(getattr(summary_cache, "num_kv_heads", 1) or 1),
            )
            setattr(summary_cache, "_step5_csa_paged_state", state)
        return state

    def _update_csa_summary_cache_with_padded_layout(
        self,
        *,
        summary_cache: Step5SparseSummaryCache,
        layout: Step5DSARuntimeLayout,
        index_k: torch.Tensor,
        index_z: torch.Tensor,
        live_tokens: int,
        use_decode_update: bool,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        step_metadata: Step5DSAStepMetadata | None,
    ) -> None:
        del layout, use_decode_update, query_start_loc, seq_lens, step_metadata
        if live_tokens <= 0:
            return
        # Stage masks rows past ``live_tokens``, so the padded zero+copy a
        # pad-to-grid route would need is never read here.
        if index_k.stride(-1) != 1 or index_z.stride(-1) != 1:
            index_k = index_k.contiguous()
            index_z = index_z.contiguous()
        state = self._get_or_attach_paged_state(summary_cache)
        assert state is not None, (
            "Step5 CSA paged state must be bound before the summary update; "
            "the step-once block creates it on the first layer."
        )
        with torch.profiler.record_function("step5_dsa.csa.request_slot_update_op"):
            paged_summary_update(
                state,
                cast(
                    "PagedCSALayerState",
                    getattr(summary_cache, "_step5_csa_paged_layer", None),
                ),
                mean_cache=summary_cache.mean_cache,
                index_k=index_k,
                index_z=index_z,
                live_tokens=int(live_tokens),
            )

    def _use_decode_summary_update(
        *,
        attn_metadata: FlashAttentionMetadata,
        num_actual_tokens: int,
    ) -> bool:
        del num_actual_tokens
        plan = getattr(attn_metadata, "step5_kernel_plan", None)
        if plan is None:
            raise RuntimeError(
                "Step5 DSA requires step5_kernel_plan on attention metadata"
            )
        return bool(cast(Step5KernelPlan, plan).use_flattened_decode)

    def _maybe_update_summary_cache(
        self,
        *,
        proxy_key: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        num_actual_tokens: int,
        proxy_z: torch.Tensor,
        step_metadata: Step5DSAStepMetadata,
    ) -> Step5SparseSummaryCache:
        index_k = proxy_key
        proxy_dim = int(index_k.shape[-1])
        use_decode_update = Step5DSAAttentionImpl._use_decode_summary_update(
            attn_metadata=attn_metadata,
            num_actual_tokens=num_actual_tokens,
        )
        summary_cache = self._summary_cache
        assert summary_cache is not None, (
            "Step5 sparse summary cache must be bound during KV cache "
            "initialization before attention forward."
        )
        if step_metadata.runtime_layout is None:
            with torch.profiler.record_function("step5_dsa.summary.build_layout"):
                step_metadata.runtime_layout = self._get_or_build_runtime_layout(
                    summary_cache=summary_cache,
                    attn_metadata=attn_metadata,
                    num_actual_tokens=num_actual_tokens,
                )
            paged_state = self._get_or_attach_paged_state(summary_cache)
            if paged_state is not None:
                with torch.profiler.record_function("step5_dsa.csa.paged_begin_step"):
                    fresh_layout = step_metadata.runtime_layout
                    verifier_kwargs: dict[str, Any] = {}
                    if paged_state.provisional:
                        # PD producers only compute committed prompt rows
                        # (the scheduler enforces max_tokens=1). Short chunks
                        # and warmup q1 rows are not draft verification, even
                        # when the decode-shaped metadata prefix includes them.
                        num_verifier_requests = int(
                            getattr(attn_metadata, "mtp_num_verifier_reqs", 0) or 0
                        )
                        csa_layer = getattr(
                            summary_cache, "_step5_csa_paged_layer", None
                        )
                        if getattr(csa_layer, "pd_capture_enabled", False):
                            num_verifier_requests = 0
                        verifier_kwargs = {
                            "valid_requests": getattr(
                                attn_metadata, "dsa_valid_requests", None
                            ),
                            "num_verifier_requests": num_verifier_requests,
                            "max_rows_per_req": int(self._num_speculative or 0) + 1,
                        }
                    csa_paged_begin_step(
                        paged_state,
                        token_flat_slot=fresh_layout.token_flat_slot,
                        token_positions=fresh_layout.token_positions,
                        token_valid=fresh_layout.token_valid,
                        reset_slots=fresh_layout.reset_slots,
                        # Required every step: each row's request id, which keys its
                        # staging slot, is recovered from these boundaries.
                        query_start_loc=attn_metadata.query_start_loc,
                        # The activation compress source can only carry work for a
                        # request feeding >= one full region (8) of contiguous rows.
                        # Decode requests are capped by reorder_batch_threshold
                        # (1 + num_speculative_tokens) < region, so a step with no
                        # prefills has a provably empty activation stream and the
                        # layer update skips that launch/publish pair (one fewer
                        # kernel per CSA layer per step).
                        may_compress_activations=(
                            int(getattr(attn_metadata, "num_prefills", 0) or 0) > 0
                        ),
                        **verifier_kwargs,
                    )
        layout = step_metadata.runtime_layout
        with torch.profiler.record_function("step5_dsa.summary.update_kernel"):
            self._update_summary_cache_with_padded_layout(
                summary_cache=summary_cache,
                layout=layout,
                index_k=index_k,
                num_actual_tokens=num_actual_tokens,
                proxy_dim=proxy_dim,
                use_decode_update=use_decode_update,
                index_z=proxy_z,
                query_start_loc=attn_metadata.query_start_loc,
                seq_lens=attn_metadata.seq_lens,
                step_metadata=step_metadata,
            )
        return summary_cache

    def _sparse_gqa_kv_cache_for_kernel(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kernel_page_size = PAGE_SIZE
        vllm_block_size = int(kv_cache.shape[2])
        if vllm_block_size <= 0 or vllm_block_size % kernel_page_size != 0:
            raise RuntimeError(
                "Step5 DSA sparse_gqa requires KV block size to be a "
                f"positive multiple of {kernel_page_size}, got "
                f"{vllm_block_size}."
            )
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        if self._fp8_kv_cache and key_cache.dtype != self.fp8_dtype:
            # vLLM allocates an FP8 KV cache as ``torch.uint8`` storage (see
            # ``STR_DTYPE_TO_TORCH_DTYPE``); the DSA FP8 entry points and the
            # cache writer both want the FP8 interpretation.  One byte per
            # element, so the shape is unchanged.
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if vllm_block_size == kernel_page_size:
            return key_cache, value_cache
        kernel_pages_per_vllm_block = vllm_block_size // kernel_page_size
        kernel_cache_shape = (
            int(key_cache.shape[0]) * kernel_pages_per_vllm_block,
            kernel_page_size,
            int(key_cache.shape[2]),
            int(key_cache.shape[3]),
        )
        return key_cache.reshape(kernel_cache_shape), value_cache.reshape(
            kernel_cache_shape
        )

    def _fp8_kv_context(
        self, layer: torch.nn.Module, num_rows: int
    ) -> Fp8KvCacheScales | None:
        """Collect the FP8 attention context for one sparse-attention call.

        MetaX FA3 needs the query in the same dtype as the cache and takes
        ``(rows, kv_heads)`` descales for q/k/v, matching vLLM's own
        FlashAttention implementation.  Non-FP8 layers return ``None``.
        """
        if not self._fp8_kv_cache:
            return None
        rows = max(int(num_rows), 1)
        heads = int(self.num_kv_heads)
        q_quant = getattr(layer, "query_quant", None)
        if q_quant is None:
            raise RuntimeError(
                "Step5 DSA has an FP8 KV cache but the layer has no QuantFP8 "
                "query path; MetaX FA3 requires query and key to share a dtype."
            )
        return Fp8KvCacheScales(
            q_quant=q_quant,
            q_scale=getattr(layer, "_q_scale", None),
            q_descale=self._expand_kv_descale(
                getattr(layer, "_q_scale", None), rows, heads
            ),
            k_descale=self._expand_kv_descale(
                getattr(layer, "_k_scale", None), rows, heads
            ),
            v_descale=self._expand_kv_descale(
                getattr(layer, "_v_scale", None), rows, heads
            ),
        )

    @staticmethod
    def _expand_kv_descale(
        scale: torch.Tensor | None, rows: int, heads: int
    ) -> torch.Tensor | None:
        """Expand a per-tensor or per-KV-head FP8 scale to ``(rows, heads)``."""
        if scale is None:
            return None
        if scale.numel() == 1:
            return scale.reshape(()).expand(rows, heads)
        if scale.numel() == heads:
            return scale.reshape(1, heads).expand(rows, heads)
        raise NotImplementedError(
            "Step5 DSA supports only per-tensor or per-KV-head FP8 KV cache "
            f"scales, got a {tuple(scale.shape)} scale for {heads} KV heads."
        )

    def _forward_sparse_gqa(
        self,
        *,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        summary_cache: Step5SparseSummaryCache,
        proxy_query: torch.Tensor,
        proxy_weights: torch.Tensor,
        step_metadata: Step5DSAStepMetadata,
        layer: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        query_start_loc = attn_metadata.query_start_loc
        metadata_num_reqs = int(query_start_loc.shape[0]) - 1
        num_reqs = int(getattr(attn_metadata, "num_actual_reqs", metadata_num_reqs))
        num_actual_tokens = int(getattr(attn_metadata, "num_actual_tokens", 0))
        max_query_len = int(getattr(attn_metadata, "max_query_len", 0) or 0)
        num_decode_reqs = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        num_verifier_reqs = int(getattr(attn_metadata, "mtp_num_verifier_reqs", 0) or 0)
        valid_requests = getattr(attn_metadata, "dsa_valid_requests", None)
        valid_tokens = getattr(attn_metadata, "dsa_valid_tokens", None)
        if _step5_dsa_is_cuda_graph_capturing() and (
            valid_requests is None or valid_tokens is None
        ):
            raise RuntimeError(
                "Step5 sparse decode CUDA Graph requires device-resident "
                "valid_requests and valid_tokens metadata"
            )

        with torch.profiler.record_function("step5_dsa.sparse_gqa.kv_cache_for_kernel"):
            key_cache, value_cache = self._sparse_gqa_kv_cache_for_kernel(kv_cache)

        region_block_size = int(self.sparse_region_block_size)
        max_seq_len = int(attn_metadata.max_seq_len)
        if max_seq_len <= 0:
            raise RuntimeError(
                "Step5 DSA requires a positive logical max_seq_len in "
                "attention metadata; refusing to derive it from physical KV "
                f"cache capacity {tuple(kv_cache.shape)}."
            )
        actual_num_regions = (max_seq_len + region_block_size - 1) // region_block_size

        # No pre-zero of ``output``: the paged-FA call below writes every row
        # (varlen ``cu_q`` covers all tokens, and rows with no live region get a
        # dummy ``seqlen=1``), and ``apply_empty_rows`` zeroes exactly those
        # empty rows afterwards.  The fill this replaced wrote 50 MB per DSA
        # layer for nothing (0.32 ms/step; see
        # ``agent_workspace/output_zero_gate/`` for the NaN-prefilled proof).

        plan = getattr(attn_metadata, "step5_kernel_plan", None)
        if plan is None:
            raise RuntimeError(
                "Step5 DSA requires step5_kernel_plan on attention metadata"
            )
        if bool(cast(Step5KernelPlan, plan).use_flattened_decode):
            dsa_sparse_gqa.arm_flattened_decode_indexer(
                step_metadata,
                max_query_len=max_query_len,
                query_start_loc=query_start_loc,
                valid_requests=valid_requests,
            )
            with torch.profiler.record_function("step5_dsa.sparse_gqa.decode_q_le4"):
                # The step metadata object can survive CUDA-graph replay.
                # Request lengths and block-table contents change even when
                # the flattened shape stays constant, so refresh the
                # graph-stable buffers on every execution.
                step_metadata.decode_flattened = (
                    dsa_sparse_gqa.flatten_decode_q_le4_metadata(
                        self._buffers,
                        query_start_loc=query_start_loc,
                        seq_lens=attn_metadata.seq_lens[:metadata_num_reqs],
                        block_table=attn_metadata.block_table[:metadata_num_reqs],
                        num_tokens=num_actual_tokens,
                    )
                )
                (
                    flat_query_start_loc,
                    flat_seq_lens,
                    flat_block_table,
                    flat_request_indices,
                ) = step_metadata.decode_flattened
                step_metadata.decode_request_indices = flat_request_indices
                step_metadata.decode_table_indices = flat_query_start_loc[:-1]
                return self._forward_sparse_gqa_decode(
                    query=query[:num_actual_tokens],
                    kv_cache=kv_cache,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    seq_lens=flat_seq_lens,
                    block_table=flat_block_table,
                    query_start_loc=flat_query_start_loc,
                    slot_mapping=attn_metadata.slot_mapping[:num_actual_tokens],
                    output=output,
                    summary_cache=summary_cache,
                    proxy_query=proxy_query[:num_actual_tokens],
                    proxy_weights=proxy_weights[:num_actual_tokens],
                    actual_num_regions=actual_num_regions,
                    step_metadata=step_metadata,
                    valid_requests=valid_requests,
                    valid_tokens=valid_tokens,
                    layer=layer,
                )

        # Not an all-decode step. Any decode prefix stays on q_len=1.
        step_metadata.decode_group_query_start = None
        step_metadata.decode_group_valid_requests = None
        verifier_reqs = getattr(attn_metadata, "mtp_num_verifier_reqs", None)
        if verifier_reqs is None:
            verifier_reqs = getattr(attn_metadata, "num_decodes", 0)
        num_decode_reqs = int(verifier_reqs or 0)
        if not 0 <= num_decode_reqs <= num_reqs:
            raise RuntimeError(
                "Step5 DSA decode request prefix is outside the live request "
                f"range: {num_decode_reqs} not in [0, {num_reqs}]"
            )
        query_start_loc_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
        if (
            not isinstance(query_start_loc_cpu, torch.Tensor)
            or query_start_loc_cpu.device.type != "cpu"
            or query_start_loc_cpu.dtype != torch.int32
            or query_start_loc_cpu.ndim != 1
            or int(query_start_loc_cpu.numel()) <= num_decode_reqs
        ):
            raise RuntimeError(
                "Step5 DSA requires CPU query metadata to cover the decode "
                f"request prefix, got {query_start_loc_cpu!r}"
            )
        num_decode_tokens = (
            int(query_start_loc_cpu[num_decode_reqs].item())
            if num_decode_reqs > 0
            else 0
        )
        if not 0 <= num_decode_tokens <= num_actual_tokens:
            raise RuntimeError(
                "Step5 DSA decode token prefix is outside the live token "
                f"range: {num_decode_tokens} not in [0, {num_actual_tokens}]"
            )

        if num_decode_reqs > 0:
            with torch.profiler.record_function("step5_dsa.sparse_gqa.mixed_decode"):
                decode_query_lens = (
                    query_start_loc_cpu[1 : num_decode_reqs + 1]
                    - query_start_loc_cpu[:num_decode_reqs]
                )
                if bool((decode_query_lens <= 0).any().item()) or bool(
                    (decode_query_lens > 4).any().item()
                ):
                    raise RuntimeError(
                        "Step5 DSA verifier decode requires one to four rows "
                        f"per request, got {decode_query_lens.tolist()}"
                    )
                flatten_decode = bool((decode_query_lens != 1).any().item())
                if flatten_decode:
                    step_metadata.decode_flattened = (
                        dsa_sparse_gqa.flatten_decode_q_le4_metadata(
                            self._buffers,
                            query_start_loc=query_start_loc[: num_decode_reqs + 1],
                            seq_lens=attn_metadata.seq_lens[:num_decode_reqs],
                            block_table=attn_metadata.block_table[:num_decode_reqs],
                            num_tokens=num_decode_tokens,
                        )
                    )
                    (
                        decode_query_start_loc,
                        decode_seq_lens,
                        decode_block_table,
                        flat_request_indices,
                    ) = step_metadata.decode_flattened
                    step_metadata.decode_request_indices = flat_request_indices
                    step_metadata.decode_table_indices = decode_query_start_loc[:-1]
                else:
                    decode_query_start_loc = query_start_loc[: num_decode_reqs + 1]
                    decode_seq_lens = attn_metadata.seq_lens[:num_decode_reqs]
                    decode_block_table = attn_metadata.block_table[:num_decode_reqs]
                self._forward_sparse_gqa_decode(
                    query=query[:num_decode_tokens],
                    kv_cache=kv_cache,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    seq_lens=decode_seq_lens,
                    block_table=decode_block_table,
                    query_start_loc=decode_query_start_loc,
                    slot_mapping=attn_metadata.slot_mapping[:num_decode_tokens],
                    output=output,
                    summary_cache=summary_cache,
                    proxy_query=proxy_query[:num_decode_tokens],
                    proxy_weights=proxy_weights[:num_decode_tokens],
                    actual_num_regions=actual_num_regions,
                    step_metadata=step_metadata,
                    valid_requests=valid_requests,
                    valid_tokens=valid_tokens,
                    layer=layer,
                )

        num_prefill_reqs = num_reqs - num_decode_reqs
        token_start = num_decode_tokens
        total_prefill_tokens = num_actual_tokens - token_start
        if num_prefill_reqs <= 0 or total_prefill_tokens <= 0:
            return output

        # The GPU attention metadata already exposes the step's logical
        # max_seq_len. Keep prefill sizing on that path; consulting
        # seq_lens_cpu here would reintroduce a host metadata side channel in
        # every layer of a mixed step.
        prefill_num_regions = actual_num_regions

        with torch.profiler.record_function("step5_dsa.sparse_gqa.prefill_mixed"):
            dsa_sparse_gqa.forward_prefill_tiles(
                self._buffers,
                self._fp8_kv_context,
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                kv_cache=kv_cache,
                output=output,
                summary_cache=summary_cache,
                proxy_query=proxy_query,
                proxy_weights=proxy_weights,
                attn_metadata=attn_metadata,
                num_decode_reqs=num_decode_reqs,
                num_decode_tokens=num_decode_tokens,
                num_prefill_reqs=num_prefill_reqs,
                total_prefill_tokens=total_prefill_tokens,
                actual_num_regions=prefill_num_regions,
                step_metadata=step_metadata,
                fa_version=self._fa_version,
                head_size=self.head_size,
                max_num_batched_tokens=self.max_num_batched_tokens,
                max_num_seqs=self.max_num_seqs,
                num_heads=self.num_heads,
                scale=self.scale,
                sparse_region_block_size=self.sparse_region_block_size,
                sparse_topk=self.sparse_topk,
                layer=layer,
            )
        return output

    def _forward_sparse_gqa_decode(
        self,
        *,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        slot_mapping: torch.Tensor,
        output: torch.Tensor,
        summary_cache: Step5SparseSummaryCache,
        proxy_query: torch.Tensor,
        proxy_weights: torch.Tensor,
        actual_num_regions: int,
        step_metadata: Step5DSAStepMetadata,
        valid_requests: torch.Tensor | None = None,
        valid_tokens: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        num_reqs = int(query.shape[0])
        if num_reqs <= 0:
            return output

        # Region-paged count of the KV cache the FA below will walk; it must
        # equal the ``_as_region_pages`` page count for the fused metadata to
        # describe the same pages the FA indexes.
        key_page_size = int(key_cache.shape[1])
        if key_page_size % REGION_BLOCK_SIZE == 0:
            region_pages: int | None = int(key_cache.shape[0]) * (
                key_page_size // REGION_BLOCK_SIZE
            )
        else:
            region_pages = None

        with torch.profiler.record_function("step5_dsa.decode.meta"):
            region_counts, region_packed_indices, seq_lens, fa_meta = (
                dsa_sparse_gqa.build_decode_meta(
                    self._buffers,
                    query=query,
                    proxy_query=proxy_query,
                    proxy_weights=proxy_weights,
                    seq_lens=seq_lens,
                    query_start_loc=query_start_loc[: num_reqs + 1],
                    block_table=block_table,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    summary_num_regions=actual_num_regions,
                    live_token_slots=slot_mapping,
                    step_metadata=step_metadata,
                    valid_requests=valid_requests,
                    valid_tokens=valid_tokens,
                    region_pages=region_pages,
                    sparse_region_block_size=self.sparse_region_block_size,
                    sparse_topk=self.sparse_topk,
                )
            )
        output_view = output.view(-1, self.num_heads, self.head_size)
        attn_out = output_view[:num_reqs]
        fp8 = self._fp8_kv_context(layer, num_reqs) if layer is not None else None
        with torch.profiler.record_function("step5_dsa.decode.attn_kernel"):
            sparse_attention_decode(
                query,
                key_cache,
                value_cache,
                region_packed_indices,
                region_counts,
                seq_lens,
                softmax_scale=float(self.scale),
                out=attn_out,
                valid_rows=valid_tokens,
                fa_meta=fa_meta,
                fa_version=self._fa_version,
                fp8=fp8,
            )
        return output


# FlashAttention normally packs K and V into the content dimension. Step5's
# DSA layers cannot use that layout: every DSA attention call takes separate
# key/value caches and re-pages them from vLLM's 64-entry blocks to the
# kernel's PAGE_SIZE-entry pages via .view(). Re-paging is only expressible as a view
# when each half is contiguous, which rules out every blocks-first arrangement.
#
# The layout cannot be chosen per layer either. vLLM shares one raw allocation
# between one layer of each KV cache group (get_kv_cache_config_from_groups), so
# a block ID must address the same bytes in every layer sharing it; when the
# groups disagree, GPUModelRunner._update_hybrid_attention_mamba_layout
# restrides the split view onto blocks-first storage and the halves stop being
# contiguous. Full-attention and sliding-window groups share allocations, so
# both kinds must use the same split layout.
class Step5SplitKVFlashAttentionBackend(FlashAttentionBackend):
    """FlashAttention pinned to the split KV layout Step5 kernels require."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        # Per-tensor FP8, served by MetaX FA3 (see
        # vllm_metax.third_party.fa_interface).
        "fp8",
        "fp8_e4m3",
    ]

    @staticmethod
    def get_kv_cache_transfer_layout() -> str:
        return "split_kv"

    @staticmethod
    def get_name() -> str:
        return "STEP5_FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type[FlashAttentionImpl]:
        return Step5SplitKVFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:
        return Step5FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if cache_dtype_str in ("fp8", "fp8_e4m3"):
            # MetaX FA3 gates the FP8 cache on a power-of-two page size.
            if block_size <= 0 or block_size & (block_size - 1) != 0:
                raise ValueError("FP8 KV cache block size must be a power of two.")
        elif block_size % PAGE_SIZE != 0:
            raise ValueError(f"Block size must be a multiple of {PAGE_SIZE}.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        # ``FlashAttentionBackend.supports_kv_cache_dtype`` additionally asks
        # the installed FlashAttention build whether it can read a quantized
        # KV cache (an FA3/SM90 or FA4/SM100 question).  MetaX answers it
        # through its own FA2/FA3 selection instead.
        if kv_cache_dtype is None:
            return True
        if kv_cache_dtype not in cls.supported_kv_cache_dtypes:
            return False
        return flash_attn_supports_kv_cache_dtype(kv_cache_dtype)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # Per AttentionBackend.get_kv_cache_stride_order, raising here makes the
        # physical layout match the logical shape above.
        raise NotImplementedError

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return get_flash_attn_version() == 3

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
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            if head_size < 16 or head_size > 256 or head_size % 16 != 0:
                return (
                    "MetaX FA3 FP8 KV cache requires head_size to be a "
                    "multiple of 16 and no greater than 256 "
                    f"(got {head_size})"
                )
            if block_size is not None and (
                block_size <= 0 or block_size & (block_size - 1) != 0
            ):
                return "MetaX FA3 FP8 KV cache requires a power-of-two block_size"
            if device_capability < DeviceCapability(8, 9):
                return "MetaX FA3 FP8 KV cache requires device capability >= 8.9"
            if not flash_attn_supports_kv_cache_dtype(
                kv_cache_dtype,
                head_size=head_size,
                head_size_v=head_size,
                has_sinks=has_sink,
                kernel_block_size=block_size,
            ):
                return fa_version_unsupported_reason(3) or (
                    "the selected MetaX FlashAttention configuration does not "
                    "provide FA3, which is required for FP8 KV cache"
                )
        elif block_size is not None and block_size % 16 != 0:
            return "MetaX FlashAttention requires block_size to be a multiple of 16"
        if (
            use_mm_prefix
            and get_flash_attn_version(head_size=head_size, has_sinks=has_sink) != 4
        ):
            return (
                "mm_prefix (PrefixLM bidirectional attention) requires "
                "FlashAttention v4, which does not resolve for this "
                "head_size"
            )
        return None


class Step5DSAAttentionBackend(Step5SplitKVFlashAttentionBackend):
    """Backend entry for Step5 GQA + DSA attention."""

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        spec = super().customize_spec(spec)
        if isinstance(spec, Step5CSAOwnerSpec):
            return spec
        assert type(spec) is FullAttentionSpec
        return Step5CSAOwnerSpec(
            **{field.name: getattr(spec, field.name) for field in fields(spec)}
        )

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        # Per-tensor FP8.  The cache is stored in FP8 and consumed through the
        # FP8 DSA entry points (see step5_kernel.sparse_attn).
        "fp8",
        "fp8_e4m3",
    ]
    forward_includes_kv_cache_update: bool = False
    # Marker consumed by the Step5MooncakeConnector topology: Step5 keeps K
    # and V in an outer dimension, so the connector registers two regions.
    is_step5_split_kv: ClassVar[bool] = True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return int(head_size) in (128, 192)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # Both the page-sidecar NIXL route and the split-KV Mooncake route are
        # supported; each connector owns its sidecar state restoration.
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        del capability
        return True

    @staticmethod
    def get_attention_warmup_num_tokens() -> int:
        # Dummy prefill longer than four tokens exercises the sparse prefill
        # path (q_len<=4 stays on the decode path already covered by CUDA
        # graph capture).
        return 16

    @staticmethod
    def get_attention_warmup_decode_query_len() -> int:
        # Persistent DSA state must run before the first real request. The
        # runner raises this to its MTP query length when speculative
        # decoding is active.
        return 1

    @staticmethod
    def get_name() -> str:
        return "STEP5_DSA"

    @staticmethod
    def get_impl_cls() -> type[Step5DSAAttentionImpl]:
        return Step5DSAAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:
        return Step5DSAMetadataBuilder


# --- register Step5 attention backend names with the framework ------------
# vLLM resolves a backend *name* through AttentionBackendEnum before it can ask
# the platform for the class. The 0.33 fork only ships STEP5_DSA, so the split-KV
# flash backend name has to be registered explicitly; STEP5_DSA is re-pointed at
# our implementation so the NVIDIA default path is never imported on MACA.
def _register_step5_attention_backends() -> None:
    try:
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )
    except Exception:
        return

    for _name, _cls in (
        ("STEP5_FLASH_ATTN", Step5SplitKVFlashAttentionBackend),
        ("STEP5_DSA", Step5DSAAttentionBackend),
    ):
        try:
            register_backend(_name)(_cls)
        except Exception:
            try:
                register_backend(AttentionBackendEnum[_name])(_cls)
            except Exception:
                pass


_register_step5_attention_backends()
