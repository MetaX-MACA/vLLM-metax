# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 sparse summary cache side storage."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import KVCacheSpec

from . import envs as step5_envs

logger = init_logger(__name__)

# One FP8 summary row covers one CSA region; the KV block size must therefore
# be a whole number of regions.
_CSA_REGION_TOKENS = 8


@dataclass
class Step5DSAScratchWorkspace:
    """Scratch storage shared by all DSA attention layers in one model."""

    tensor_buffers_by_engine: dict[int, dict[str, torch.Tensor]] = field(
        default_factory=dict
    )
    # A single dependency token per virtual engine is shared by every DSA
    # attention call.  The token is intentionally kept separate from the
    # scratch-buffer accounting: it is a graph-ordering primitive, not a
    # producer workspace, and counting it as a scratch buffer would make the
    # public reset count depend on this implementation detail.
    order_tokens_by_engine: dict[int, torch.Tensor] = field(default_factory=dict)
    memory_profiled: bool = False
    allocations_locked: bool = False

    def __post_init__(self) -> None:
        # Tests and a few compatibility paths construct a profiled workspace
        # from already allocated buffers.  Materialize the matching ordering
        # tokens at construction time so a locked workspace never grows on its
        # first real forward.
        for virtual_engine, buffers in self.tensor_buffers_by_engine.items():
            if virtual_engine in self.order_tokens_by_engine:
                continue
            device = next(
                (buffer.device for buffer in buffers.values()),
                None,
            )
            if device is not None:
                self.order_tokens_by_engine[int(virtual_engine)] = torch.zeros(
                    (1,), device=device, dtype=torch.int64
                )

    def get_order_token(
        self,
        virtual_engine: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Return the preallocated cross-layer ordering token.

        All DSA layers use a common scratch pool.  TorchDynamo cannot
        reliably infer that distinct shaped views returned by
        ``_get_dsa_tensor_buffer_at_least`` alias the same backing storage,
        so the outer DSA custom op carries this explicit token and mutates it.
        Do not silently allocate it on the first real forward after profiling;
        that would invalidate compiled/CUDA-graph addresses.
        """
        virtual_engine = int(virtual_engine)
        token = self.order_tokens_by_engine.get(virtual_engine)
        if (
            token is None
            or token.device != device
            or token.dtype is not torch.int64
            or tuple(token.shape) != (1,)
        ):
            if self.allocations_locked:
                raise RuntimeError(
                    "Step5 DSA ordering-token capacity was exceeded after bind: "
                    f"virtual_engine={virtual_engine}, device={device}."
                )
            token = torch.zeros((1,), device=device, dtype=torch.int64)
            self.order_tokens_by_engine[virtual_engine] = token
        return token

    @torch.inference_mode()
    def reset_runtime_state(self) -> int:
        """Restore shared DSA scratch without changing captured addresses."""
        sentinel_minus_one = {
            "csa_prefill_scratch_region_ids",
            "csa_prefill_scratch_row_map",
        }
        # A constant that is not per-step state: the CSA summaries are bare
        # e4m3, so the prefill band's K coefficient is fixed at bind. The
        # reset must not write it at all -- zeroing it left every later
        # request scoring zero, and rewriting it would still be a runtime
        # choice where a constant belongs.
        num_buffers = 0
        for buffers in self.tensor_buffers_by_engine.values():
            for name, buffer in buffers.items():
                if name in sentinel_minus_one:
                    buffer.fill_(-1)
                elif name in _STEP5_DSA_BIND_CONSTANTS:
                    continue
                else:
                    buffer.zero_()
                num_buffers += 1
        for token in self.order_tokens_by_engine.values():
            token.zero_()
        return num_buffers


def step5_sparse_summary_cache_bytes_per_block(
    *,
    block_size: int,
    region_block_size: int,
    proxy_dim: int,
    num_kv_heads: int = 1,
    sum_dtype: torch.dtype | None = None,
    count_dtype: torch.dtype | None = None,
) -> int:
    proxy_dim = int(proxy_dim)
    num_kv_heads = int(num_kv_heads)
    if proxy_dim <= 0 or num_kv_heads <= 0:
        raise ValueError(
            "Step5 sparse summary cache requires positive proxy_dim and "
            f"num_kv_heads, got proxy_dim={proxy_dim}, "
            f"num_kv_heads={num_kv_heads}."
        )
    fragments = Step5SparseSummaryCacheConfig.max_region_fragments_per_block(
        block_size=block_size, region_block_size=region_block_size
    )
    # Only FP8 mean values belong to the prefix-cache backing. FP32 sum/count
    # tensors are producer workspaces allocated separately.
    del sum_dtype, count_dtype
    return int(fragments * num_kv_heads * proxy_dim)


# These helpers are shared by MTP and can receive offset views from an ubatch.
# Pointer alignment is therefore runtime data, not a compile-key dimension.


@dataclass(frozen=True)
class Step5SparseSummaryCacheConfig:
    num_pages: int
    page_size: int
    region_block_size: int
    num_kv_heads: int
    proxy_dim: int

    def __post_init__(self) -> None:
        for name in (
            "num_pages",
            "page_size",
            "region_block_size",
            "num_kv_heads",
            "proxy_dim",
        ):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")

    @staticmethod
    def max_region_fragments_per_block(
        *,
        block_size: int,
        region_block_size: int,
    ) -> int:
        block_size = int(block_size)
        region_block_size = int(region_block_size)
        if block_size <= 0 or region_block_size <= 0:
            raise ValueError(
                "Step5 sparse requires positive block_size and "
                "region_block_size, "
                f"got block_size={block_size}, "
                f"region_block_size={region_block_size}."
            )
        common = math.gcd(block_size, region_block_size)
        return (
            block_size + region_block_size - common + region_block_size - 1
        ) // region_block_size

    @property
    def max_region_fragments_per_page(self) -> int:
        return self.max_region_fragments_per_block(
            block_size=self.page_size,
            region_block_size=self.region_block_size,
        )

    @property
    def summaries_per_page(self) -> int:
        return self.max_region_fragments_per_page

    @property
    def sum_shape(self) -> tuple[int, int, int, int]:
        return (
            self.num_pages,
            self.summaries_per_page,
            self.num_kv_heads,
            self.proxy_dim,
        )

    @property
    def count_shape(self) -> tuple[int, int, int]:
        return (self.num_pages, self.summaries_per_page, self.num_kv_heads)


_STEP5_DSA_BIND_CONSTANTS = {
    # The CSA summaries are bare e4m3 (no per-region dequantization), so the
    # prefill band's K coefficient is the multiplicative identity. It is a
    # bind-time constant, not per-step state: bind_summary_cache writes it
    # once and everything after that only reads it.
    "prefill_paged_logits_k_scale": 1.0,
}
"""Buffers that hold a bind-time constant; the scratch reset leaves them alone."""


class Step5SparseSummaryCache:
    """Per-layer physical KV sidecar used by Step5 sparse selection.

    The first dimensions mirror FlashAttention KV cache pages. Local prefix
    cache hits reuse physical pages through ``block_table``, so summary sum/count
    follow the same physical KV block lifetime.
    """

    _step5_csa_active_region_ids: torch.Tensor
    _step5_csa_active_slot_by_region: torch.Tensor
    _step5_csa_numerator_cache: torch.Tensor
    _step5_csa_denominator_cache: torch.Tensor
    _step5_csa_max_cache: torch.Tensor
    mean_cache: torch.Tensor
    mean_cache_scale: torch.Tensor | None

    def __init__(
        self,
        *,
        config: Step5SparseSummaryCacheConfig,
        sum_cache: torch.Tensor | None = None,
        count_cache: torch.Tensor | None = None,
        mean_cache: torch.Tensor | None = None,
        mean_cache_scale: torch.Tensor | None = None,
        blocks_per_scheduler_block: int = 1,
    ) -> None:
        self.config = config
        self.mean_cache_scale = mean_cache_scale
        if (sum_cache is None) != (count_cache is None):
            raise ValueError(
                "Step5 sparse sum_cache and count_cache must be provided "
                "together, or both omitted on routes whose backend never "
                "reduces through them."
            )
        if sum_cache is None and mean_cache is None:
            raise ValueError(
                "Step5 sparse summary cache requires an explicit mean_cache "
                "when the sum/count scratch is omitted."
            )
        self.sum_cache = sum_cache
        self.count_cache = count_cache
        if mean_cache is None:
            assert sum_cache is not None
            mean_cache = torch.zeros(
                self.config.sum_shape, device=sum_cache.device, dtype=torch.uint8
            )
        self.mean_cache = mean_cache
        self.blocks_per_scheduler_block = max(1, int(blocks_per_scheduler_block))
        if sum_cache is not None:
            assert count_cache is not None
            expected_sum_shape = (
                int(sum_cache.shape[0]),
                1,
                self.num_kv_heads,
                self.proxy_dim,
            )
            if tuple(sum_cache.shape) != expected_sum_shape:
                raise ValueError(
                    "Step5 sparse sum_cache shape mismatch: expected "
                    f"{expected_sum_shape}, got {tuple(sum_cache.shape)}."
                )
            expected_count_shape = (
                int(count_cache.shape[0]),
                1,
                self.num_kv_heads,
            )
            if tuple(count_cache.shape) != expected_count_shape:
                raise ValueError(
                    "Step5 sparse count_cache shape mismatch: expected "
                    f"{expected_count_shape}, got {tuple(count_cache.shape)}."
                )
        if tuple(self.mean_cache.shape) != self.config.sum_shape:
            raise ValueError(
                "Step5 sparse mean_cache shape mismatch: expected "
                f"{self.sum_shape}, got {tuple(self.mean_cache.shape)}."
            )
        if self.mean_cache.dtype != torch.uint8:
            raise ValueError(
                "Step5 sparse mean_cache must be uint8 FP8 storage, got "
                f"{self.mean_cache.dtype}."
            )

    @property
    def num_pages(self) -> int:
        return self.config.num_pages

    @property
    def page_size(self) -> int:
        return self.config.page_size

    @property
    def region_block_size(self) -> int:
        return self.config.region_block_size

    @property
    def num_kv_heads(self) -> int:
        return self.config.num_kv_heads

    @property
    def proxy_dim(self) -> int:
        return self.config.proxy_dim

    @property
    def summaries_per_page(self) -> int:
        return self.config.summaries_per_page

    @property
    def sum_shape(self) -> tuple[int, int, int, int]:
        return self.config.sum_shape

    @property
    def count_shape(self) -> tuple[int, int, int]:
        return self.config.count_shape

    @torch.inference_mode()
    def reset_runtime_state(
        self,
        *,
        reset_producer_scratch: bool = True,
    ) -> None:
        """Clear persistent DSA state without reallocating captured tensors."""
        if reset_producer_scratch and self.sum_cache is not None:
            assert self.count_cache is not None
            self.sum_cache.zero_()
            self.count_cache.zero_()
        self.mean_cache.zero_()

    def _reset_scheduler_block_ids(
        self,
        block_ids: torch.Tensor,
        *,
        blocks_per_scheduler_block: int,
        clear_mean: bool = True,
    ) -> None:
        """Logical-layout page reset; bound at import time by ``csa_paged``.

        ``ensure_summary_cache_reset_override`` binds
        ``csa_paged._reset_scheduler_block_ids_metax`` onto this class before
        any model forward, because only the CUDA reset path needs the
        CuTe-DSL-free implementation and the cache class itself must not
        import the kernel package.
        """
        raise RuntimeError(
            "Step5 sparse summary cache page reset was called before "
            "ensure_summary_cache_reset_override() bound the MetaX "
            "implementation. Call it during attention-impl construction."
        )

    def reset_blocks(
        self, block_ids: torch.Tensor | list[int], *, clear_mean: bool = True
    ) -> None:
        if isinstance(block_ids, torch.Tensor):
            ids = block_ids
            if ids.device != self.mean_cache.device or ids.dtype != torch.long:
                ids = ids.to(device=self.mean_cache.device, dtype=torch.long)
        else:
            ids = torch.tensor(
                block_ids, device=self.mean_cache.device, dtype=torch.long
            )
        if ids.numel() == 0:
            return
        if self.mean_cache.device.type == "cuda":
            self._reset_scheduler_block_ids(
                ids, blocks_per_scheduler_block=1, clear_mean=clear_mean
            )
            return
        valid = (ids >= 0) & (ids < self.num_pages)
        if not bool(valid.any()):
            return
        ids = ids[valid].unique()
        # sum/count are shared producer scratch; only the prefix-owned mean
        # payload is reset per physical page. Request-keyed staging keeps its
        # token rows in ``PagedCSAState``, so there are no slots to retire.
        if clear_mean:
            self.mean_cache.index_fill_(0, ids, 0)

    def reset_scheduler_blocks(
        self, block_ids: torch.Tensor | list[int], *, clear_mean: bool = True
    ) -> None:
        if isinstance(block_ids, torch.Tensor):
            ids = block_ids
            if ids.device != self.mean_cache.device or ids.dtype != torch.long:
                ids = ids.to(device=self.mean_cache.device, dtype=torch.long)
        else:
            if not block_ids:
                return
            ids = torch.tensor(
                block_ids, device=self.mean_cache.device, dtype=torch.long
            )
        if ids.numel() == 0:
            return
        ratio = max(1, int(self.blocks_per_scheduler_block))
        if self.mean_cache.device.type == "cuda":
            self._reset_scheduler_block_ids(
                ids, blocks_per_scheduler_block=ratio, clear_mean=clear_mean
            )
            return
        if ratio == 1:
            reset_block_ids = ids
        else:
            expanded_block_ids: list[int] = []
            for block_id in ids.tolist():
                base = int(block_id) * ratio
                expanded_block_ids.extend(range(base, base + ratio))
            reset_block_ids = expanded_block_ids
        self.reset_blocks(reset_block_ids, clear_mean=clear_mean)

    def warmup_scheduler_block_reset(self) -> None:
        if self.mean_cache.device.type != "cuda":
            return
        # Warm the fixed reset launch with a valid scheduler id.  The
        # active-region table is initialized with -1 and is state, not a
        # page-id input; passing it here used to make warmup depend on a
        # sentinel and could also feed -1 into the backing reset.
        warmup_block = torch.zeros(
            (1,), device=self.mean_cache.device, dtype=torch.long
        )
        reset_ratio = max(1, int(self.blocks_per_scheduler_block))
        for clear_mean in (True, False):
            self._reset_scheduler_block_ids(
                warmup_block,
                blocks_per_scheduler_block=reset_ratio,
                clear_mean=clear_mean,
            )


class Step5SparseSummaryCacheBackend(AttentionBackend):
    class MetadataBuilder(AttentionMetadataBuilder[CommonAttentionMetadata]):
        _cudagraph_support = AttentionCGSupport.ALWAYS
        supports_update_block_table: bool = True
        reorder_batch_threshold: int | None = None

        def __init__(
            self,
            kv_cache_spec: Any,
            layer_names: list[str],
            vllm_config: Any,
            device: torch.device,
        ) -> None:
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> CommonAttentionMetadata:
            del common_prefix_len, fast_build
            return common_attn_metadata

        def update_block_table(
            self,
            metadata: CommonAttentionMetadata,
            blk_table: torch.Tensor,
            slot_mapping: torch.Tensor,
        ) -> CommonAttentionMetadata:
            return metadata.replace(
                block_table_tensor=blk_table,
                slot_mapping=slot_mapping,
            )

    class NoOpImpl(AttentionImpl[CommonAttentionMetadata]):
        def __init__(
            self,
            num_heads: int,
            head_size: int,
            scale: float,
            num_kv_heads: int | None = None,
            alibi_slopes: list[float] | None = None,
            sliding_window: int | None = None,
            kv_cache_dtype: str = "auto",
            logits_soft_cap: float | None = None,
            attn_type: str = "decoder",
            kv_sharing_target_layer_name: str | None = None,
        ) -> None:
            del (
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
            )

        def forward(
            self,
            layer: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: CommonAttentionMetadata,
            output: torch.Tensor | None = None,
            output_scale: torch.Tensor | None = None,
            output_block_scale: torch.Tensor | None = None,
        ) -> torch.Tensor:
            raise RuntimeError(
                "Step5 sparse summary cache layer is a KV side buffer and must "
                "not run attention forward."
            )

    forward_includes_kv_cache_update: bool = False
    supported_dtypes = [torch.uint8]
    supported_kv_cache_dtypes: list[str] = []

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        # The summary page is one row per CSA region, so a block must hold a
        # whole number of regions.
        del kv_cache_spec
        return [MultipleOf(_CSA_REGION_TOKENS)]

    @staticmethod
    def get_name() -> str:
        return "STEP5_SPARSE_SUMMARY"

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl[CommonAttentionMetadata]]:
        return Step5SparseSummaryCacheBackend.NoOpImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder[CommonAttentionMetadata]]:
        return Step5SparseSummaryCacheBackend.MetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        assert int(block_size) > 0 and int(num_kv_heads) > 0 and int(head_size) > 0, (
            "Step5 sparse summary cache shape requires positive block_size, "
            "num_kv_heads and head_size, got "
            f"block_size={block_size}, num_kv_heads={num_kv_heads}, "
            f"head_size={head_size}."
        )
        return (int(num_blocks), int(block_size) * int(num_kv_heads) * int(head_size))

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        return (0, 1) if not include_num_layers_dimension else (0, 1, 2)


class Step5SparseSummaryCacheLayer(torch.nn.Module, AttentionLayerBase):
    """Step5-private layer that owns the sparse summary KV side buffer."""

    def __init__(
        self,
        *,
        prefix: str,
        target_impl: Any,
        sparse_config: Any,
        main_layer_name: str,
        static_forward_context: dict[str, Any],
    ) -> None:
        super().__init__()
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self
        # Kept for bind_kv_cache: vLLM 0.33 binds through the layer instead of
        # a planner hook, so the shared DSA workspace is initialized here.
        self._static_forward_context = static_forward_context
        self.layer_name = prefix
        self.impl = Step5SparseSummaryCacheBackend.NoOpImpl(1, 1, 1.0)
        self._target_impl = target_impl
        self._sparse_config = sparse_config
        self._main_layer_name = str(main_layer_name)
        self._kv_cache = torch.tensor([])
        self._kv_cache_block_size: int | None = None
        self._dsa_scratch_workspace: Step5DSAScratchWorkspace | None = None
        self._owns_dsa_scratch_workspace = False
        self._budget_bytes_per_page: int | None = None
        self._backing_bytes_per_page: int | None = None
        self._reverse_map_bytes_per_page: int = 0
        self._ownership_map_bytes_per_page: int = 0
        self._bound_summary_config: Step5SparseSummaryCacheConfig | None = None
        self._budget_only_cache: Step5SparseSummaryCache | None = None
        from vllm.config import get_current_vllm_config
        from .pd_paged_tail import enabled, raw_tail_rows, raw_tail_slots
        from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
            step5_region_replay_enabled,
        )

        config = get_current_vllm_config()
        self._pd_enabled = enabled(config)
        self._pd_tail_rows = raw_tail_rows(config)
        self._pd_raw_slots = raw_tail_slots(config) if self._pd_tail_rows else 0
        # Region replay imports the open region's raw rows too, so the ring is
        # live on both peers; the flag, not the row count, says so.
        self._pd_region_replay = bool(
            self._pd_enabled and step5_region_replay_enabled(config)
        )
        # Also identifies committed producer queries in sparse_attention: short
        # prompt chunks must not become verifier rows when raw capture is off.
        self._pd_capture_enabled = bool(
            self._pd_enabled and config.kv_transfer_config.kv_role == "kv_producer"
        )
        self._pd_raw_slab: torch.Tensor | None = None
        self._pd_raw_tail: torch.Tensor | None = None
        self._pd_raw_positions: torch.Tensor | None = None
        self._pd_registered = False

    @property
    def kv_cache(self) -> torch.Tensor:
        return self._kv_cache

    @kv_cache.setter
    def kv_cache(self, value: torch.Tensor) -> None:
        if getattr(self, "_pd_registered", False):
            # ``_cleanup_profiling_kv_cache`` clears the cache during engine
            # shutdown. Clearing is safe even after registration; only a real
            # rebind would invalidate the registered sidecar addresses.
            if isinstance(value, torch.Tensor) and value.numel() == 0:
                self._kv_cache = value
                self._clear_summary_cache_binding()
                return
            raise RuntimeError(
                "Cannot rebind Step5 sidecars while NIXL owns registration"
            )
        self._kv_cache = value
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            self._clear_summary_cache_binding()
            return
        self._bind_summary_cache(value)

    def _clear_summary_cache_binding(self) -> None:
        """Release tensors owned by a previous KV-cache binding."""
        workspaces = (
            self._dsa_scratch_workspace,
            getattr(self._target_impl, "_dsa_scratch_workspace", None),
        )
        seen_workspaces: set[int] = set()
        profiled_workspace: Step5DSAScratchWorkspace | None = None
        for workspace in workspaces:
            if not isinstance(workspace, Step5DSAScratchWorkspace):
                continue
            workspace_id = id(workspace)
            if workspace_id in seen_workspaces:
                continue
            seen_workspaces.add(workspace_id)
            if workspace.memory_profiled:
                if (
                    profiled_workspace is not None
                    and profiled_workspace is not workspace
                ):
                    raise RuntimeError(
                        "Step5 side storage references multiple profiled DSA "
                        "scratch workspaces."
                    )
                profiled_workspace = workspace
            else:
                workspace.tensor_buffers_by_engine.clear()
                workspace.order_tokens_by_engine.clear()

        self._budget_only_cache = None
        self._pd_raw_slab = None
        self._pd_raw_tail = None
        self._pd_raw_positions = None
        self._bound_summary_config = None
        self._dsa_scratch_workspace = profiled_workspace
        if profiled_workspace is None:
            self._owns_dsa_scratch_workspace = False
        self._target_impl._summary_cache = None
        self._target_impl._summary_cache_config = None
        self._target_impl._dsa_scratch_bound = False

    @property
    def side_kv_cache(self) -> torch.Tensor:
        # Present the (nb, allocated_bytes) backing as a (1, nb, allocated_bytes)
        # region-major tensor so a generic block-id transfer treats it as a
        # single-region layer (shape[0] == 1), 1:1 aligned with the owner KV
        # blocks.  Storage and the summary kernels are unchanged.
        return self._kv_cache.unsqueeze(0)

    @property
    def main_layer_name(self) -> str:
        return self._main_layer_name

    def get_kv_cache_transfer_sidecars(self) -> dict[str, torch.Tensor]:
        """Stationary payload pages; no physical ownership maps are exported.

        The NIXL registration keeps the backing alive and inherits the owner's
        cache-group/block mapping. The PD raw tail is NOT a page sidecar: it is
        request-slot keyed and registered outside this manifest by the connector
        (see ``get_pd_raw_tail_slot_buffer``), so a prompt's whole block table
        never drags a tail copy per page.
        """
        if self._budget_only_cache is None or self._kv_cache.numel() == 0:
            raise RuntimeError("Summary sidecar must be bound before registration")
        return {"summary_v1": self._kv_cache}

    def get_pd_raw_tail_slot_buffer(self) -> torch.Tensor | None:
        """Per-request raw-tail slab registered by the Step5 connector."""
        return self._pd_raw_slab

    def get_kv_cache_handoff_factory(self):
        if not self._pd_enabled:
            return None
        from .pd_paged_tail import create_handoff

        return create_handoff

    def get_kv_cache_transfer_sidecar_tp_shards(self) -> dict[str, int]:
        # Summary/raw K/Z follow indexer K heads, NOT query provider groups
        # or the main attention KV heads. The supported checkpoint has one.
        if int(self._sparse_config.sparse_indexer_num_k_heads) != 1:
            raise NotImplementedError("PD sidecars require one global indexer K head")
        return {name: 1 for name in self.get_kv_cache_transfer_sidecars()}

    def get_pd_transfer_binding(self, *, for_restore: bool = False):
        """Describe local state without changing its kernel-facing layout.

        The handoff uses this eager primitive immediately before the first
        resumed forward, after the connector has completed all page READs.
        """
        from .pd_transfer import Step5DSATransferBinding

        cache = self._budget_only_cache
        if cache is None or self._kv_cache_block_size is None:
            raise RuntimeError("Step5 summary storage has not been bound")
        state = self._target_impl._get_or_attach_paged_state(cache)
        binding = Step5DSATransferBinding(
            owner=self._main_layer_name,
            summary_pages=self._kv_cache,
            state=state,
            layer=getattr(cache, "_step5_csa_paged_layer", None),
            block_size=self._kv_cache_block_size,
        )
        binding.validate(for_restore=for_restore)
        return binding

    @staticmethod
    def _side_storage_peers(
        forward_context: dict[str, Any],
    ) -> list[Step5SparseSummaryCacheLayer]:
        peers: list[Step5SparseSummaryCacheLayer] = []
        seen_layers: set[int] = set()
        for layer in forward_context.values():
            if not isinstance(layer, Step5SparseSummaryCacheLayer):
                continue
            layer_id = id(layer)
            if layer_id in seen_layers:
                continue
            seen_layers.add(layer_id)
            peers.append(layer)
        if not peers:
            raise RuntimeError("Step5 sparse summary side storage is missing.")
        peers.sort(key=lambda layer: layer.layer_name)
        return peers

    @classmethod
    def _ensure_shared_scratch_workspace(
        cls,
        forward_context: dict[str, Any],
    ) -> tuple[
        Step5SparseSummaryCacheLayer,
        Step5DSAScratchWorkspace,
        list[Step5SparseSummaryCacheLayer],
    ]:
        peers = cls._side_storage_peers(forward_context)
        owner = peers[0]
        workspace: Step5DSAScratchWorkspace | None = owner._dsa_scratch_workspace
        if workspace is None:
            workspace = Step5DSAScratchWorkspace()
            owner._dsa_scratch_workspace = workspace
        for peer in peers:
            if (
                getattr(peer._target_impl, "_dsa_scratch_workspace", None)
                is not workspace
            ):
                peer._target_impl.bind_scratch_workspace(workspace)
            peer._dsa_scratch_workspace = workspace
            peer._owns_dsa_scratch_workspace = peer is owner
        assert workspace is not None
        return owner, workspace, peers

    def kv_cache_side_storage_memory_profile_key(
        self,
        forward_context: dict[str, Any],
    ) -> object:
        """Return the canonical owner of the model-wide DSA workspace."""
        return self._side_storage_peers(forward_context)[0]

    def prepare_kv_cache_side_storage_memory_profile(
        self,
        forward_context: dict[str, Any],
        device: torch.device,
    ) -> None:
        """Allocate the maximum fixed DSA scratch before KV cache planning."""
        _, workspace, peers = self._ensure_shared_scratch_workspace(forward_context)
        if workspace.memory_profiled:
            if not workspace.allocations_locked:
                raise RuntimeError(
                    "Step5 DSA scratch workspace is profiled but not locked."
                )
            return

        workspace.allocations_locked = False
        try:
            for peer in peers:
                block_size = peer._kv_cache_block_size
                if block_size is None:
                    raise RuntimeError(
                        "Step5 DSA scratch profiling ran before KV cache specs "
                        f"were created for {peer.layer_name!r}."
                    )
                target_impl = peer._target_impl
                config = Step5SparseSummaryCacheConfig(
                    # Fixed scratch sizing uses max_model_len. A single page
                    # is sufficient to supply the remaining layout metadata
                    # without allocating the page-lifetime sidecar itself.
                    num_pages=1,
                    page_size=int(block_size),
                    region_block_size=int(target_impl.sparse_region_block_size),
                    num_kv_heads=int(
                        getattr(
                            target_impl,
                            "summary_cache_num_proxy_kv_heads",
                            1,
                        )
                        or 1
                    ),
                    proxy_dim=int(getattr(peer._sparse_config, "proxy_dim", 0) or 0),
                )
                sum_cache = count_cache = None
                profiling_cache = Step5SparseSummaryCache(
                    config=config,
                    sum_cache=sum_cache,
                    count_cache=count_cache,
                    mean_cache=torch.empty(
                        config.sum_shape,
                        device=device,
                        dtype=torch.uint8,
                    ),
                )
                target_impl.bind_summary_cache(
                    profiling_cache,
                    initialize_runtime_state=False,
                )
            workspace.memory_profiled = True
            workspace.allocations_locked = True
        except Exception:
            workspace.allocations_locked = False
            raise

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Step5SparseSummaryCacheBackend

    def get_kv_cache_config(self, vllm_config: Any) -> None:
        # CSA is indexed by its owner's block table and must not form a group.
        return None

    def _summary_payload_bytes(self, block_size: int) -> int:
        """FP8 summary bytes for one owner KV page."""
        return step5_sparse_summary_cache_bytes_per_block(
            block_size=int(block_size),
            region_block_size=int(self._target_impl.sparse_region_block_size),
            proxy_dim=int(getattr(self._sparse_config, "proxy_dim", 0) or 0),
            num_kv_heads=int(
                getattr(self._target_impl, "summary_cache_num_proxy_kv_heads", 1) or 1
            ),
        )

    def _set_summary_cache_budget(self, block_size: int) -> int:
        self._kv_cache_block_size = block_size
        payload_size_bytes = self._summary_payload_bytes(block_size)
        storage_head_size = max(
            1, (int(payload_size_bytes) + block_size - 1) // block_size
        )
        backing_page_size_bytes = storage_head_size * block_size
        reverse_map_page_size_bytes = (
            Step5SparseSummaryCacheConfig.max_region_fragments_per_block(
                block_size=block_size,
                region_block_size=int(self._target_impl.sparse_region_block_size),
            )
            * torch.tensor([], dtype=torch.int32).element_size()
        )
        # The CSA region->slot ownership map would hold one int32 per region,
        # growing with the page count like the reverse map. This route keeps
        # ownership in its own paged state instead, so it charges nothing.
        ownership_map_page_size_bytes = 0
        self._backing_bytes_per_page = int(backing_page_size_bytes)
        self._reverse_map_bytes_per_page = int(reverse_map_page_size_bytes)
        self._ownership_map_bytes_per_page = int(ownership_map_page_size_bytes)
        self._budget_bytes_per_page = int(
            backing_page_size_bytes
            + reverse_map_page_size_bytes
            + ownership_map_page_size_bytes
        )
        if self._pd_enabled:
            # The raw tail is a fixed per-request slot pool, charged by
            # ``_fixed_runtime_state_budget`` rather than per KV page.
            proxy_dim = int(getattr(self._sparse_config, "proxy_dim", 0) or 0)
            if block_size % _CSA_REGION_TOKENS or proxy_dim != 256:
                raise ValueError("PD raw tail requires block_size % 8 == 0 and D=256")
        return self._budget_bytes_per_page

    def _fixed_runtime_state_budget(self, block_size: int) -> int:
        """Once-per-layer side storage, independent of the block count."""
        from .pd_paged_tail import raw_tail_bytes

        if not self._pd_tail_rows or not self._pd_raw_slots:
            return 0
        return int(self._pd_raw_slots) * raw_tail_bytes(self._pd_tail_rows)

    def _finalize_bound_side_storage(
        self,
        backing: torch.Tensor,
        *,
        num_scheduler_blocks: int | None = None,
        summary_dtype: torch.dtype | None = None,
    ) -> None:
        """Attach scheduler-to-kernel page mapping and request-owned PD state."""
        assert self._kv_cache_block_size is not None
        block_size = int(self._kv_cache_block_size)
        cache = self._target_impl._summary_cache
        if cache is None:
            raise RuntimeError("Step5 sparse summary cache side storage was not bound.")
        if num_scheduler_blocks is None:
            num_scheduler_blocks = int(backing.shape[0])
        blocks_per_scheduler_block = 1
        if int(num_scheduler_blocks) > 0 and (
            int(backing.shape[0]) % int(num_scheduler_blocks) == 0
        ):
            blocks_per_scheduler_block = max(
                1, int(backing.shape[0]) // int(num_scheduler_blocks)
            )
        cache.blocks_per_scheduler_block = blocks_per_scheduler_block
        cache.warmup_scheduler_block_reset()
        self._budget_only_cache = cache
        if self._pd_enabled:
            if self._pd_tail_rows:
                from .pd_paged_tail import raw_tail_bytes, raw_tail_views

                # One slab per request slot, not per KV page: the payload is
                # the open region's rows plus their position tags, and a slot
                # lease follows the request's block lease.
                self._pd_raw_slab = torch.zeros(
                    (int(self._pd_raw_slots), raw_tail_bytes(self._pd_tail_rows)),
                    dtype=torch.uint8,
                    device=backing.device,
                )
                self._pd_raw_tail, self._pd_raw_positions = raw_tail_views(
                    self._pd_raw_slab, self._pd_tail_rows
                )
                self._pd_raw_positions.fill_(-1)
            layer = getattr(cache, "_step5_csa_paged_layer", None)
            if layer is None:
                raise RuntimeError("PD requires an initialized request_slot CSA layer")
            layer.pd_raw_tail = self._pd_raw_tail
            layer.pd_raw_positions = self._pd_raw_positions
            layer.pd_capture_enabled = self._pd_capture_enabled
        log_summary_allocation = (
            logger.info_once if int(num_scheduler_blocks) > 64 else logger.debug
        )
        page_bytes = int(backing.shape[1])
        payload_bytes = self._summary_payload_bytes(block_size)
        fixed_runtime_bytes = self._fixed_runtime_state_budget(block_size)
        waste_bytes = page_bytes - int(payload_bytes)
        waste_ratio = waste_bytes / page_bytes if page_bytes else 0.0
        log_summary_allocation(
            "Bound Step5 sparse summary cache side storage: "
            "pages_per_layer=%d scheduler_blocks=%d "
            "blocks_per_scheduler_block=%d payload_bytes_per_page=%d "
            "page_bytes_per_page=%d reverse_map_bytes_per_page=%d "
            "csa_ownership_map_bytes_per_page=%d "
            "budget_bytes_per_page=%d fixed_runtime_bytes_per_layer=%d "
            "padding_waste_ratio=%.2f%% "
            "sample_layer_allocated=%s GiB summary_dtype=%s device=%s",
            int(backing.shape[0]),
            int(num_scheduler_blocks) if num_scheduler_blocks is not None else 0,
            blocks_per_scheduler_block,
            int(payload_bytes),
            page_bytes,
            int(self._reverse_map_bytes_per_page),
            int(self._ownership_map_bytes_per_page),
            self._budget_bytes_per_page,
            int(fixed_runtime_bytes),
            waste_ratio * 100.0,
            f"{backing.numel() * backing.element_size() / (1 << 30):.2f}",
            str(summary_dtype or torch.uint8).replace("torch.", ""),
            backing.device,
        )
        if self._pd_raw_tail is not None:
            from .pd_paged_tail import raw_tail_bytes

            log_summary_allocation(
                "Allocated Step5 PD raw tail slots: slots=%d rows=%d "
                "bytes_per_slot=%d sample_layer_allocated=%.3f GiB "
                "(fixed side-storage budget)",
                int(self._pd_raw_slots),
                int(self._pd_tail_rows),
                raw_tail_bytes(self._pd_tail_rows),
                self._pd_raw_slots * raw_tail_bytes(self._pd_tail_rows) / (1 << 30),
            )

    def bind_kv_cache_side_storage(
        self,
        forward_context: dict[str, Any],
        manager_block_size: int,
    ) -> None:
        if self._pd_registered:
            raise RuntimeError("Cannot reallocate registered Step5 PD sidecars")
        self._ensure_shared_scratch_workspace(forward_context)

        owner = forward_context[self._main_layer_name]
        key_cache, _ = self._target_impl._split_kv_cache(owner.kv_cache)
        num_pages, page_size = key_cache.shape[:2]
        if page_size % _CSA_REGION_TOKENS or manager_block_size % page_size:
            raise ValueError(
                "Step5 CSA requires whole regions and owner kernel blocks, got "
                f"kernel_size={page_size}, manager_size={manager_block_size}"
            )
        kernel_pages_per_block = manager_block_size // page_size
        if num_pages % kernel_pages_per_block:
            raise ValueError("Step5 CSA owner has a partial manager block")
        payload_bytes = self._summary_payload_bytes(page_size)
        if payload_bytes != page_size * 32:
            raise ValueError(
                "Step5 CSA requires one 256-byte summary per 8-token region"
            )

        self._set_summary_cache_budget(page_size)
        backing = torch.zeros(
            (num_pages, payload_bytes), device=key_cache.device, dtype=torch.uint8
        )
        self.kv_cache = backing
        self._finalize_bound_side_storage(
            backing, num_scheduler_blocks=num_pages // kernel_pages_per_block
        )
        if step5_envs.VLLM_METAX_DEBUG_SUMMARY_BIND:
            _step5_log_summary_bind(self, page_size, payload_bytes)

    def zero_kv_cache_side_storage(self, block_ids: torch.Tensor | list[int]) -> None:
        # Raw tails are request-slot keyed, not block keyed: the producer's slot
        # lease (and its position tags) outlives any block reset, so a recycled
        # page never invalidates a tail that a decoder may still read.
        budget_only_cache = self._budget_only_cache
        if budget_only_cache is None:
            return
        budget_only_cache.reset_scheduler_blocks(block_ids)

    def release_kv_cache_side_storage(
        self, block_ids: torch.Tensor | list[int]
    ) -> None:
        """Release completed request state while retaining prefix-cache payloads."""
        cache = self._budget_only_cache
        if cache is not None:
            cache.reset_scheduler_blocks(block_ids, clear_mean=False)

    def reset_kv_cache_side_storage_runtime_state(self) -> tuple[int, int]:
        """Clear startup dummy state through the generic side-storage hook."""
        cache = self._budget_only_cache
        if cache is None:
            return 0, 0
        cache.reset_runtime_state(reset_producer_scratch=True)
        if self._pd_raw_positions is not None:
            self._pd_raw_positions.fill_(-1)

        num_scratch_buffers = 0
        workspace = self._dsa_scratch_workspace
        if getattr(self, "_owns_dsa_scratch_workspace", False) and isinstance(
            workspace, Step5DSAScratchWorkspace
        ):
            num_scratch_buffers = workspace.reset_runtime_state()
        return 1, num_scratch_buffers

    def copy_kv_cache_side_storage(
        self,
        block_copies: Any,
        num_blocks: int,
    ) -> None:
        """Copy side-cache pages for scheduler copy-on-write operations.

        Prefix-cache and COW paths copy the owner KV pages after allocation.
        The summary sidecar is not part of ``GPUModelRunner.kv_caches`` and
        therefore needs the same block mapping explicitly.
        """
        if self._kv_cache.numel() == 0 or block_copies is None:
            return
        # The worker protocol currently supplies a list, but materializing
        # here keeps this layer safe for connector implementations that pass a
        # one-shot iterator.  The mapping is consumed once, for the payload
        # copy below: the request-keyed CSA state carries no shared slot
        # tables, so there is no runtime-state cloning alongside it.
        block_copies = list(block_copies)
        if not block_copies:
            return
        from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
        from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

        # The scheduler addresses logical blocks, while a side cache may hold
        # multiple physical rows per scheduler block (for example when the
        # owner attention backend expands a scheduler page into several
        # kernel pages).  Reset paths already expand these IDs through
        # ``blocks_per_scheduler_block``; COW must use the same mapping or it
        # would copy only the first physical row and leave the remaining rows
        # stale.
        budget_only_cache = self._budget_only_cache
        blocks_per_scheduler_block = max(
            1,
            int(
                getattr(
                    budget_only_cache,
                    "blocks_per_scheduler_block",
                    1,
                )
            ),
        )
        if blocks_per_scheduler_block > 1:
            expanded_block_copies = [
                KVCacheBlockCopy(
                    src_block_id=(
                        int(block_copy.src_block_id) * blocks_per_scheduler_block
                        + offset
                    ),
                    dst_block_id=(
                        int(block_copy.dst_block_id) * blocks_per_scheduler_block
                        + offset
                    ),
                )
                for block_copy in block_copies
                for offset in range(blocks_per_scheduler_block)
            ]
            block_copies = expanded_block_copies
            # ``_kv_cache`` is the physical side-cache backing.  Prefer its
            # actual row count over the scheduler count supplied by the
            # generic lifecycle hook once the mapping has been expanded.
            num_blocks = int(self._kv_cache.shape[0])

        # The PD raw tail is request-slot keyed, so scheduler block copies never
        # touch it; only the summary payload follows the owner's pages.
        copy_kv_cache_blocks_inplace(
            [self._kv_cache],
            num_blocks,
            block_copies,
        )

    def _bind_summary_cache(
        self,
        backing: torch.Tensor,
        *,
        summary_dtype: torch.dtype | None = None,
    ) -> None:
        block_size = self._kv_cache_block_size
        if block_size is None:
            raise RuntimeError(
                "Step5 sparse summary cache was bound before its KV spec was created."
            )
        if backing.dtype is not torch.uint8:
            raise RuntimeError(
                "Step5 sparse summary cache backing tensor must be uint8, "
                f"got {backing.dtype}."
            )
        if (
            backing.ndim != 2
            or any(int(size) <= 0 for size in backing.shape)
            or int(backing.stride(1)) != 1
            or int(backing.stride(0)) < int(backing.shape[1])
        ):
            raise RuntimeError(
                "Step5 sparse summary cache backing must have non-overlapping "
                "dense byte pages, "
                f"got stride={backing.stride()}."
            )
        proxy_dim = int(getattr(self._sparse_config, "proxy_dim", 0) or 0)
        num_proxy_kv_heads = int(
            getattr(self._target_impl, "summary_cache_num_proxy_kv_heads", 1) or 1
        )
        config = Step5SparseSummaryCacheConfig(
            num_pages=int(backing.shape[0]),
            page_size=int(block_size),
            region_block_size=int(self._target_impl.sparse_region_block_size),
            num_kv_heads=num_proxy_kv_heads,
            proxy_dim=proxy_dim,
        )
        summary_dtype = summary_dtype or torch.uint8
        expected_bytes = step5_sparse_summary_cache_bytes_per_block(
            block_size=config.page_size,
            region_block_size=config.region_block_size,
            proxy_dim=config.proxy_dim,
            num_kv_heads=config.num_kv_heads,
            sum_dtype=torch.uint8,
            count_dtype=torch.uint8,
        )
        if int(backing.shape[1]) < expected_bytes:
            raise RuntimeError(
                "Step5 sparse summary cache backing tensor shape mismatch: "
                f"expected at least bytes_per_page={expected_bytes}, "
                f"got shape={tuple(backing.shape)}."
            )
        sum_elems = (
            int(config.summaries_per_page)
            * int(config.num_kv_heads)
            * int(config.proxy_dim)
        )
        if int(backing.shape[1]) < sum_elems:
            raise RuntimeError(
                "Step5 sparse mean cache backing is too small: "
                f"need={sum_elems}, got={int(backing.shape[1])}"
            )
        mean_cache = backing[:, :sum_elems].view(config.sum_shape)
        from .step5_kernel.summary_layout import summary_write_view

        # Validate the native compressor's row-address contract at bind time.
        # A layer may be a nonzero-offset view into a shared page allocation.
        summary_write_view(mean_cache)
        # The paged fp8-MQA consumer reads the data half as a strided page view
        # and the per-fragment dequant scale as a separate [pages, fragments *
        # heads] tensor. Mean summaries are pre-normalised, so the scale is a
        # constant 1.0 buffer owned by the cache. The mean pages stay
        # contiguous: the CSA update kernels index them by flat physical
        # region id, and csa_paged._validate enforces that.
        mean_cache_scale: torch.Tensor | None = torch.ones(
            (
                int(config.num_pages),
                int(config.summaries_per_page) * int(config.num_kv_heads),
            ),
            dtype=torch.float32,
            device=backing.device,
        )
        sum_cache = count_cache = None
        summary_cache = Step5SparseSummaryCache(
            config=config,
            sum_cache=sum_cache,
            count_cache=count_cache,
            mean_cache=mean_cache,
            mean_cache_scale=mean_cache_scale,
        )
        self._target_impl.bind_summary_cache(summary_cache)
        self._bound_summary_config = config


def _step5_log_summary_bind(cache, block_size: int, payload_bytes: int) -> None:
    try:
        import logging

        log = logging.getLogger("vllm_metax.summary")
        impl = cache._target_impl
        region = int(impl.sparse_region_block_size)
        pages = (
            int(cache._kv_cache.shape[0]) if hasattr(cache._kv_cache, "shape") else -1
        )
        budget = getattr(cache, "_budget_bytes_per_page", None)
        log.warning(
            "SUMMARY BIND layer=%s block_size=%d payload=%d pages=%d region_block=%d "
            "regions_per_page=%d budget_bytes=%s coverage_tokens=%d",
            getattr(cache, "_main_layer_name", "?"),
            block_size,
            payload_bytes,
            pages,
            region,
            max(block_size // max(region, 1), 1),
            budget,
            pages * max(block_size // max(region, 1), 1) * region,
        )
    except Exception as exc:
        import logging

        logging.getLogger("vllm_metax.summary").warning(
            "SUMMARY BIND log failed: %r", exc
        )
