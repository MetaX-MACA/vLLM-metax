# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Synthetic Step5 prefixes for decode benchmarking, never for accuracy/PD tests."""

from __future__ import annotations

import math

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorMetadata,
    DecodeBenchConnectorScheduler,
)
from vllm.logger import init_logger

from .pd_paged_tail import uses_step_mtp

logger = init_logger(__name__)

CONNECTOR = "Step5DecodeBenchConnector"
MODULE = "vllm_metax.models.step5.fake_prefill"


def enabled(config) -> bool:
    transfer = config.kv_transfer_config
    return transfer is not None and transfer.kv_connector == CONNECTOR


def validate_config(config) -> None:
    transfer = config.kv_transfer_config
    spec = config.speculative_config
    if spec is not None and (
        not uses_step_mtp(spec)
        or not 1 <= spec.num_speculative_tokens <= 3
        or spec.uses_dynamic_speculative_decoding()
        or (
            config.scheduler_config.async_scheduling
            and getattr(spec, "disable_padded_drafter_batch", False)
        )
    ):
        raise ValueError(
            "Step5 fake MTP requires fixed Step MTP K=1..3, paged CSA "
            "and padded drafter batches for async scheduling"
        )
    if (
        not enabled(config)
        or transfer.kv_connector_module_path != MODULE
        or transfer.kv_connector_extra_config.get("benchmark_only") is not True
        or transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
        or transfer.kv_role != "kv_consumer"
        or transfer.kv_buffer_device != "cuda"
        or transfer.enable_permute_local_kv
        or config.parallel_config.pipeline_parallel_size != 1
        or config.parallel_config.decode_context_parallel_size != 1
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.cache_config.enable_prefix_caching
    ):
        raise ValueError(
            "Step5 fake prefill requires its external benchmark-only connector, "
            "kv_consumer/CUDA, PP=DCP=PCP=1, request-slot CSA, "
            "no prefix cache/local KV permutation/real PD sidecars"
        )


class _Scheduler(DecodeBenchConnectorScheduler):
    def __init__(self, config, kv_cache_config):
        super().__init__(config, kv_cache_config)
        # Rebuild MTP's local token/hidden-state history with real prompt rows.
        self.replay = 8 if config.speculative_config is not None else 1

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if num_computed_tokens:
            return 0, False
        # A preempted request with zero computed tokens gets a fresh fake prefix.
        return max(0, request.num_tokens - self.replay), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            # An async scheduler can enqueue another batch before the worker
            # consumes this metadata. Own the page lists, not mutable allocator
            # lists that may grow or be replaced on preemption/resume.
            self._pending_fills[request.request_id] = (
                tuple(list(group) for group in blocks.get_block_ids()),
                num_external_tokens,
            )


class Step5DecodeBenchConnector(DecodeBenchConnector):
    """Fill local KV pages and build CSA state outside model graph replay.

    The benchmark supports BLNHC with DSA block-local K/V planes because it
    generates the prefix in local storage. Real KV transfer with those planes
    remains unsupported.

    Prefix payloads are independent random tensors, not model-derived states.
    MTP acceptance and MoE routing therefore represent this synthetic workload.
    """

    def __init__(self, vllm_config, role, kv_cache_config):
        from .pd_paged_tail import validate_config as validate_step5

        validate_step5(vllm_config)
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = _Scheduler(vllm_config, kv_cache_config)
        self._config = vllm_config
        self._groups = kv_cache_config.kv_cache_groups
        self._caches = {}
        self._providers = {}
        self._pending = {}
        from .pd_transfer import CSABatchStateTracker

        self._csa_batch = CSABatchStateTracker()
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._seed = int(extra.get("seed", 42))
        self._std = float(extra.get("fill_std", 0.1))
        if not math.isfinite(self._std) or not 0 < self._std <= 1:
            raise ValueError("Step5 fake fill_std must be finite and in (0, 1]")
        self._generator = None
        logger.warning_once(
            "Step5 FAKE PREFILL: synthetic KV/DSA state, no transfer, no accuracy "
            "guarantee; exclude initialization/first-token time from decode TPS."
        )

    def register_kv_caches(self, kv_caches):
        self._caches = kv_caches
        context = self._config.compilation_config.static_forward_context
        for group_id, group in enumerate(self._groups):
            for name in group.layer_names:
                cache = kv_caches[name]
                if (
                    not isinstance(cache, torch.Tensor)
                    or not (
                        cache.ndim == 4 or (cache.ndim == 5 and cache.shape[0] == 2)
                    )
                    or cache.shape[2] != group.block_size
                    or cache.dtype
                    not in (
                        torch.bfloat16,
                        torch.float16,
                        torch.uint8,
                        torch.float8_e4m3fn,
                    )
                ):
                    raise ValueError(
                        "Fake Step5 requires BF16/FP16/FP8 KV "
                        f"[pages, H, B, 2D] or [2, pages, B, H, D]: {name}"
                    )
        for provider in context.values():
            if not callable(getattr(provider, "get_pd_transfer_binding", None)):
                continue
            owner = provider.main_layer_name
            groups = [i for i, g in enumerate(self._groups) if owner in g.layer_names]
            if len(groups) != 1 or owner in self._providers:
                raise ValueError("Fake DSA owner must identify one unique KV group")
            self._providers[owner] = (provider, groups[0])
        if not self._providers:
            raise RuntimeError("Fake prefill found no Step5 DSA providers")
        device = next(iter(kv_caches.values())).device
        self._generator = torch.Generator(device=device).manual_seed(self._seed)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, DecodeBenchConnectorMetadata):
            raise TypeError("Unexpected fake prefill metadata")
        self._pending.update(metadata.reqs_to_fill)

    def _fill_pages(self, tensor, ids, *, axis):
        # Bound temporary memory even for 64K+ prefixes. Do not touch null page 0.
        capacity = tensor.shape[axis]
        if any(i < 0 or i >= capacity for i in ids):
            raise ValueError("Fake prefix contains an out-of-range page")
        ids = list(dict.fromkeys(i for i in ids if i != 0))
        for start in range(0, len(ids), 64):
            chunk = ids[start : start + 64]
            index = torch.tensor(chunk, dtype=torch.long, device=tensor.device)
            shape = list(tensor.shape)
            shape[axis] = len(chunk)
            values = torch.randn(
                shape,
                device=tensor.device,
                dtype=torch.float32,
                generator=self._generator,
            ).mul_(self._std)
            if tensor.dtype == torch.uint8:
                # FP8 KV and summary backing hold encoded FP8, not uint8 values.
                values = values.to(torch.float8_e4m3fn).view(torch.uint8)
            else:
                values = values.to(tensor.dtype)
            tensor.index_copy_(axis, index, values)

    @torch.inference_mode()
    def before_model_forward(
        self, requests, batch_indices, computed_tokens, *, all_batch_indices=None
    ):
        self._csa_batch.remap(
            (provider for provider, _ in self._providers.values()),
            batch_indices if all_batch_indices is None else all_batch_indices,
        )
        # The runner calls this after update_requests for THIS scheduled batch,
        # on the model compute stream and outside graph replay. CPU positions
        # are exact for the initial prompt replay (no prior draft acceptance).
        # Later async MTP steps use GPU-corrected positions/seq_lens in CSA;
        # they have no pending fill and must not consume this CPU upper bound.
        # Previous graph reads, page retirement, this restore and the next graph
        # are stream-ordered. Do not add a device-wide synchronization here.
        # Drop deferred fills for requests removed by finish/cancel/preemption.
        for req_id in tuple(self._pending):
            if req_id not in requests:
                del self._pending[req_id]
        for req_id, rank in batch_indices.items():
            item = self._pending.get(req_id)
            if item is None:
                continue
            if (
                self._config.scheduler_config.async_scheduling
                and self._config.speculative_config is not None
                and getattr(requests[req_id], "prev_num_draft_len", 0)
            ):
                raise RuntimeError(
                    "Fake MTP prefix must be initialized in the prompt replay "
                    "before any draft acceptance correction"
                )
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Fake state initialization cannot run in a CUDA graph"
                )
            blocks, n = item
            if int(computed_tokens[rank]) != n:
                raise RuntimeError("Fake prefix and scheduled query positions disagree")
            self._initialize(blocks, n, rank)
            del self._pending[req_id]
            logger.info(
                "Step5 fake prefix ready: tokens=%d replay=%d",
                n,
                8 if self._config.speculative_config is not None else 1,
            )

    def _initialize(self, blocks, n, rank):
        from .pd_transfer import (
            STATE_VERSION,
            Step5DSATransferSnapshot,
            restore_dsa_request,
        )

        if len(blocks) != len(self._groups):
            raise ValueError("Fake prefix KV group count mismatch")
        for group_id, group in enumerate(self._groups):
            count = math.ceil(n / group.block_size)
            ids = blocks[group_id][:count]
            if len(ids) != count:
                raise ValueError("Fake prefix block table is too short")
            for name in group.layer_names:
                cache = self._caches[name]
                self._fill_pages(cache, ids, axis=0 if cache.ndim == 4 else 1)

        bindings, snapshots, tables = {}, {}, {}
        for owner, (provider, group_id) in self._providers.items():
            ids = blocks[group_id]
            provider.release_kv_cache_side_storage(ids)
            binding = provider.get_pd_transfer_binding(for_restore=True)
            count = math.ceil(n / binding.block_size)
            if any(i <= 0 for i in ids[:count]):
                raise ValueError("Fake DSA history must retain all prefix pages")
            self._fill_pages(
                provider._budget_only_cache.mean_cache, ids[:count], axis=0
            )
            pending_k = torch.zeros_like(binding.layer.pending_k[0])
            pending_z = torch.zeros_like(binding.layer.pending_z[0])
            rows = n % 8
            if rows:
                pending_k[0, :rows].normal_(std=self._std, generator=self._generator)
                pending_z[0, :rows].normal_(std=self._std, generator=self._generator)
            bindings[owner] = binding
            tables[owner] = ids
            snapshots[owner] = Step5DSATransferSnapshot(
                version=STATE_VERSION,
                owner=owner,
                computed_tokens=n,
                block_size=binding.block_size,
                region_size=8,
                proxy_dim=binding.state.proxy_dim,
                window_logical_regions=((n - 1) // 8 if rows else -1, -1),
                home_logical_region=(n - 1) // 8,
                current_window=0,
                last_start=n - 1,
                summary_pages=binding.summary_pages.new_empty(
                    (0, binding.summary_pages.shape[1])
                ),
                pending_k=pending_k,
                pending_z=pending_z,
                summary_mode="registered_pages",
            )
        restore_dsa_request(
            bindings,
            snapshots,
            block_ids=tables,
            request_slot=rank,
            registered_summaries_received=True,
        )

    def get_finished(self, finished_req_ids):
        for req_id in finished_req_ids:
            self._pending.pop(req_id, None)
        # The pre-forward batch tracker clears retired request slots. Never
        # clear old request pages here after another forward may have reused them.
        return None, None

    def reset_model_request_state(self, req_ids):
        self._csa_batch.forget(req_ids)
        # Called by the runner before finished/preempted request pages are reused.
        for req_id in req_ids:
            self._pending.pop(req_id, None)
