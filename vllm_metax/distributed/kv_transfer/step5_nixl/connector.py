# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5-only split-KV/summary handoff. The upstream NIXL connector is unchanged."""

from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlBaseConnector,
)
from vllm.forward_context import ForwardContext

from .metadata import NixlConnectorMetadata
from .pull_scheduler import NixlPullConnectorScheduler
from .pull_worker import NixlPullConnectorWorker

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


# This connector implements the paged-tail P/D contract.
OWNS_PAGED_TAIL_CONTRACT = True


class Step5NixlConnector(NixlBaseConnector):
    """Explicit MetaX Step5 connector; supports P pipeline parallelism, D PP=1."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return None

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # CSA and attention KV must agree on a single local prefix.
        return False

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        from . import is_step5_connector

        if not is_step5_connector(vllm_config):
            raise ValueError("Step5NixlConnector requires its explicit module path")
        model = vllm_config.model_config.hf_config
        text_config = getattr(model, "text_config", model)
        if getattr(text_config, "model_type", None) != "step5":
            raise ValueError("Step5NixlConnector only supports Step5")
        if (
            vllm_config.parallel_config.pipeline_parallel_size > 1
            and vllm_config.speculative_config is not None
        ):
            raise ValueError("Step5 PD does not support PP + MTP on the same engine")
        super().__init__(vllm_config, role, kv_cache_config)
        self.connector_scheduler: NixlPullConnectorScheduler | None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlPullConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = NixlPullConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)
        factories = set()
        context = self._vllm_config.compilation_config.static_forward_context
        for layer in context.values():
            hook = getattr(layer, "get_kv_cache_handoff_factory", None)
            if hook is not None:
                factory = hook()
                if factory is not None:
                    factories.add(factory)
        if len(factories) > 1:
            raise ValueError("Multiple incompatible KV state handoff providers")
        self._state_handoff = (
            next(iter(factories))(self._vllm_config, self.kv_cache_config)
            if factories
            else None
        )
        # The worker leases the consumer's raw-tail payload slots; the handoff
        # owns them and restores from them at the first resumed forward.
        self.connector_worker._state_handoff = self._state_handoff
        if (
            self._vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                "step5_dsa_paged_tail", False
            )
            and self._state_handoff is None
        ):
            raise RuntimeError("Step5 paged-tail transfer has no model state provider")

    def before_model_forward(
        self, requests, batch_indices, computed_tokens, *, all_batch_indices=None
    ) -> None:
        handoff = getattr(self, "_state_handoff", None)
        if handoff is not None:
            if handoff.producer:
                assert isinstance(self._connector_metadata, NixlConnectorMetadata)
                handoff.update_producer_slots(self._connector_metadata)
            handoff.before_forward(
                requests,
                batch_indices,
                computed_tokens,
                all_batch_indices=all_batch_indices,
            )

    def reset_model_request_state(self, req_ids) -> None:
        handoff = getattr(self, "_state_handoff", None)
        if handoff is not None:
            handoff.requests_reset(req_ids)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        results = self.get_transfer_results(finished_req_ids)
        return results.finished_sending, results.finished_recving

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        results = self.connector_worker.get_transfer_results()
        handoff = getattr(self, "_state_handoff", None)
        if handoff is not None:
            handoff.finished(
                results.finished_recving - results.failed_recving,
                finished_req_ids | results.failed_recving,
            )
        return results

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        config = self.connector_worker.vllm_config
        if (
            config.kv_transfer_config.kv_connector_extra_config.get(
                "step5_dsa_paged_tail", False
            )
            and config.kv_transfer_config.kv_role == "kv_producer"
        ):
            # Main KV and Step5 sidecars are written on the compute stream but
            # read by NIXL outside that stream. Every producer PP stage must
            # finish those writes before its response/lease can be published;
            # sampling on the final stage is not a fence for the other stages.
            # This also runs after the final MTP draft forward, when enabled.
            # reqs_in_batch only announces newly admitted requests, so it cannot
            # gate the fence for the final chunk of a long, already-running P.
            torch.cuda.current_stream().synchronize()
        if self.connector_worker.use_host_buffer and self.connector_worker.copy_blocks:
            self.connector_worker.save_kv_to_host(self._connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self.connector_worker, NixlPullConnectorWorker)
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        handoff = getattr(self, "_state_handoff", None)
        if handoff is not None:
            handoff.start_load(self._connector_metadata)
        self.connector_worker.start_load_kv(self._connector_metadata)
