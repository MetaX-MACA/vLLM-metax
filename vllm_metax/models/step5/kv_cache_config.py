# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 CSA budget and P/D cache retention."""

from dataclasses import dataclass, replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
)

from vllm_metax.distributed.kv_transfer.contract import connector_owns_paged_tail
from vllm_metax.v1.core.kv_cache_config_builder import MacaKVCacheConfigBuilder


@dataclass(frozen=True, kw_only=True)
class Step5CSAOwnerSpec(AttentionSpec):
    """Full attention whose owner also allocates a private CSA summary."""

    @property
    def summary_page_bytes(self) -> int:
        # Each eight-token region has 256 FP8 values and one FP32 scale.
        return (self.block_size // 8) * (256 + 4)


def _step5_summary_budget(kv_cache_groups: list[KVCacheGroup]) -> int:
    return sum(
        spec.summary_page_bytes
        for group in kv_cache_groups
        if not group.host_resident
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, Step5CSAOwnerSpec)
    )


class Step5FullAttentionManager(FullAttentionManager):
    """Leave one whole page to rebuild request-owned CSA rows on local hits."""

    supports_fine_grained_hash_lookup = False

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        block_size,
        manager_config,
        alignment_tokens,
        dcp_world_size=1,
        num_request_tokens=None,
    ):
        if num_request_tokens is None:
            num_request_tokens = max_length + 1
        limit = max(0, num_request_tokens - block_size * dcp_world_size)
        return super().find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=min(max_length, limit),
            kv_cache_group_ids=kv_cache_group_ids,
            block_pool=block_pool,
            block_size=block_size,
            manager_config=manager_config,
            alignment_tokens=alignment_tokens,
            dcp_world_size=dcp_world_size,
            num_request_tokens=num_request_tokens,
        )


def _needs_local_recompute(vllm_config: VllmConfig) -> bool:
    from .common.config import checkpoint_has_step5_sparse_config

    if not vllm_config.cache_config.enable_prefix_caching:
        return False
    if not checkpoint_has_step5_sparse_config(vllm_config.model_config.hf_config):
        return False
    if vllm_config.kv_transfer_config is None:
        return True

    from .fake_prefill import enabled as fake_prefill_enabled
    from .pd_paged_tail import enabled as tail_enabled, producer_prefix_cache_enabled

    if fake_prefill_enabled(vllm_config):
        return False
    return not tail_enabled(vllm_config) or producer_prefix_cache_enabled(vllm_config)


class Step5KVCacheConfigBuilder(MacaKVCacheConfigBuilder):
    def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        sidecar_bytes = _step5_summary_budget(kv_cache_groups)
        if sidecar_bytes:
            return _pool_bytes_per_block(vllm_config, kv_cache_groups) + sidecar_bytes
        return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)

    def get_kv_cache_groups(
        self, vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
    ) -> list[KVCacheGroup]:
        transfer = vllm_config.kv_transfer_config
        if (
            transfer is not None
            and transfer.kv_role == "kv_producer"
            and transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
            and connector_owns_paged_tail(vllm_config)
        ):
            from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
                step5_local_mtp_enabled,
                step5_mtp_contract,
                step5_region_replay_enabled,
            )

            _, replay = step5_mtp_contract(vllm_config)
            local_mtp = step5_local_mtp_enabled(vllm_config)
            if local_mtp:
                replay = 8
            if step5_region_replay_enabled(vllm_config):
                replay = (replay or 1) + 7
            extra = replay + (2 if local_mtp else 0)
            if extra:
                # The planner already included the vLLM MTP lookahead.
                retention = max(0, vllm_config.num_prefill_lookahead_tokens - 1) + extra
                layer_configs = layer_configs.copy()
                for name, layer in layer_configs.items():
                    manager = layer.manager_config
                    params = manager.params
                    if (
                        isinstance(params, SlidingWindowManager.Params)
                        and params.extra_retained_tokens < retention
                    ):
                        layer_configs[name] = replace(
                            layer,
                            manager_config=manager.replace_params(
                                extra_retained_tokens=retention
                            ),
                        )
        groups = super().get_kv_cache_groups(vllm_config, layer_configs)
        if _needs_local_recompute(vllm_config):
            # Apply after the planner promotes any SWA layers to full attention.
            for group in groups:
                if group.manager_cls is FullAttentionManager:
                    group.manager_config = Step5FullAttentionManager.config()
        return groups

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        config = super().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
        if _step5_summary_budget(kv_cache_groups):
            config.needs_kv_cache_zeroing = True
        return config
