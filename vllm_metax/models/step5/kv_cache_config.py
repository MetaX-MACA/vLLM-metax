# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 CSA budget and P/D cache retention."""

from dataclasses import dataclass, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_metax.distributed.kv_transfer.contract import connector_owns_paged_tail
from vllm_metax.v1.core.kv_cache_config_builder import MacaKVCacheConfigBuilder


@dataclass(frozen=True, kw_only=True)
class Step5CSAOwnerSpec(FullAttentionSpec):
    """Full attention whose owner also allocates a private CSA summary."""

    @property
    def summary_page_bytes(self) -> int:
        # Each eight-token region has 256 FP8 values and one FP32 scale.
        return (self.block_size // 8) * (256 + 4)

    @classmethod
    def merge(cls, specs):
        assert all(type(spec) is cls for spec in specs)
        return super().merge(specs)


@dataclass
class Step5KVCacheConfig(KVCacheConfig):
    @property
    def needs_kv_cache_zeroing(self) -> bool:
        # Fresh owner block IDs also drive private-summary resets.
        return True


def _step5_summary_budget(kv_cache_groups: list[KVCacheGroupSpec]) -> tuple[bool, int]:
    has_owner = False
    bytes_per_block = 0
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            specs = spec.kv_cache_specs
            has_owner |= any(
                isinstance(layer, Step5CSAOwnerSpec) for layer in specs.values()
            )
            bytes_per_block += sum(
                specs[name].summary_page_bytes
                for name in group.layer_names
                if isinstance(specs[name], Step5CSAOwnerSpec)
            )
        elif isinstance(spec, Step5CSAOwnerSpec):
            has_owner = True
            bytes_per_block += len(group.layer_names) * spec.summary_page_bytes
    return has_owner, bytes_per_block


class Step5KVCacheConfigBuilder(MacaKVCacheConfigBuilder):
    def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        has_owner, sidecar_bytes = _step5_summary_budget(kv_cache_groups)
        if has_owner:
            return _pool_bytes_per_block(vllm_config, kv_cache_groups) + sidecar_bytes
        return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)

    def get_kv_cache_groups(
        self, vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
    ) -> list[KVCacheGroupSpec]:
        # The planner may run in a worker whose common specs are already
        # initialized, before it sees the engine's registry setup.
        register_cache_spec()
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
                for name, spec in kv_cache_spec.items():
                    if (
                        isinstance(spec, SlidingWindowSpec)
                        and spec.extra_retained_tokens < retention
                    ):
                        kv_cache_spec[name] = replace(
                            spec, extra_retained_tokens=retention
                        )
        # The uniform-spec shortcut calls merge on the first spec. Let the
        # CSA marker reject a mixed merge so per-layer ownership is retained.
        owner_specs = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, Step5CSAOwnerSpec)
        }
        if owner_specs and all(
            type(spec) in (FullAttentionSpec, Step5CSAOwnerSpec)
            for spec in kv_cache_spec.values()
        ):
            kv_cache_spec = {**owner_specs, **kv_cache_spec}
        return super().get_kv_cache_groups(vllm_config, kv_cache_spec)

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheConfig:
        config = super().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
        if _step5_summary_budget(kv_cache_groups)[0]:
            return Step5KVCacheConfig(
                **{field.name: getattr(config, field.name) for field in fields(config)}
            )
        return config


def register_cache_spec() -> None:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    # Register the built-ins first so this custom spec does not short-circuit
    # the upstream registry's lazy initialization in a fresh worker.
    KVCacheSpecRegistry._ensure_registered()
    KVCacheSpecRegistry.register(
        Step5CSAOwnerSpec,
        FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
