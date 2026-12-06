# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# -----------------------------------------------------------------------------
# Note: Bind owner-indexed Step5 CSA storage after vLLM binds the attention
# cache, and mirror the scheduler's zero and copy operations on the sidecar.
#
# Affected versions: vLLM 0.33 (4ba787ec9959).
#
# Remove at: vLLM exposes owner-linked KV side-storage lifecycle hooks.
# -----------------------------------------------------------------------------

from functools import wraps

from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.utils import bind_kv_cache_to_layers as _bind_kv_cache_to_layers

from vllm_metax.patch.utils import patch
from vllm_metax.models.step5.kv_cache_config import (
    Step5KVCacheConfig,
    _step5_summary_budget,
)


@patch("vllm.v1.worker.utils", "bind_kv_cache_to_layers")
@wraps(_bind_kv_cache_to_layers)
def bind_kv_cache_to_layers(
    kv_caches, forward_context, num_attn_module=1, kv_cache_groups=None
):
    _bind_kv_cache_to_layers(
        kv_caches, forward_context, num_attn_module, kv_cache_groups
    )
    if not kv_cache_groups or not _step5_summary_budget(kv_cache_groups)[0]:
        return
    from vllm_metax.models.step5.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )

    for layer in forward_context.values():
        if not isinstance(layer, Step5SparseSummaryCacheLayer):
            continue
        if layer.main_layer_name not in kv_caches:
            continue
        owner_group = next(
            group
            for group in kv_cache_groups
            if layer.main_layer_name in group.layer_names
        )
        layer.bind_kv_cache_side_storage(
            forward_context, owner_group.kv_cache_spec.block_size
        )


def _update_summary_blocks(runner, scheduler_output):
    config = getattr(runner, "kv_cache_config", None)
    if not isinstance(config, Step5KVCacheConfig):
        return
    new_blocks = scheduler_output.new_block_ids_to_zero
    copies = scheduler_output.kv_cache_block_copies
    if not (new_blocks or copies):
        return
    from vllm_metax.models.step5.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )

    for layer in runner.compilation_config.static_forward_context.values():
        if isinstance(layer, Step5SparseSummaryCacheLayer):
            if new_blocks:
                layer.zero_kv_cache_side_storage(new_blocks)
            if copies:
                layer.copy_kv_cache_side_storage(copies, config.num_blocks)


_update_states = GPUModelRunner._update_states
_update_requests = GPUModelRunnerV2.update_requests


@patch("vllm.v1.worker.gpu_model_runner", "GPUModelRunner._update_states")
@wraps(_update_states)
def update_states(self, scheduler_output):
    result = _update_states(self, scheduler_output)
    _update_summary_blocks(self, scheduler_output)
    return result


@patch("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.update_requests")
@wraps(_update_requests)
def update_requests(self, scheduler_output):
    _update_requests(self, scheduler_output)
    _update_summary_blocks(self, scheduler_output)
