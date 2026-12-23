# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# -----------------------------------------------------------------------------
# Note: Bind owner-indexed Step5 CSA storage after vLLM binds the attention
# cache, and mirror the scheduler's zero and copy operations on the sidecar.
#
# Affected versions: vLLM 0.35 (4cc0dd4cb95e).
#
# Remove at: vLLM exposes owner-linked KV side-storage lifecycle hooks.
# -----------------------------------------------------------------------------

from functools import wraps

import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
from vllm.v1.worker.gpu.attn_utils import bind_kv_caches as _bind_kv_caches

from vllm_metax.patch.utils import patch
from vllm_metax.models.step5 import is_step5_model
from vllm_metax.models.step5.kv_cache_config import Step5CSAOwnerSpec


@patch("vllm.v1.worker.gpu.attn_utils", "bind_kv_caches")
@wraps(_bind_kv_caches)
def bind_kv_caches(
    kv_caches, forward_context, kv_cache_config, vllm_config, attn_groups=()
):
    result = _bind_kv_caches(
        kv_caches, forward_context, kv_cache_config, vllm_config, attn_groups
    )
    if not is_step5_model(vllm_config):
        return result
    from vllm_metax.models.step5.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )

    block_sizes = {
        name: group.block_size
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if isinstance(spec, Step5CSAOwnerSpec)
    }
    for layer in forward_context.values():
        if isinstance(layer, Step5SparseSummaryCacheLayer):
            owner = layer.main_layer_name
            if owner in result:
                if owner not in block_sizes:
                    raise RuntimeError(
                        f"Step5 CSA summary cache owner {owner!r} has no "
                        "Step5CSAOwnerSpec in the KV cache groups; the "
                        "attention layer did not expose its CSA owner geometry."
                    )
                layer.bind_kv_cache_side_storage(forward_context, block_sizes[owner])
    return result


def _update_summary_blocks(runner, scheduler_output):
    config = getattr(runner, "kv_cache_config", None)
    if config is None or not is_step5_model(runner.vllm_config):
        return
    new_blocks = scheduler_output.new_block_ids_to_zero
    copies = scheduler_output.kv_cache_block_copies
    has_new = (
        new_blocks.numel() > 0
        if isinstance(new_blocks, torch.Tensor)
        else bool(new_blocks)
    )
    if not (has_new or copies):
        return
    if not has_new:
        new_blocks = None
    from vllm_metax.models.step5.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )

    layers = [
        layer
        for layer in runner.compilation_config.static_forward_context.values()
        if isinstance(layer, Step5SparseSummaryCacheLayer)
    ]
    if not layers:
        return

    # Each summary layer resets the same blocks on this runner device.
    if new_blocks is not None and not isinstance(new_blocks, torch.Tensor):
        new_blocks = async_tensor_h2d(list(new_blocks), runner.device, torch.long)

    # A copy step must preserve each owner's reset-before-copy ordering.
    if new_blocks is not None and not copies:
        from vllm_metax.models.step5.step5_kernel.csa_maintenance import (
            try_batch_mean_reset,
        )

        if try_batch_mean_reset(runner, layers, new_blocks):
            return

    for layer in layers:
        if new_blocks is not None:
            layer.zero_kv_cache_side_storage(new_blocks)
        if copies:
            layer.copy_kv_cache_side_storage(copies, config.num_blocks)


_update_requests = GPUModelRunnerV2.update_requests


@patch("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.update_requests")
@wraps(_update_requests)
def update_requests(self, scheduler_output):
    _update_requests(self, scheduler_output)
    _update_summary_blocks(self, scheduler_output)
