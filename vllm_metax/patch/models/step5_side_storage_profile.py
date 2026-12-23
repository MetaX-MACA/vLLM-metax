# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Profile fixed Step5 DSA scratch before sizing the KV pool.
#
# Affected versions: vLLM 0.35.0 (4cc0dd4cb95e).
#
# Remove at: the runner accounts for private scratch during profiling.
# -----------------------------------------------------------------------------

from __future__ import annotations

import contextlib
import functools
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.v1.worker import gpu_worker

from vllm_metax.models.step5 import envs as step5_envs, is_step5_model
from vllm_metax.patch.utils import patch

logger = init_logger(__name__)


def _set_block_size(
    layer: Any, forward_context: dict[str, Any], block_size: int
) -> None:
    """Fill ``_kv_cache_block_size`` early; 0.33 only sets it at bind time."""
    if block_size <= 0:
        return
    peers_fn = getattr(layer, "_side_storage_peers", None)
    peers = peers_fn(forward_context) if callable(peers_fn) else (layer,)
    for peer in peers:
        if getattr(peer, "_kv_cache_block_size", None) is None:
            peer._kv_cache_block_size = int(block_size)


def prepare_side_storage_for_memory_profiling(
    forward_context: dict[str, Any],
    device: torch.device,
    block_size: int = 0,
) -> int:
    """Run every layer's side-storage profile preparation exactly once.

    Mirrors 0.27's ``prepare_kv_cache_side_storage_for_memory_profiling``: layers
    that share one workspace must be prepared through a single owner.
    """
    seen_layers: set[int] = set()
    seen_owners: set[int] = set()
    prepared = 0
    for layer in list(forward_context.values()):
        if id(layer) in seen_layers:
            continue
        seen_layers.add(id(layer))
        key_fn = getattr(layer, "kv_cache_side_storage_memory_profile_key", None)
        prepare_fn = getattr(
            layer, "prepare_kv_cache_side_storage_memory_profile", None
        )
        if not callable(key_fn) or not callable(prepare_fn):
            continue
        owner = key_fn(forward_context)
        if id(owner) in seen_owners:
            continue
        seen_owners.add(id(owner))
        _set_block_size(owner, forward_context, block_size)
        prepare_fn(forward_context, device)
        prepared += 1
    return prepared


_original_determine_available_memory = gpu_worker.Worker.determine_available_memory


@patch("vllm.v1.worker.gpu_worker", "Worker.determine_available_memory")
@functools.wraps(_original_determine_available_memory)
def determine_available_memory(self, *args: Any, **kwargs: Any) -> Any:
    if (
        not is_step5_model(self.vllm_config)
        or not step5_envs.VLLM_METAX_STEP5_SIDE_STORAGE_PROFILE
    ):
        return _original_determine_available_memory(self, *args, **kwargs)

    runner = getattr(self, "model_runner", None)
    config = getattr(self, "vllm_config", None)
    if runner is None or config is None:
        return _original_determine_available_memory(self, *args, **kwargs)

    compilation_config = getattr(config, "compilation_config", None)
    forward_context = getattr(compilation_config, "static_forward_context", None) or {}
    cache_config = getattr(config, "cache_config", None)
    block_size = int(getattr(cache_config, "block_size", 0) or 0)
    device = getattr(self, "device", None) or torch.device("cuda")
    profile_run = runner.profile_run
    state = {"prepared": False}

    def profile_run_with_side_storage(*run_args: Any, **run_kwargs: Any) -> Any:
        if not state["prepared"]:
            state["prepared"] = True
            try:
                count = prepare_side_storage_for_memory_profiling(
                    forward_context, device, block_size
                )
                if count:
                    logger.info(
                        "Step5 side storage reserved before KV profiling "
                        "(%d owner(s), block_size=%d)",
                        count,
                        block_size,
                    )
            except Exception as exc:  # keep startup alive, but say so loudly
                logger.warning(
                    "Step5 side-storage profiling reservation failed: %s", exc
                )
        return profile_run(*run_args, **run_kwargs)

    runner.profile_run = profile_run_with_side_storage
    try:
        return _original_determine_available_memory(self, *args, **kwargs)
    finally:
        with contextlib.suppress(Exception):  # instance may be torn down
            runner.profile_run = profile_run
