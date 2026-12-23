# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 DSA attention layer for vLLM 0.35."""

from __future__ import annotations

from dataclasses import replace

from typing_extensions import override

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig


class Step5DSAAttention(Attention):
    """Expose the Step5 CSA owner geometry through the layer cache config.

    vLLM 0.35's full-attention config builder does not call the backend's
    ``customize_spec`` hook. Promote the resolved full-attention spec here so
    the Step5 cache builder charges the CSA summary sidecar to this owner.
    """

    @override
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        config = super().get_kv_cache_config(vllm_config)
        if (
            config is None
            or self.sliding_window is not None
            or type(config.spec) is not AttentionSpec
        ):
            return config
        owner_spec = self.attn_backend.customize_spec(config.spec)
        if owner_spec.block_size % 8:
            raise ValueError(
                "Step5 CSA owner requires a block size aligned to eight-token "
                f"regions, got {owner_spec.block_size}."
            )
        return replace(config, spec=owner_spec)
