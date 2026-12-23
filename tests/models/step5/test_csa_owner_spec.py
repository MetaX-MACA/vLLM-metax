# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Verify Step5 DSA owner geometry reaches the v0.35 KV cache planning path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_metax.models.step5.kv_cache_config import (
    Step5CSAOwnerSpec,
    Step5KVCacheConfigBuilder,
    _step5_summary_budget,
)
from vllm_metax.models.step5.metax.attention import Step5DSAAttention
from vllm_metax.models.step5.metax.sparse_attention import Step5DSAAttentionBackend
from vllm_metax.models.step5.sparse_summary_cache import Step5SparseSummaryCacheLayer
from vllm_metax.patch.models import step5_summary_cache as hooks


OWNER_NAME = "model.layers.0.self_attn.attn"


def _dsa_attention() -> Step5DSAAttention:
    attention = Step5DSAAttention.__new__(Step5DSAAttention)
    torch.nn.Module.__init__(attention)
    attention.sliding_window = None
    attention.attn_type = AttentionType.DECODER
    attention.attn_backend = Step5DSAAttentionBackend
    attention.num_kv_heads = 1
    attention.head_size = 192
    attention.head_size_v = 192
    attention.kv_cache_dtype = "auto"
    attention.kv_cache_torch_dtype = torch.bfloat16
    attention.layer_name = OWNER_NAME
    return attention


def _vllm_config() -> VllmConfig:
    config = VllmConfig(
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False)
    )
    config.model_config = SimpleNamespace(
        architectures=["Step5ForCausalLM"],
        supports_kv_cache_grouping=False,
    )
    return config


def _summary_layer() -> Step5SparseSummaryCacheLayer:
    layer = Step5SparseSummaryCacheLayer.__new__(Step5SparseSummaryCacheLayer)
    torch.nn.Module.__init__(layer)
    layer._main_layer_name = OWNER_NAME
    return layer


def test_dsa_attention_emits_csa_owner_spec():
    config = _vllm_config()
    owner_config = _dsa_attention().get_kv_cache_config(config)

    assert owner_config is not None
    assert isinstance(owner_config.spec, Step5CSAOwnerSpec)
    assert owner_config.spec.block_size == 16
    assert owner_config.manager_cls is FullAttentionManager


def test_dsa_owner_spec_reaches_builder_budget():
    config = _vllm_config()
    owner_config = _dsa_attention().get_kv_cache_config(config)
    assert owner_config is not None
    resolve_kv_cache_layout(config, [["LBNHC"]], [owner_config])

    builder = Step5KVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, {OWNER_NAME: owner_config})

    assert len(groups) == 1
    assert groups[0].block_size == 16
    assert isinstance(groups[0].kv_cache_specs[OWNER_NAME], Step5CSAOwnerSpec)
    assert _step5_summary_budget(groups) == owner_config.spec.summary_page_bytes
    assert builder._get_pool_bytes_per_block(config, groups) == (
        _pool_bytes_per_block(config, groups) + owner_config.spec.summary_page_bytes
    )

    planned = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=17)
    assert planned.needs_kv_cache_zeroing


def test_summary_bind_accepts_real_owner_spec(monkeypatch):
    config = _vllm_config()
    owner_config = _dsa_attention().get_kv_cache_config(config)
    assert owner_config is not None
    resolve_kv_cache_layout(config, [["LBNHC"]], [owner_config])
    groups = Step5KVCacheConfigBuilder().get_kv_cache_groups(
        config, {OWNER_NAME: owner_config}
    )

    layer = _summary_layer()
    owner = SimpleNamespace(kv_cache=None)
    forward_context = {OWNER_NAME: owner, "summary": layer}
    pages = {OWNER_NAME: torch.zeros(4, 1, 16, 384, dtype=torch.uint8)}
    monkeypatch.setattr(hooks, "_bind_kv_caches", lambda caches, *args: caches)
    bound = Mock()
    monkeypatch.setattr(layer, "bind_kv_cache_side_storage", bound)

    result = hooks.bind_kv_caches(
        pages,
        forward_context,
        SimpleNamespace(kv_cache_groups=groups),
        config,
    )

    assert result is pages
    bound.assert_called_once_with(forward_context, 16)


def test_summary_bind_reports_missing_owner_spec(monkeypatch):
    config = _vllm_config()
    layer = _summary_layer()
    owner = SimpleNamespace(kv_cache=None)
    forward_context = {OWNER_NAME: owner, "summary": layer}
    pages = {OWNER_NAME: torch.zeros(1, dtype=torch.uint8)}
    group = SimpleNamespace(
        block_size=16,
        kv_cache_specs={
            OWNER_NAME: AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=192,
                dtype=torch.bfloat16,
            )
        },
    )
    monkeypatch.setattr(hooks, "_bind_kv_caches", lambda caches, *args: caches)

    with pytest.raises(RuntimeError, match="has no Step5CSAOwnerSpec"):
        hooks.bind_kv_caches(
            pages,
            forward_context,
            SimpleNamespace(kv_cache_groups=[group]),
            config,
        )
