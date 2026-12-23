# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Exercise Step5 side storage without a GPU or a distributed group."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

from vllm_metax.models.step5.sparse_summary_cache import (
    Step5SparseSummaryCache,
    Step5SparseSummaryCacheConfig,
    Step5SparseSummaryCacheLayer,
)
from vllm_metax.patch.models import step5_summary_cache as hooks


def _layer():
    obj = Step5SparseSummaryCacheLayer.__new__(Step5SparseSummaryCacheLayer)
    torch.nn.Module.__init__(obj)
    obj._main_layer_name = "attention"
    return obj


@pytest.mark.parametrize(
    "arch", ["Step5ForConditionalGeneration", "Step5ForCausalLM", "Other"]
)
def test_summary_bind_after_owner(monkeypatch, arch):
    layer = _layer()
    owner = SimpleNamespace(kv_cache=None)
    context = {"attention": owner, "summary": layer}
    config = SimpleNamespace(model_config=SimpleNamespace(architectures=[arch]))
    spec = Mock(spec=hooks.Step5CSAOwnerSpec)
    group = SimpleNamespace(block_size=128, kv_cache_specs={"attention": spec})
    plan = SimpleNamespace(kv_cache_groups=[group])
    pages = {"attention": torch.zeros(4, 1, 64, 384, dtype=torch.uint8)}

    def upstream(caches, ctx, *args):
        ctx["attention"].kv_cache = caches["attention"]
        return caches

    def bind(ctx, size):
        assert ctx["attention"].kv_cache is pages["attention"]
        assert size == 128

    monkeypatch.setattr(hooks, "_bind_kv_caches", upstream)
    called = Mock(side_effect=bind)
    monkeypatch.setattr(layer, "bind_kv_cache_side_storage", called)
    assert hooks.bind_kv_caches(pages, context, plan, config) is pages
    assert called.call_count == int(arch != "Other")


@pytest.mark.parametrize("ratio", [1, 2, 4])
@pytest.mark.parametrize("tensor_ids", [False, True])
def test_summary_zero_copy_and_release(ratio, tensor_ids):
    layer = _layer()
    cfg = Step5SparseSummaryCacheConfig(
        num_pages=5 * ratio,
        page_size=64,
        region_block_size=8,
        num_kv_heads=1,
        proxy_dim=256,
    )
    payload = torch.arange(1, cfg.num_pages + 1, dtype=torch.uint8)
    layer._kv_cache = payload[:, None].repeat(1, 2048)
    layer._budget_only_cache = Step5SparseSummaryCache(
        config=cfg,
        mean_cache=layer._kv_cache.view(cfg.sum_shape),
        blocks_per_scheduler_block=ratio,
    )
    layer._pd_raw_positions = torch.arange(16).reshape(2, 8)
    tags = layer._pd_raw_positions.clone()
    context = {"summary": layer}
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["Step5ForConditionalGeneration"]
            )
        ),
        compilation_config=SimpleNamespace(static_forward_context=context),
        kv_cache_config=SimpleNamespace(num_blocks=5),
        device=torch.device("cpu"),
    )
    ids = [1, 3]
    output = SimpleNamespace(
        new_block_ids_to_zero=torch.tensor(ids) if tensor_ids else ids,
        kv_cache_block_copies=[KVCacheBlockCopy(src_block_id=4, dst_block_id=1)],
    )
    before = layer._kv_cache.clone()
    hooks._update_summary_blocks(runner, output)
    expected = before.view(5, ratio, -1)
    expected[1].copy_(expected[4])
    expected[3].zero_()
    torch.testing.assert_close(layer._kv_cache, before)
    layer.release_kv_cache_side_storage([1, 4])
    torch.testing.assert_close(layer._kv_cache, before)
    torch.testing.assert_close(layer._pd_raw_positions, tags)
