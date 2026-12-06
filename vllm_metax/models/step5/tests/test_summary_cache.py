# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

# mypy: disable-error-code="arg-type,attr-defined"
import pytest
import torch
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker import utils as worker_utils

from vllm_metax.models.step5.sparse_attention import Step5SplitKVFlashAttentionImpl
from vllm_metax.models.step5.sparse_summary_cache import Step5SparseSummaryCacheLayer
from vllm_metax.patch.models import step5_summary_cache


@pytest.mark.parametrize("shape", [(2, 1, 16, 384), (2, 2, 16, 1, 192)])
def test_step5_summary_binds_to_owner_kernel_pages(monkeypatch, shape):
    owner_name = "model.layers.0.attn"
    owner = SimpleNamespace(kv_cache=torch.empty(shape, dtype=torch.uint8))
    impl = SimpleNamespace(head_size=192)
    impl._split_kv_cache = lambda cache: Step5SplitKVFlashAttentionImpl._split_kv_cache(
        impl, cache
    )
    layer = Step5SparseSummaryCacheLayer.__new__(Step5SparseSummaryCacheLayer)
    torch.nn.Module.__init__(layer)
    layer._main_layer_name = owner_name
    layer._target_impl = impl
    layer._pd_registered = False
    monkeypatch.setattr(layer, "_ensure_shared_scratch_workspace", lambda _: None)
    monkeypatch.setattr(layer, "_summary_payload_bytes", lambda size: size * 32)
    monkeypatch.setattr(layer, "_set_summary_cache_budget", lambda size: None)
    monkeypatch.setattr(layer, "_bind_summary_cache", lambda backing: None)
    allocations = []
    monkeypatch.setattr(
        layer,
        "_finalize_bound_side_storage",
        lambda backing, *, num_scheduler_blocks: allocations.append(
            (tuple(backing.shape), num_scheduler_blocks)
        ),
    )

    layer.bind_kv_cache_side_storage({owner_name: owner}, manager_block_size=32)

    assert allocations == [((2, 512), 1)]
    assert layer.kv_cache.count_nonzero().item() == 0


def test_step5_summary_hook_is_bound_in_both_runners():
    assert (
        worker_utils.bind_kv_cache_to_layers
        is step5_summary_cache.bind_kv_cache_to_layers
    )
    assert (
        attn_utils.bind_kv_cache_to_layers
        is step5_summary_cache.bind_kv_cache_to_layers
    )
