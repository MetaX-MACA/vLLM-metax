# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

# mypy: disable-error-code="arg-type,attr-defined"
import pytest
import torch

from vllm_metax.distributed.kv_transfer.step5_kv_layout import packed_kv_pages
from vllm_metax.distributed.kv_transfer.step5_mooncake.layout import (
    plan_region_transfer,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.base_worker import (
    NixlBaseConnectorWorker,
)


@pytest.mark.parametrize("head_major", [False, True])
def test_packed_transport_keeps_page_stride(head_major):
    # A packed HMA page has a gap for other layers in the same allocation.
    storage = torch.arange(3 * 80, dtype=torch.uint8).view(3, 80)
    page = storage[:, :48]
    packed = (
        page.view(3, 2, 4, 6) if head_major else page.view(3, 4, 2, 6).transpose(1, 2)
    )
    view, is_head_major = packed_kv_pages(packed)
    assert is_head_major is head_major
    assert view.stride(0) == 80
    assert view.data_ptr() == packed.data_ptr()
    assert view[2].flatten().tolist() == storage[2, :48].tolist()

    worker = SimpleNamespace(
        transfer_topo=object(),
        num_blocks=3,
        device_id=0,
        block_len_per_layer=[48],
        _region_block_strides=(80,),
        _build_raw_tail_local=lambda ratio: [],
        _stack_descs=NixlBaseConnectorWorker._stack_descs,
    )
    descs = NixlBaseConnectorWorker._build_fa_local(worker, [100], 1)
    assert descs.tolist() == [[100, 48, 0], [180, 48, 0], [260, 48, 0]]


@pytest.mark.parametrize(
    "p_tp,p_rank,d_tp,d_rank,expected",
    [
        (4, 3, 4, 3, (True, 0, 0, 48)),
        (4, 3, 2, 1, (True, 0, 48, 48)),
        (2, 1, 4, 3, (True, 48, 0, 48)),
    ],
)
def test_head_major_mooncake_transfers_contiguous_head_spans(
    p_tp, p_rank, d_tp, d_rank, expected
):
    assert (
        plan_region_transfer(
            total_num_kv_heads=4,
            local_tp_size=p_tp,
            local_tp_rank=p_rank,
            remote_tp_size=d_tp,
            remote_tp_rank=d_rank,
            local_kv_block_len=4 // p_tp * 48,
            remote_kv_block_len=4 // d_tp * 48,
            head_major=True,
        )
        == expected
    )
