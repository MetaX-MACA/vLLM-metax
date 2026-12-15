# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
    fused_save_compress_norm,
)
from vllm_metax.models.deepseek_v41.compressor import _ring_slot_mapping_kernel
from vllm_metax.models.deepseek_v41.metax.ops.kv_cache_int8 import (
    indexer_k_norm_rope_store_int8,
    rope_quant_insert_int8,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize("start", [0, 7])
def test_compressor_skips_null_ring(start: int):
    # A dummy chunk and a live chunk of two tokens each, then one padding row.
    # At position 7 the first token closes a pair from the previous chunk
    # and the next token wraps around the ring.
    device = "cuda"
    positions = torch.tensor([start, start + 1] * 2 + [0], device=device)
    blocks = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32, device=device)
    req_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    slots = torch.empty(5, dtype=torch.long, device=device)
    _ring_slot_mapping_kernel[(1,)](
        slots, blocks, blocks.stride(0), req_ids, positions, 4, 5, CAPACITY=8, BLOCK=256
    )

    state = torch.zeros((2, 8, 1024), dtype=torch.float32, device=device)
    # A shared null page need not contain valid FP32 compressor states.
    state[0].fill_(float("nan"))
    prev = torch.linspace(-1, 1, 1024, device=device, dtype=torch.float32)
    state[1, 6] = prev
    raw = torch.linspace(-2, 2, 5 * 1024, device=device, dtype=torch.float32).view(
        5, 1024
    )
    weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    latent = torch.zeros((5, 512), dtype=torch.bfloat16, device=device)
    fused_save_compress_norm(
        raw, positions, state, slots, starts, req_ids, weight, 1e-6, 2, latent
    )

    # Only the closing row of the live request can emit a latent.
    pair = torch.stack([prev, raw[2]]) if start else raw[2:4]
    kv, scores = pair.chunk(2, dim=-1)
    pooled = (kv * scores.softmax(dim=0)).sum(dim=0)
    expected = torch.zeros_like(latent)
    expected[2 if start else 3] = pooled * torch.rsqrt(pooled.square().mean() + 1e-6)
    torch.testing.assert_close(latent, expected, atol=0.01, rtol=0.01)
    assert slots.tolist() == [-1, -1, 8 + start, 8 + (start + 1) % 8, -1]
    assert state[0].isnan().all()
    assert torch.equal(state[1, start], raw[2])
    assert torch.equal(state[1, (start + 1) % 8], raw[3])


@pytest.mark.parametrize("indexer", [False, True])
def test_int8_compressed_writers_skip_entire_null_page(indexer: bool):
    # The compressed slot mapping is independent of the compressor ring.
    # It can return any slot of block zero, including its last one.
    device = "cuda"
    slots = torch.tensor([0, 15, 16, -1], device=device)
    positions = torch.tensor([1, 31, 1, 1], device=device)
    cos_sin = torch.zeros((32, 64), device=device)
    cos_sin[:, :32] = 1
    latent = torch.ones((4, 512), dtype=torch.bfloat16, device=device)
    cache = torch.zeros(
        (2, 16, 132 if indexer else 576), dtype=torch.int8, device=device
    )
    if indexer:
        weight = torch.ones(128, dtype=torch.bfloat16, device=device)
        indexer_k_norm_rope_store_int8(
            latent[:, :128], positions, cos_sin, weight, 1e-6, cache, slots, 2
        )
    else:
        rope_quant_insert_int8(latent, positions, cos_sin, cache, slots, 2)
    assert cache[0].count_nonzero() == 0
    values = cache[1].flatten()[: 128 if indexer else 512]
    assert (values == 127).all()
