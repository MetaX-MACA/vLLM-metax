# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for draft SWA metadata under full graph replay."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
@pytest.mark.parametrize("noncausal", [False, True])
def test_sparse_swa_draft_replay(noncausal):
    from vllm_metax.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadata,
        DeepseekSparseSWAMetadataBuilder,
    )

    # Use the real index kernels without constructing a model or a FlashMLA plan.
    builder = object.__new__(DeepseekSparseSWAMetadataBuilder)
    builder._layer_types = set()
    builder.block_size = 32
    builder.window_size = 2
    builder.noncausal_index_width = 64
    width = builder.noncausal_index_width if noncausal else builder.window_size
    with torch.device("cuda"):
        indices = torch.empty((4, 1, width), dtype=torch.int32)
        lengths = torch.empty(4, dtype=torch.int32)
        valid = torch.zeros(4, dtype=torch.bool)
        requests = torch.zeros(4, dtype=torch.int32)
        metadata = DeepseekSparseSWAMetadata(
            block_table=torch.tensor([[0, 1], [3, 7]], dtype=torch.int32),
            block_size=builder.block_size,
            slot_mapping=torch.full((4,), -1, dtype=torch.int64),
            seq_lens=torch.tensor([4, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4, 4], dtype=torch.int32),
            is_valid_token=valid,
            token_to_req_indices=requests,
            decode_swa_indices=indices[:],
            decode_swa_lens=lengths,
            decode_swa_width=width,
            num_decode_tokens=4,
        )
    builder.decode_swa_indices_noncausal = indices if noncausal else None

    builder.update_draft_decode_metadata(metadata)  # Warm up before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        builder.update_draft_decode_metadata(metadata)

    # Slot zero is valid. The second request's window spans pages 3 and 7.
    metadata.slot_mapping.copy_(torch.tensor([0, 1, 224, 225]))
    metadata.query_start_loc.copy_(torch.tensor([0, 2, 4]))
    metadata.seq_lens.copy_(torch.tensor([2, 34]))
    graph.replay()
    assert metadata.is_valid_token.data_ptr() == valid.data_ptr()
    assert metadata.token_to_req_indices.data_ptr() == requests.data_ptr()
    assert valid.tolist() == [True] * 4
    assert requests.tolist() == [0, 0, 1, 1]
    if noncausal:
        assert lengths.tolist() == [2, 2, 4, 4]
        assert indices[2, 0, :4].tolist() == [126, 127, 224, 225]
    else:
        assert lengths.tolist() == [1, 2, 2, 2]
        assert indices[2, 0].tolist() == [127, 224]

    # Pad the second request again. Its old rows must no longer be visible.
    metadata.slot_mapping[2:].fill_(-1)
    metadata.query_start_loc[2] = 2
    metadata.seq_lens[1] = 0
    graph.replay()
    assert valid.tolist() == [True, True, False, False]
    assert lengths.tolist() == ([2, 2, 0, 0] if noncausal else [1, 2, 0, 0])
    assert (indices[2:] == -1).all()
