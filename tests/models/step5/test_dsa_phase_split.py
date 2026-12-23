# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Check Step5 DSA phase boundaries before dispatching a device kernel."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from vllm_metax.models.step5.metax.sparse_attention import (
    Step5DSAMetadataBuilder,
    Step5FlashAttentionMetadataBuilder,
)


@pytest.mark.parametrize(
    "mtp,lengths,prefill,decode_count,verifiers",
    [
        (True, [1], [True], 0, 0),
        (True, [4], [True], 0, 0),
        (True, [1, 4, 2], [False, False, True], 2, 1),
        (True, [4, 2, 0], [False, True], 1, 1),
        (True, [1, 2], [False, True, False], 1, 0),
        (True, [1, 4, 9], None, 2, 1),
        (True, [1, 3], None, 2, 1),
        (True, [4, 4, 0], [False, False], 3, 2),
        (False, [1, 1], [False, True], 1, 0),
        (False, [1, 7], None, 1, 0),
        (True, [], [], 0, 0),
    ],
)
def test_dsa_phase_split(monkeypatch, mtp, lengths, prefill, decode_count, verifiers):
    maximum = max(lengths, default=0)
    common = SimpleNamespace(
        num_reqs=len(lengths),
        num_actual_tokens=sum(lengths),
        query_start_loc_cpu=torch.tensor(
            list(accumulate(lengths, initial=0)), dtype=torch.int32
        ),
        is_prefilling=None
        if prefill is None
        else torch.tensor(prefill, dtype=torch.bool),
        seq_lens_cpu_upper_bound=None,
        max_query_len=maximum,
    )
    monkeypatch.setattr(
        Step5FlashAttentionMetadataBuilder,
        "build",
        lambda *args, **kwargs: SimpleNamespace(max_query_len=maximum),
    )
    builder = object.__new__(Step5DSAMetadataBuilder)
    builder._mtp_enabled = mtp
    builder.reorder_batch_threshold = 4 if mtp else 1
    builder._dsa_valid_requests = torch.zeros(1, dtype=torch.int32)
    builder._dsa_valid_tokens = torch.zeros(1, dtype=torch.int32)
    metadata = builder.build(0, common)
    plan = metadata.step5_kernel_plan
    assert metadata.num_prefills == len(lengths) - decode_count
    assert metadata.dsa_short_decode_reqs == plan.num_decode_requests == decode_count
    assert plan.num_decode_tokens == sum(lengths[:decode_count])
    assert metadata.dsa_num_verifier_reqs == verifiers
    assert metadata.num_decodes == (0 if mtp and maximum > 1 else decode_count)
    if mtp:
        assert metadata.mtp_num_verifier_reqs == decode_count
    else:
        assert not hasattr(metadata, "mtp_num_verifier_reqs")
