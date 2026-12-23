# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CompilationConfig
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_metax.models.step5 import is_step5_model
from vllm_metax.models.step5.common.config import get_step5_sparse_config
from vllm_metax.models.step5.config import configure_step5
from vllm_metax.models.step5 import envs as step5_envs
from vllm_metax.models.step5.mtp_state_machine import build_step5_kernel_plan
from vllm_metax.models.step5.pp_contract import cast_step5_pp_intermediate


def _metadata(starts, flags, num_reqs):
    offsets = torch.tensor(starts, dtype=torch.int32)
    lengths = offsets[1 : num_reqs + 1] - offsets[:num_reqs]
    tokens = starts[num_reqs]
    return CommonAttentionMetadata(
        query_start_loc_cpu=offsets,
        query_start_loc=offsets[: num_reqs + 1],
        seq_lens=lengths,
        num_reqs=num_reqs,
        num_actual_tokens=tokens,
        max_query_len=max(lengths.tolist(), default=0),
        max_seq_len=tokens,
        block_table_tensor=torch.zeros((num_reqs, 1), dtype=torch.int32),
        slot_mapping=torch.arange(tokens),
        is_prefilling=torch.tensor(flags, dtype=torch.bool),
    )


@pytest.mark.parametrize(
    "starts,flags,rows,expected",
    [
        ([0], [], 0, (0, 0, False, False)),
        ([0, 1], [True], 1, (0, 0, False, False)),
        ([0, 4, 5, 7, 7], [False, False, True], 3, (2, 5, True, False)),
        ([0, 4, 5, 5], [False, False], 3, (3, 5, True, True)),
        ([0, 1, 9], [False, True, False], 2, (1, 1, False, False)),
    ],
)
def test_step5_decode_prefix(starts, flags, rows, expected):
    plan = build_step5_kernel_plan(
        _metadata(starts, flags, rows), decode_threshold=4, mtp_enabled=True
    )
    assert (
        plan.num_decode_requests,
        plan.num_decode_tokens,
        plan.has_verifier,
        plan.use_flattened_decode,
    ) == expected


def test_step5_rejects_truncated_boundaries():
    metadata = _metadata([0, 1, 4], [False, True], 2)
    metadata.query_start_loc_cpu = metadata.query_start_loc_cpu[:-1]
    with pytest.raises(ValueError, match="query boundaries"):
        build_step5_kernel_plan(metadata, decode_threshold=1, mtp_enabled=False)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_step5_pp_intermediate_preserves_receive_dtype(input_dtype):
    hidden_states = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected = cast_step5_pp_intermediate(hidden_states, input_dtype)

    assert expected.dtype is input_dtype
    assert torch.equal(expected.float(), hidden_states)


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("Step5ForCausalLM", True),
        ("Step5MTP", True),
        ("Step5ForConditionalGeneration", True),
        ("Step3p5ForCausalLM", False),
    ],
)
def test_step5_platform_scope(arch, expected):
    config = SimpleNamespace(model_config=SimpleNamespace(architectures=[arch]))
    assert is_step5_model(config) is expected


def test_step5_compilation_is_local_and_tracks_sparse_overrides(monkeypatch):
    op = "vllm::step5_dsa_attention_with_output"
    original = list(CompilationConfig._attention_ops)
    config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        kv_transfer_config=None,
        additional_config={"step5_sequence_parallel": False},
    )
    checkpoint = {"sparse_config": {"topk": 256}}
    monkeypatch.delenv("VLLM_STEP5_SPARSE", raising=False)
    monkeypatch.delenv("VLLM_STEP5_SPARSE_TOPK", raising=False)
    configure_step5(config)
    inherited = config.additional_config["metax_step5_env"]
    sparse = get_step5_sparse_config(checkpoint)
    assert sparse is not None and sparse.topk == 256
    monkeypatch.setenv("VLLM_STEP5_SPARSE_TOPK", "512")
    configure_step5(config)
    overridden = config.additional_config["metax_step5_env"]
    assert overridden != inherited
    sparse = get_step5_sparse_config(checkpoint)
    assert sparse is not None and sparse.topk == 512
    monkeypatch.setenv("VLLM_STEP5_SPARSE", "0")
    configure_step5(config)
    assert config.additional_config["metax_step5_env"] != overridden
    assert get_step5_sparse_config(checkpoint) is None
    assert config.additional_config["step5_sequence_parallel"] is False
    assert config.compilation_config._attention_ops.count(op) == 1
    assert CompilationConfig._attention_ops == original


def test_step5_defaults_to_block_managed_kv_without_enabling_local_planes(monkeypatch):
    monkeypatch.delenv("VLLM_METAX_STEP5_BLNHC_TRIAL", raising=False)
    monkeypatch.delenv("VLLM_METAX_STEP5_DSA_BLOCK_KV_PLANES", raising=False)
    assert step5_envs.VLLM_METAX_STEP5_BLNHC_TRIAL is True
    assert step5_envs.VLLM_METAX_STEP5_DSA_BLOCK_KV_PLANES is False
