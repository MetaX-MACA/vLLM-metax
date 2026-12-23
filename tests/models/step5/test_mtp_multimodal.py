# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Exercise actual draft interface bodies without constructing the full model."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
    supports_multimodal_embeddings,
)
from vllm.model_executor.models.utils import _merge_multimodal_embeddings

SOURCE = Path(__file__).resolve().parents[3] / "vllm_metax/models/step5/metax/mtp.py"


@pytest.fixture
def draft():
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Step5MTP"
    )
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("embed_input_ids", "get_input_embeddings", "forward")
    ]
    env = dict(
        torch=torch,
        nn=nn,
        MixtureOfExperts=MixtureOfExperts,
        MultiModalEmbeddings=MultiModalEmbeddings,
        SupportsMultiModalEmbeddings=SupportsMultiModalEmbeddings,
        IntermediateTensors=dict,
        _merge_multimodal_embeddings=_merge_multimodal_embeddings,
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
            str(SOURCE),
            "exec",
        ),
        env,
    )
    obj = env["Step5MTP"]()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.embed.weight.data.copy_(torch.arange(32).reshape(8, 4))

        def get_input_embeddings(self, ids):
            return self.embed(ids)

        def forward(self, ids, pos, hidden, embeds, step):
            return embeds

    obj.model = Inner()
    return obj


def test_framework_recognizes_draft_mm_support(draft):
    assert supports_multimodal_embeddings(draft)


@pytest.mark.parametrize("embeds", [None, []])
def test_text_only_call_remains_unchanged(draft, embeds):
    ids = torch.tensor([1, 3, 7])
    torch.testing.assert_close(
        draft.embed_input_ids(ids)
        if embeds is None
        else draft.embed_input_ids(ids, embeds),
        draft.get_input_embeddings(ids),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mm_rows_replace_oov_placeholders_without_changing_text(draft, dtype):
    draft.model.to(dtype)
    ids = torch.tensor([1, 999, -1, 3, 1000])
    mask = torch.tensor([False, True, True, False, True])
    embeds = [torch.full((2, 4), 42.0), torch.full((1, 4), 84.0)]
    out = draft.embed_input_ids(ids, embeds, is_multimodal=mask)
    assert out.dtype == dtype
    torch.testing.assert_close(out[~mask], draft.get_input_embeddings(ids[~mask]))
    torch.testing.assert_close(out[mask], torch.cat(embeds).to(dtype))


def test_all_image_rows_and_forward_consumes_external_embeddings(draft):
    ids = torch.tensor([900, 901])
    embeds = [torch.full((2, 4), 17.0)]
    merged = draft.embed_input_ids(
        ids, embeds, is_multimodal=torch.ones(2, dtype=torch.bool)
    )
    out = draft(ids, torch.arange(2), torch.zeros_like(merged), inputs_embeds=merged)
    assert out is merged
    torch.testing.assert_close(out, embeds[0])


def test_no_image_warmup_mask(draft):
    ids = torch.tensor([1, 2])
    out = draft.embed_input_ids(ids, [], is_multimodal=torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(out, draft.get_input_embeddings(ids))


def test_missing_mask_rejected(draft):
    with pytest.raises(ValueError, match="row mask"):
        draft.embed_input_ids(torch.tensor([1]), [torch.ones(1, 4)])


@pytest.mark.parametrize("mask", [torch.tensor([1, 0]), torch.tensor([True])])
def test_wrong_mask_rejected(draft, mask):
    with pytest.raises(ValueError, match="boolean mask"):
        draft.embed_input_ids(
            torch.tensor([1, 2]), [torch.ones(1, 4)], is_multimodal=mask
        )


def test_embedding_count_mismatch_rejected(draft):
    with pytest.raises(ValueError, match="placeholders"):
        draft.embed_input_ids(
            torch.tensor([99, 98, 97]),
            [torch.ones(2, 4)],
            is_multimodal=torch.ones(3, dtype=torch.bool),
        )


def test_text_ids_outside_mask_are_not_silently_replaced(draft):
    with pytest.raises(IndexError):
        draft.embed_input_ids(
            torch.tensor([99, 98]),
            [torch.ones(1, 4)],
            is_multimodal=torch.tensor([False, True]),
        )


def test_inner_predictor_uses_supplied_embedding_without_lookup():
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Step5MultiTokenPredictor"
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    env = dict(torch=torch)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
            str(SOURCE),
            "exec",
        ),
        env,
    )

    def unexpected(ids):
        pytest.fail("Supplied image embeddings were discarded")

    owner = SimpleNamespace(
        embed_tokens=unexpected,
        num_mtp_layers=1,
        mtp_start_layer_idx=0,
        layers={"0": lambda ids, pos, hidden, embeds, idx: embeds},
    )
    embeds = torch.full((2, 4), 99.0)
    assert (
        env["forward"](
            owner,
            torch.tensor([99, 99]),
            torch.arange(2),
            torch.zeros_like(embeds),
            embeds,
        )
        is embeds
    )
