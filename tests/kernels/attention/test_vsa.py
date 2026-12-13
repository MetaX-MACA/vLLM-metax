# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Operator checks for complete-tile VSA, including empty rows and split KV."""

import math

import pytest
import torch

from vllm_metax import vsa


@pytest.mark.parametrize(
    "count,ids", [(-1, [0, 1]), (3, [0, 1]), (2, [1, 1]), (1, [2, 1]), (1, [-1, 0])]
)
def test_invalid_routes(count, ids):
    with pytest.raises(ValueError):
        vsa.validate_routes(
            torch.tensor([ids], dtype=torch.int32),
            torch.tensor([count], dtype=torch.int32),
            2,
        )


def test_ignored_padding():
    ids = torch.tensor([[-1, -1], [1, -1], [1, 0]], dtype=torch.int32)
    vsa.validate_routes(ids, torch.tensor([0, 1, 2], dtype=torch.int32), 2)
    assert not vsa.is_available(torch.device("cpu"))


def require_device():
    if not torch.cuda.is_available() or "C550" not in torch.cuda.get_device_name(0):
        pytest.skip("requires C550")
    assert vsa.is_available(torch.device("cuda", 0)), (
        "build with USE_PRECOMPILED_KERNEL=0"
    )


def case(block, n):
    rows = n // block
    gen = torch.Generator().manual_seed(n + block)
    qkv = torch.randn(3, 2, 2, n, 128, generator=gen, dtype=torch.bfloat16)
    ids = torch.rand(2, 2, rows, rows, generator=gen).argsort(-1).int()
    counts = torch.randint(rows + 1, (2, 2, rows), generator=gen, dtype=torch.int32)
    counts[..., :3] = torch.tensor([0, 1, rows])
    mask = torch.arange(rows) < counts[..., None]
    selected = torch.zeros_like(mask).scatter_(-1, ids.long(), mask)
    ids[~mask] = -1
    args = [x.cuda().contiguous() for x in (*qkv, ids, counts)]
    return args, selected


def reference(q, k, v, selected, block, scale):
    # Dense, masked FP32 attention on the CPU, independent of the native scheduler.
    q, k, v = [x.cpu().float() for x in (q, k, v)]
    y = torch.zeros_like(q)
    lse = torch.full(q.shape[:-1], -math.inf)
    for r in range(selected.size(-2)):
        sl = slice(r * block, (r + 1) * block)
        keep = selected[..., r, :].repeat_interleave(block, dim=-1).unsqueeze(-2)
        logits = (q[..., sl, :] @ k.transpose(-1, -2)) * scale
        logits.masked_fill_(~keep, -math.inf)
        lse[..., sl] = logits.logsumexp(-1)
        y[..., sl, :] = logits.softmax(-1).nan_to_num() @ v
    return y, lse


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("n,scale", [(512, 0.0), (512, -0.0625), (4096, 128**-0.5)])
def test_vsa(block, n, scale):
    require_device()
    args, selected = case(block, n)
    out, lse = vsa.vsa_forward(*args, block, scale=scale)
    y, expected_lse = reference(*args[:3], selected, block, scale)
    torch.testing.assert_close(out.cpu().float(), y, atol=0.006, rtol=0.02)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.001, rtol=0.0001)
    assert out[..., :block, :].count_nonzero().item() == 0
    assert lse[..., :block].isneginf().all()


@pytest.mark.parametrize("block", [64, 128])
def test_concurrent_streams(block):
    require_device()
    args, _ = case(block, 4096)
    second = [*args[:-1], torch.zeros_like(args[-1])]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    expected = vsa.vsa_forward(*args, block)
    torch.cuda.synchronize()
    outputs = []
    for stream, params in zip(streams, (args, second), strict=True):
        with torch.cuda.stream(stream):
            for _ in range(5):
                result = vsa.vsa_forward(*params, block, check=False)
            outputs.append(result)
    for stream in streams:
        stream.synchronize()
    for actual, ref in zip(outputs[0], expected, strict=True):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    assert not outputs[1][0].count_nonzero().item()
    assert outputs[1][1].isneginf().all()


def test_layout_and_alias():
    require_device()
    args, _ = case(64, 512)
    q = args[0]
    with pytest.raises(ValueError, match="storage"):
        vsa.vsa_forward(*args, 64, out=(q, torch.empty(q.shape[:-1], device=q.device)))
    with pytest.raises(ValueError, match="contiguous"):
        vsa.vsa_forward(q.transpose(0, 1), *args[1:], 64)
    with pytest.raises(ValueError, match="BF16"):
        vsa.vsa_forward(q.float(), *args[1:], 64)
