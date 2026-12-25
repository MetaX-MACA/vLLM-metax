# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project

"""Operator checks for the small-batch MoE helpers and the Qwen projection hooks."""

from unittest import mock

import pytest
import torch

from vllm_metax.model_executor.layers.fused_moe import act_exact, jt_scope
from vllm_metax.patch.models.qwen import proj_pack

SMALL_ROWS = {1, 2, 3, 4, 6, 8, 9}


def test_routing_mode_selection():
    try:
        from vllm_metax.model_executor.layers.fused_moe import routing
    except (ImportError, OSError) as exc:
        # routing.py loads libjoy_routing.so, which only exists after the
        # package has been built and installed.
        pytest.skip(f"libjoy_routing.so is not built: {exc}")
    for extended in (False, True):
        with mock.patch.object(routing, "_EXTENDED", extended):
            for block in (16, 32, 64):
                for rows in range(194):
                    expected = None
                    if rows in SMALL_ROWS and block == 16:
                        expected = "buckets"
                    elif extended and block in (16, 32) and 1 <= rows <= 192:
                        expected = "histogram"
                    assert routing.select(rows, block) == expected
    # Host tensors never take the native routing path.
    assert routing.assign(torch.ones(4, 8, dtype=torch.int32), 4, 16) is None


def test_lookup_tables():
    gate, scale, pattern, table = act_exact.prepare("cpu")
    assert (gate.numel(), scale.numel(), pattern.numel()) == (65536, 32768, 32768)
    assert table.shape[1] == 2304
    assert 0 <= pattern.min().item()
    assert pattern.max().item() < len(table)


def test_packed_projection():
    torch.manual_seed(1211)
    w = torch.randn(3088, 2048)
    for rows in (1, 4, 17):
        x = torch.randn(rows, 2048)
        q, ba = proj_pack.packed_pair(x, w)
        assert q.shape == (rows, 3072)
        assert ba.shape == (rows, 16)
        assert q.is_contiguous() and ba.is_contiguous()
        torch.testing.assert_close(
            torch.cat((q, ba), 1), x @ w.T, rtol=0.001, atol=0.001
        )


def test_quant_reuse_lifetime():
    x = torch.ones(1, 2048)
    stream = mock.Mock(cuda_stream=42)
    checks = []

    @jt_scope.scoped
    def run(self_, x, logits, shared, ids, overlap, scale):
        assert scale is None
        slot = jt_scope.current(x)
        if overlap or shared is not x:
            assert slot is None
            return
        slot[2] = ("q", "scale")
        assert jt_scope.consume(x.clone()) is None
        stream.cuda_stream = 43
        assert jt_scope.consume(x) is None
        stream.cuda_stream = 42
        checks.append(jt_scope.consume(x))
        assert jt_scope.consume(x) is None
        raise ValueError("test cleanup")

    with (
        mock.patch.object(jt_scope, "eligible", return_value=True),
        mock.patch.object(torch.cuda, "current_stream", return_value=stream),
    ):
        run(None, x, None, x.clone())
        run(None, x, None, x, None, True)
        with pytest.raises(ValueError, match="test cleanup"):
            run(None, x, None, x)
        assert checks == [("q", "scale")]
        assert jt_scope.current(x) is None
