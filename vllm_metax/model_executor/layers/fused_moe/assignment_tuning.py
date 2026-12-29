# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Startup-only assignment tuning for MCTLASS decode graphs."""

import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import pairwise
from statistics import median
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from .experts.triton_moe import TritonExperts

logger = init_logger(__name__)

# Bound both the temporary graph footprint and the extra work for popular experts.
_MAX_LAYERS = 8
_ORDER = (0, 1, 1, 0) * 4
_Layout = tuple[torch.Tensor, torch.Tensor]
_Sample = Callable[[int], torch.Tensor]
active_tuner: ContextVar["AssignmentTuner | None"] = ContextVar(
    "metax_assignment_tuner", default=None
)


def candidate_sizes(
    captures: Iterable[int], rows: int, experts: int, topk: int
) -> list[int]:
    if topk <= 0:
        return []
    limit = min(16, rows, experts // topk)
    return sorted({m for m in captures if 1 <= m <= limit})


def sample_layers(layers: Iterable[int]) -> set[int]:
    """Space samples from the first to the last eligible expert layer."""
    order = list(dict.fromkeys(layers))
    if len(order) <= _MAX_LAYERS:
        return set(order)
    return {
        order[round(i * (len(order) - 1) / (_MAX_LAYERS - 1))]
        for i in range(_MAX_LAYERS)
    }


def prefer_direct(grouped: float, direct: float) -> bool:
    return math.isfinite(grouped) and direct > 0 and grouped > 1.02 * direct


def outputs_match(grouped: torch.Tensor, direct: torch.Tensor) -> bool:
    return bool(torch.isfinite(grouped).all()) and torch.equal(grouped, direct)


def make_layout(ids: torch.Tensor, block: int) -> _Layout:
    # Each route owns a whole M tile. M*K is the out-of-range row sentinel.
    routes = ids.numel()
    rows = ids.new_full((routes, block), routes)
    rows[:, 0] = torch.arange(routes, dtype=ids.dtype, device=ids.device)
    return rows.flatten(), ids.new_full((1,), routes * block)


@triton.jit
def _mask_padding(
    ids,
    weights,
    out_ids,
    out_weights,
    E: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.arange(0, BLOCK)
    expert = tl.load(ids + idx, idx < N, other=0)
    score = tl.load(weights + idx, idx < N, other=0.0)
    valid = (expert >= 0) & (expert < E)
    tl.store(out_ids + idx, tl.where(valid, expert, 0), idx < N)
    tl.store(out_weights + idx, tl.where(valid, score, 0.0), idx < N)


def mask_padding(ids: torch.Tensor, weights: torch.Tensor, experts: int) -> _Layout:
    # Unfiltered MCTLASS cannot read -1. Mask on every replay, without mutating
    # router buffers or synchronizing the host to inspect the current routes.
    out_ids, out_weights = torch.empty_like(ids), torch.empty_like(weights)
    n = ids.numel()
    _mask_padding[(1,)](
        ids,
        weights,
        out_ids,
        out_weights,
        experts,
        n,
        triton.next_power_of_2(n),
        num_warps=1,
    )
    return out_ids, out_weights


class AssignmentTuner:
    def __init__(self, captures: list[int]):
        self.captures = captures
        self._prefill: list[int] = []
        self._sample_layers: set[int] | None = None
        self.layers: set[int] = set()
        self.shape: tuple[torch.Size, torch.Size, int] | None = None
        self.samples: list[_Sample] = []
        self.routes: list[torch.Tensor] = []
        self.sizes: list[int] = []
        self.layouts: dict[tuple[int, int], _Layout] = {}
        self.selected: set[int] = set()
        self.captured: set[int] = set()
        self.collecting = True
        self.trial = False
        self.skip = False

    def begin_decode(self) -> None:
        # The existing warmup prefill gives us execution order without keeping
        # activations from every layer or assuming a particular model structure.
        self._sample_layers = sample_layers(self._prefill)

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = active_tuner.set(self)
        try:
            yield
        finally:
            active_tuner.reset(token)

    def assignment(
        self,
        expert: "TritonExperts",
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        activation: MoEActivation,
        block: int,
        second_block: int,
    ) -> _Layout | None:
        m = x.size(0)
        if (
            not self.collecting
            and not self.trial
            and (m not in self.selected or not torch.cuda.is_current_stream_capturing())
        ):
            return None
        if self.skip or not (
            activation == MoEActivation.SILU
            and expert.quant_dtype is None
            and expert.weight_quant_dtype is None
            and expert.w1_bias is None
            and expert.w2_bias is None
            and expert._lora_context is None
            and expert.post_gemm2_hook is None
            and not expert.moe_config.use_deferred_moe_finalize
            and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and x.is_cuda
            and x.device == w1.device == w2.device == ids.device == weights.device
            and ids.dtype == torch.int32
            and ids.is_contiguous()
            and weights.dtype == torch.float32
            and weights.is_contiguous()
            and ids.ndim == 2
            and ids.shape == weights.shape
            and ids.size(0) == m
        ):
            return None
        shape = (w1.shape, w2.shape, ids.size(1))
        if self.collecting:
            if self._sample_layers is None:
                self._prefill.append(id(expert))
                return None
            if self.shape is not None and self.shape != shape:
                self.skip = True
            elif id(expert) not in self.layers:
                self.shape = shape
                self.layers.add(id(expert))
                if id(expert) in self._sample_layers:
                    try:
                        self._record(expert, x, w1, w2, ids, weights)
                    except torch.cuda.OutOfMemoryError:
                        self.skip = True
            return None
        if (
            shape != self.shape
            or id(expert) not in self.layers
            or block != second_block
        ):
            return None
        key = (m, block)
        if self.trial and not torch.cuda.is_current_stream_capturing():
            if key not in self.layouts:
                self.layouts[key] = make_layout(ids, block)
        elif not self.trial and key in self.layouts:
            self.captured.add(m)
        return self.layouts.get(key)

    def _record(
        self,
        expert: "TritonExperts",
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        e, n, h = w1.shape
        k = ids.size(1)
        sizes = candidate_sizes(self.captures, x.size(0), e, k)
        if not sizes or (self.sizes and sizes != self.sizes):
            self.skip = True
            return
        self.sizes = sizes
        # Copy before warmup buffers are reused. Rotate rows across layers so
        # even the single-token trial samples several different prompts.
        rows = torch.arange(sizes[-1], device=x.device)
        rows = (rows + len(self.samples)) % x.size(0)
        hidden, routes, scores = (t.index_select(0, rows) for t in (x, ids, weights))
        self.routes.append(routes)

        def run(m: int) -> torch.Tensor:
            activation = MoEActivation.SILU
            ws1, ws2, out = expert.workspace_shapes(m, n, h, k, e, e, None, activation)
            output = hidden.new_empty(out)
            expert.apply(
                output=output,
                hidden_states=hidden[:m],
                w1=w1,
                w2=w2,
                topk_weights=scores[:m],
                topk_ids=routes[:m],
                activation=activation,
                global_num_experts=e,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=hidden.new_empty(ws1),
                workspace2=hidden.new_empty(ws2),
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )
            return output

        self.samples.append(run)

    def _compare(self, m: int) -> bool:
        graphs, outputs = [], []
        for direct in (False, True):
            with self.activate() if direct else nullcontext():
                for run in self.samples:
                    run(m)
                if direct and not any(size == m for size, _ in self.layouts):
                    return False
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    out = [run(m) for run in self.samples]
                for _ in range(3):
                    graph.replay()
                graphs.append(graph)
                outputs.append(torch.stack(out))

        if not outputs_match(outputs[0], outputs[1]):
            return False
        # Initialize lazy events before timing and alternate order to limit drift.
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(_ORDER) + 1)]
        for event in events:
            event.record()
        for event, index in zip(events[:-1], _ORDER, strict=True):
            event.record()
            graphs[index].replay()
        events[-1].record()
        events[-1].synchronize()
        times = [a.elapsed_time(b) for a, b in pairwise(events)]
        grouped, direct_ms = (
            median(t for t, j in zip(times, _ORDER, strict=True) if j == i)
            for i in (0, 1)
        )
        return prefer_direct(grouped, direct_ms)

    @torch.inference_mode()
    def tune(self) -> None:
        self.collecting = False
        try:
            if (
                self.skip
                or not self.samples
                or self.shape is None
                or self.layers != set(self._prefill)
            ):
                return
            ids = torch.stack(self.routes)
            if not ((ids >= 0) & (ids < self.shape[0][0])).all():
                return
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            self.trial = True
            with torch.cuda.stream(stream):
                self.selected = {m for m in self.sizes if self._compare(m)}
            stream.synchronize()
        except torch.cuda.OutOfMemoryError:
            self.selected.clear()
            logger.warning("Skipping MCTLASS assignment tuning due to memory pressure")
        finally:
            self.trial = False
            self.samples.clear()
            self.routes.clear()
            self.layouts = {
                k: v for k, v in self.layouts.items() if k[0] in self.selected
            }
