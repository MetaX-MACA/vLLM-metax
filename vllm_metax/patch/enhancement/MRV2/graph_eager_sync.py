# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Purpose: Record a CUDA event after every FULL graph replay on multi-node DP.
#     The dispatch_cg_and_sync_dp wrapper calls maybe_wait_for_replay before
#     returning a non-FULL descriptor, so eager (and PIECEWISE) batches are not
#     submitted while a preceding FULL replay's MCCL host/proxy work may still
#     overlap the eager collective on MCCL_GRAPH_MIXING_SUPPORT=0.
#
# Affected versions: vLLM 0.33.0 (4ba787ec9959).
#
# Remove at: MACA/MCCL safely orders mixed graph and eager submissions without
#     an explicit event dependency.
# -----------------------------------------------------------------------------
"""Record FULL graph replay events for the MRV2 graph/eager serializer."""

from __future__ import annotations

import os
from contextvars import ContextVar

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_node_count
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu import model_runner as _v2_runner

import vllm_metax.envs as mx_envs
from vllm_metax.patch.utils import patch

try:
    _original_run_fullgraph = cudagraph_utils.CudaGraphManager.run_fullgraph
except AttributeError:
    _original_run_fullgraph = None
try:
    _dispatch_original = _v2_runner.dispatch_cg_and_sync_dp
except AttributeError:
    _dispatch_original = None
force_eager_dispatch = ContextVar("force_eager_dispatch", default=False)
_pending_full_replays: dict[torch.device, torch.cuda.Event] = {}
_trace = os.getenv("VLLM_METAX_MRV2_GRAPH_EAGER_TRACE", "0") == "1"
_trace_counts = {"record": 0, "wait": 0}


def _trace_event(kind, manager, event):
    _trace_counts[kind] += 1
    count = _trace_counts[kind]
    if count <= 3 or count % 1000 == 0:
        print(
            f"[mrv2-graph-eager-trace] {kind} count={count} "
            f"device={manager.device} manager={type(manager).__name__} "
            f"event={event}",
            flush=True,
        )


def _track_graph(manager) -> bool:
    if get_node_count() <= 1:
        return False
    return manager.vllm_config.parallel_config.data_parallel_size > 1


def _record_replay(manager) -> None:
    event = _pending_full_replays.get(manager.device)
    if event is None:
        event = torch.cuda.Event()
        _pending_full_replays[manager.device] = event
    event.record(torch.cuda.current_stream(manager.device))
    if _trace:
        _trace_event("record", manager, event)


def _wait_for_replay(manager) -> None:
    if manager is None:
        return
    event = _pending_full_replays.pop(manager.device, None)
    if event is not None:
        event.synchronize()
        if _trace:
            _trace_event("wait", manager, event)


def maybe_wait_for_replay(batch_desc, cudagraph_manager) -> None:
    """Wait for the latest FULL replay before a non-FULL batch on multi-node DP.

    The wait is deliberately broader than wait-on-empty/eager: PIECEWISE can
    also follow a FULL replay on the same communicator. MCCL's
    ``GRAPH_MIXING_SUPPORT=0`` does not guarantee the boundary is safe unless a
    host-side event dependency has completed, so we wait for any
    ``cg_mode != FULL`` transition after a recorded FULL replay.
    """
    if (
        not mx_envs.VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER
        or batch_desc is None
        or batch_desc.cg_mode == CUDAGraphMode.FULL
        or cudagraph_manager is None
    ):
        return
    _wait_for_replay(cudagraph_manager)


@patch(
    "vllm.v1.worker.gpu.cudagraph_utils",
    "CudaGraphManager.run_fullgraph",
    allow_missing=True,
)
def _run_fullgraph_patched(self, desc):
    if not mx_envs.VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER:
        return _original_run_fullgraph(self, desc)
    output = _original_run_fullgraph(self, desc)
    if _track_graph(self) and not torch.cuda.is_current_stream_capturing():
        _record_replay(self)
    return output


@patch("vllm.v1.worker.gpu.model_runner", "dispatch_cg_and_sync_dp", allow_missing=True)
def _dispatch_cg_and_sync_dp_patched(*args, **kwargs):
    assert _dispatch_original is not None
    if force_eager_dispatch.get():
        kwargs["need_eager"] = True
    result = _dispatch_original(*args, **kwargs)
    # Multi-node MCCL does not guarantee graph/non-graph mixed submission under
    # MCCL_GRAPH_MIXING_SUPPORT=0. Wait for a preceding FULL replay before this
    # worker returns any non-FULL descriptor (PIECEWISE or eager).
    batch_desc = result[0] if result is not None else None
    cudagraph_manager = args[0] if args else kwargs.get("cudagraph_manager")
    maybe_wait_for_replay(batch_desc, cudagraph_manager)
    return result
