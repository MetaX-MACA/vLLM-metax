# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# -----------------------------------------------------------------------------
# Note: Step5 must restore request-owned CSA state after KV receive and between
# runner batch reordering and model execution. Connector hooks lack this layout.
#
# vLLM 0.33 forbids Step5 on Model Runner V1 (config/vllm.py lists the Step5
# architectures as V1-unsupported), so these hooks live on the V2 runner
# (vllm/v1/worker/gpu/model_runner.py) rather than gpu_model_runner.py.
#
# Affected versions: vLLM 0.33 (4ba787ec9959).
#
# Remove at: The runner exposes a pre-forward connector hook with batch layout.
# -----------------------------------------------------------------------------

from contextvars import ContextVar
from functools import wraps
from types import SimpleNamespace
from typing import Any

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.worker.gpu import model_runner as _v2_runner
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _V2ModelRunner

from vllm_metax.distributed.kv_transfer.contract import connector_owns_paged_tail
from vllm_metax.patch.utils import patch

_RUNNER = "vllm.v1.worker.gpu.model_runner"
_execute_model = _V2ModelRunner.execute_model
_pre_forward = ActiveKVConnector.pre_forward
_dispatch_cg_and_sync_dp = _v2_runner.dispatch_cg_and_sync_dp

# The runner and connector wrapper are separate objects. Scope the association
# to one execute_model call so capture, no-forward and unrelated engines skip it.
_handoff_step: ContextVar[tuple[Any, Any, bool, Any] | None] = ContextVar(
    "step5_handoff_step", default=None
)


def _update_request_block_tables(runner, scheduler_output, retired):
    """Keep full manager block tables on the CPU from V2 scheduler updates."""
    requests = getattr(runner, "_step5_handoff_requests", None)
    if requests is None:
        requests = runner._step5_handoff_requests = {}
    for req_id in retired:
        requests.pop(req_id, None)
    for request in scheduler_output.scheduled_new_reqs:
        requests[request.req_id] = SimpleNamespace(
            block_ids=tuple(list(group) for group in request.block_ids)
        )
    cached = scheduler_output.scheduled_cached_reqs
    for req_id, delta in zip(cached.req_ids, cached.new_block_ids, strict=True):
        if req_id in cached.resumed_req_ids:
            # Some schedulers report a resumed request here with a full table.
            if delta is None:
                raise RuntimeError(f"Step5 resumed request {req_id} has no block table")
            requests[req_id] = SimpleNamespace(
                block_ids=tuple(list(group) for group in delta)
            )
        elif delta is not None:
            groups = requests[req_id].block_ids
            for group, new_ids in zip(groups, delta, strict=True):
                group.extend(new_ids)


def _step5_cudagraph_full(vllm_config) -> bool:
    """True when the runner may replay a full CUDA graph for this step.

    V1's hook only forced eager when full cudagraphs were in play (the restore
    invalidates the graph's captured KV wiring); keep that gate on V2 too.
    """
    compilation_config = getattr(vllm_config, "compilation_config", None)
    cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
    has_full_cudagraphs = getattr(cudagraph_mode, "has_full_cudagraphs", None)
    return bool(has_full_cudagraphs()) if callable(has_full_cudagraphs) else False


def _connector_disabled(runner) -> bool:
    """True while the runner has the KV connector switched off.

    0.33 switches the connector off around profiling, cudagraph capture and the
    kernel warmup batch (``model_runner._dummy_run`` and
    ``warmup.warmup_kernels``); ``set_disabled`` also drops
    ``kv_transfer_state._KV_CONNECTOR_AGENT`` so the layer-wise hooks stop.
    Those batches carry no request-owned transfer state, so the handoff has to
    stay out of them as well instead of calling the connector directly.
    """
    return bool(getattr(getattr(runner, "kv_connector", None), "_disabled", False))


@patch(_RUNNER, "GPUModelRunner.execute_model")
@wraps(_execute_model)
def execute_model(self, scheduler_output, *args, **kwargs):
    if not connector_owns_paged_tail(self.vllm_config) or not has_kv_transfer_group():
        return _execute_model(self, scheduler_output, *args, **kwargs)
    connector = get_kv_transfer_group()
    handoff = getattr(connector, "_state_handoff", None)
    if handoff is None or _connector_disabled(self):
        return _execute_model(self, scheduler_output, *args, **kwargs)

    retired = scheduler_output.finished_req_ids | (
        scheduler_output.preempted_req_ids or set()
    )
    connector.reset_model_request_state(retired)
    if not handoff.producer:
        _update_request_block_tables(self, scheduler_output, retired)
    scheduled = scheduler_output.num_scheduled_tokens
    resumes = bool(handoff.waiting.keys() & scheduled.keys())
    force_eager = (
        bool(scheduled)
        and (resumes or getattr(self, "_step5_handoff_followup_eager", False))
        and _step5_cudagraph_full(self.vllm_config)
    )
    token = _handoff_step.set((self, connector, resumes, force_eager))
    try:
        return _execute_model(self, scheduler_output, *args, **kwargs)
    finally:
        _handoff_step.reset(token)


@patch(_RUNNER, "dispatch_cg_and_sync_dp")
@wraps(_dispatch_cg_and_sync_dp)
def dispatch_cg_and_sync_dp(*args, **kwargs):
    step = _handoff_step.get()
    if step is not None and step[3]:
        kwargs["need_eager"] = True
    return _dispatch_cg_and_sync_dp(*args, **kwargs)


@patch("vllm.v1.worker.gpu.kv_connector", "ActiveKVConnector.pre_forward")
@wraps(_pre_forward)
def pre_forward(self, scheduler_output, input_batch=None, attn_metadata=None):
    # V2 binds connector metadata here. NIXL needs this step's lease map, and
    # any synchronous load must start before Step5 checks the resume boundary.
    _pre_forward(self, scheduler_output, input_batch, attn_metadata)
    step = _handoff_step.get()
    if step is None or input_batch is None or self._disabled:
        return
    runner, connector, resumes, _ = step
    if runner.kv_connector is not self or self.kv_connector is not connector:
        return

    layout = {req_id: row for row, req_id in enumerate(input_batch.req_ids)}
    cpu_tokens = runner.req_states.num_computed_tokens_np
    computed = [
        int(cpu_tokens[runner.req_states.req_id_to_index[req_id]])
        for req_id in input_batch.req_ids
    ]
    connector.before_model_forward(
        getattr(runner, "_step5_handoff_requests", {}),
        {
            req_id: layout[req_id]
            for req_id in scheduler_output.num_scheduled_tokens
            if req_id in layout
        },
        computed,
        all_batch_indices=layout,
    )
    # Consume this only when the step actually reaches a model forward.
    runner._step5_handoff_followup_eager = resumes
