# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: In multi-node DP on MACA, a FULL replay followed by uneven eager work
#     can stall the hardware queues. Wait for the local replay before submitting
#     that eager batch. Enable VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER on all nodes.
#
# Affected versions: vLLM 0.29.0 (also matched against 98dff2a81d).
#
# Remove at: MACA can safely overlap submission across this transition.
# -----------------------------------------------------------------------------
"""Guard the MRV2 FULL replay to uneven eager transition on MACA."""

from __future__ import annotations

from functools import wraps

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_node_count
from vllm.v1.worker.gpu import cudagraph_utils, model_runner

import vllm_metax.envs as mx_envs
from vllm_metax.patch.utils import patch

_original_run_fullgraph = cudagraph_utils.ModelCudaGraphManager.run_fullgraph
_original_dispatch = model_runner.dispatch_cg_and_sync_dp


@wraps(_original_run_fullgraph)
def _run_fullgraph(self, desc):
    output = _original_run_fullgraph(self, desc)
    if self.vllm_config.parallel_config.data_parallel_size > 1 and get_node_count() > 1:
        event = getattr(self, "_metax_full_replay_event", None)
        if event is None:
            event = self._metax_full_replay_event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        self._metax_full_replay_pending = True
    return output


@wraps(_original_dispatch)
def _dispatch(cudagraph_manager, *args, **kwargs):
    batch_desc, dp_sync = _original_dispatch(cudagraph_manager, *args, **kwargs)
    if (
        batch_desc.cg_mode == CUDAGraphMode.NONE
        and dp_sync is not None
        and getattr(cudagraph_manager, "_metax_full_replay_pending", False)
    ):
        counts = dp_sync.num_tokens_across_dp.tolist()
        if any(count != counts[0] for count in counts[1:]):
            # DP agreement is on the host. Keep eager submissions out of the
            # runtime until this worker's preceding FULL graph has completed.
            cudagraph_manager._metax_full_replay_event.synchronize()
            cudagraph_manager._metax_full_replay_pending = False
    return batch_desc, dp_sync


if mx_envs.VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER:
    patch(
        "vllm.v1.worker.gpu.cudagraph_utils",
        "ModelCudaGraphManager.run_fullgraph",
    )(_run_fullgraph)
    patch("vllm.v1.worker.gpu.model_runner", "dispatch_cg_and_sync_dp")(_dispatch)
