# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Opt into exact single-frontend in-flight load scoring so stale coordinator
#     snapshots cannot hide a freed slot. No routing-policy extension point exists.
#
# Affected versions: vLLM 0.33.0 DPLBAsyncMPClient with engine_inflight tracking.
#
# Remove at: Upstream exposes equivalent single-client scoring or a policy hook.
# -----------------------------------------------------------------------------

import sys

from vllm.v1.engine.core_client import (
    DPLBAsyncMPClient,
    EngineCoreRequest,
    EngineIdentity,
    get_late_interaction_engine_index,
)

from vllm_metax import envs as mx_envs
from vllm_metax.patch import patch

_original_get_core_engine_for_request = DPLBAsyncMPClient.get_core_engine_for_request


@patch("vllm.v1.engine.core_client", "DPLBAsyncMPClient.get_core_engine_for_request")
def get_core_engine_for_request(self, request: EngineCoreRequest) -> EngineIdentity:
    if self.client_count != 1 or not mx_envs.VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB:
        return _original_get_core_engine_for_request(self, request)

    if request.resumable:
        self.streaming_reqs.add(request.request_id)
    else:
        # Also removes a session on its final (end-of-stream) request.
        self.streaming_reqs.discard(request.request_id)

    if (engine := self.reqs_in_flight.get(request.request_id)) is not None:
        # This is for streaming-input session affinity.
        return engine

    # Engines are in rank order.
    if (eng_index := request.data_parallel_rank) is None and (
        eng_index := get_late_interaction_engine_index(
            request.pooling_params, len(self.core_engines)
        )
    ) is None:
        current_counts = self.lb_engines
        # TODO use P2C alg for larger DP sizes
        num_engines = len(current_counts)
        min_score: float = sys.maxsize
        eng_index = 0
        for i in range(num_engines):
            # Start from client_index to help with balancing when engines
            # are empty.
            idx = (self.eng_start_index + i) % num_engines
            waiting, running, kv_cache_usage = current_counts[idx]
            # /-------------------- MetaX Modification --------------------\
            # A single frontend owns every in-flight request; an older
            # coordinator snapshot must not hide a newly freed slot.
            inflight = self.engine_inflight[self.core_engines[idx]]
            score: float = inflight
            # \-------------------- MetaX Modification --------------------/
            if waiting:
                # Waiting requests are penalized in proportion to KV cache
                # pressure: a queue on a KV-bound engine drains slowly, so
                # new requests should strongly prefer other engines. With
                # low KV usage the queue is transient (e.g. mid-burst) and
                # the penalty stays off, preserving exact round-robin.
                # Ramps from 0 at <=50% usage to 3x waiting at 100%.
                score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
            if score < min_score:
                min_score = score
                eng_index = idx
        # Increment local waiting count for better balancing between stats
        # updates from the coordinator (which happen every 100ms).
        current_counts[eng_index][0] += self.client_count
        # Rotate the scan start so that ties (equal scores, e.g. right
        # after a coordinator stats reset when engines look equally loaded)
        # don't systematically favor the same engine. This removes the
        # fixed tie-break bias without affecting load-aware decisions when
        # scores actually differ.
        self.eng_start_index = (self.eng_start_index + 1) % num_engines

    chosen_engine = self.core_engines[eng_index]
    # Record which engine is chosen for this request, to handle aborts.
    self.reqs_in_flight[request.request_id] = chosen_engine
    self.engine_inflight[chosen_engine] += 1
    return chosen_engine
