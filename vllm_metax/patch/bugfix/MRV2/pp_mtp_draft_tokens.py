# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Under synchronous MRV2 pipeline parallelism, carry MTP drafts with the
#     batch that sampled them. Publish them after the scheduler applies that batch.
#
# Affected versions: vLLM v0.33.0 (4ba787ec9959).
#
# Remove at: Upstream publishes synchronous PP drafts with their sampled output.
# -----------------------------------------------------------------------------

# Synchronous PP2 with MTP=5 and a 32-token prompt. Time flows downward.
#
# Before the fix
# Scheduler                       EngineCore / PP queue        Last PP worker
#     |--- schedule prefill ----------->|--- execute prefill --------->|
#     |   computed=32, num_tokens=32    |                              |
#     |                                 |   enqueue sampling future   |
#     |                                 |--- post_step takes drafts ->|
#     |<-- publish 5 drafts ------------|<-- return 5 drafts ----------|
#     |   sampled token still queued    |                              |
#     |--- schedule 32 + 5 - 32 = 5 --->|--- execute 5 input rows ---->|
# The receiving runner requires 5 + 1 = 6 logits rows, so 5 >= 6 fails.
#
# With the fix
# Scheduler                       EngineCore / PP queue        Last PP worker
#     |--- schedule prefill ----------->|--- execute prefill --------->|
#     |                                 |<-- sampled token + drafts ---|
#     |<-- settle the queued batch -----|                              |
#     |   apply sampled token, len=33   |                              |
#     |   then publish 5 drafts         |                              |
#     |--- schedule 33 + 5 - 32 = 6 --->|--- execute 6 input rows ---->|
#
# The extra input row is the token sampled by the previous batch. Its
# logits verify the first draft, while the final draft row supplies the
# bonus-token distribution if all drafts are accepted.

from functools import wraps

from vllm.config import VllmConfig
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm_metax.patch.utils import patch

_DRAFTS_ATTR = "_metax_pp_mtp_draft_tokens"


def _uses_sync_pp_mtp(config: VllmConfig) -> bool:
    spec = config.speculative_config
    return (
        config.use_v2_model_runner
        and config.parallel_config.pipeline_parallel_size > 1
        and config.scheduler_config.async_scheduling is False
        and spec is not None
        and spec.method == "mtp"
    )


class _OutputWithDrafts(AsyncModelRunnerOutput):
    def __init__(self, output: AsyncModelRunnerOutput, drafts: DraftTokenIds) -> None:
        self.output = output
        self.drafts = drafts

    def get_output(self) -> ModelRunnerOutput:
        output = self.output.get_output()
        setattr(output, _DRAFTS_ATTR, self.drafts)
        return output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.output.get_kv_connector_output()


_original_sample_tokens = GPUModelRunner.sample_tokens
_original_post_step = EngineCore.post_step
_original_update_from_output = Scheduler.update_from_output


@patch("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.sample_tokens")
@wraps(_original_sample_tokens)
def sample_tokens(
    self: GPUModelRunner, grammar_output: GrammarOutput | None
) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
    output = _original_sample_tokens(self, grammar_output)
    if isinstance(output, AsyncModelRunnerOutput) and _uses_sync_pp_mtp(
        self.vllm_config
    ):
        drafts = self.take_draft_token_ids()
        if drafts is not None and any(drafts.draft_token_ids):
            return _OutputWithDrafts(output, drafts)
    return output


@patch("vllm.v1.engine.core", "EngineCore.post_step")
@wraps(_original_post_step)
def post_step(self: EngineCore, model_executed: bool) -> None:
    # Skip draft token process here since we are in sync mode
    if self.batch_queue is not None and _uses_sync_pp_mtp(self.vllm_config):
        return
    _original_post_step(self, model_executed)


@patch("vllm.v1.core.sched.scheduler", "Scheduler.update_from_output")
@wraps(_original_update_from_output)
def update_from_output(
    self: Scheduler,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[int, EngineCoreOutputs]:
    drafts: DraftTokenIds | None = getattr(model_runner_output, _DRAFTS_ATTR, None)
    if drafts is None:
        return _original_update_from_output(self, scheduler_output, model_runner_output)

    # The runner also reports proposals for intermediate prefill rows. Only
    # publish drafts whose sampled tokens advanced the active request.
    previous_output_counts = {
        req_id: request.num_output_tokens
        for req_id in drafts.req_ids
        if (request := self.requests.get(req_id)) is not None
        and request.num_stale_output_tokens == 0
    }
    outputs = _original_update_from_output(self, scheduler_output, model_runner_output)
    ready = DraftTokenIds(req_ids=[], draft_token_ids=[])
    for req_id, token_ids in zip(drafts.req_ids, drafts.draft_token_ids, strict=False):
        request = self.requests.get(req_id)
        previous_count = previous_output_counts.get(req_id)
        if (
            token_ids
            and request is not None
            and previous_count is not None
            and request.status == RequestStatus.RUNNING
            and request.num_in_flight_tokens == 0
            and request.num_output_tokens > previous_count
            and request.num_tokens == request.num_computed_tokens + 1
        ):
            ready.req_ids.append(req_id)
            ready.draft_token_ids.append(token_ids)
    if ready.req_ids:
        self.update_draft_token_ids(ready)
    return outputs
