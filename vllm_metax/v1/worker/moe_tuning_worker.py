# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MCTLASS calibration during the upstream worker's kernel warmup."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.worker_base import CompilationTimes

import vllm_metax.envs as envs
from vllm_metax.model_executor.layers.fused_moe.assignment_tuning import AssignmentTuner

logger = init_logger(__name__)


class MoeTuningWorker(Worker):
    _sampler: AssignmentTuner | None = None

    def compile_or_warm_up_model(self) -> CompilationTimes:
        cfg = self.vllm_config
        runner = self.model_runner
        sizes = cfg.compilation_config.decode_cudagraph_capture_request_sizes
        if not (
            sizes
            and envs.MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE
            and not envs.USE_VLLM_TRITON_EXPERT
            and cfg.kernel_config.enable_jit_warmup
            and cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and cfg.parallel_config.world_size_across_dp == 1
            and not cfg.parallel_config.enable_expert_parallel
            and cfg.lora_config is None
            and cfg.speculative_config is None
            and not cfg.model_config.enforce_eager
            and cfg.model_config.dtype == torch.bfloat16
            and not cfg.model_config.quantization
            and cfg.offload_config.uva.cpu_offload_gb == 0
            and cfg.offload_config.prefetch.offload_group_size == 0
            and not cfg.model_config.is_multimodal_model
            and not runner.is_pooling_model
            and not runner.is_encoder_decoder
            and runner.needs_cudagraph_capture()
        ):
            return super().compile_or_warm_up_model()

        self._sampler = AssignmentTuner(sizes)
        self._warmup_ids: set[str] = set()
        try:
            return super().compile_or_warm_up_model()
        finally:
            self._sampler = None
            self._warmup_ids.clear()

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        tuner = self._sampler
        if tuner is not None and tuner.collecting:
            batch = scheduler_output
            if batch.scheduled_new_reqs and not self._warmup_ids:
                # Upstream uses identical short prompts. Vary only synthetic
                # warmup inputs so routing isn't identical across all rows.
                for i, req in enumerate(batch.scheduled_new_reqs):
                    length = len(req.prefill_token_ids)
                    prompt = [
                        (i * length + j) % self.model_runner.vocab_size
                        for j in range(length)
                    ]
                    req.prompt_token_ids = req.prefill_token_ids = prompt
                    self._warmup_ids.add(req.req_id)
                with tuner.activate():
                    return super().execute_model(scheduler_output)
            elif (
                not batch.scheduled_new_reqs
                and batch.total_num_scheduled_tokens > 0
                and batch.total_num_scheduled_tokens
                == len(batch.scheduled_cached_reqs.req_ids)
                and self._warmup_ids.issuperset(batch.scheduled_cached_reqs.req_ids)
            ):
                try:
                    tuner.begin_decode()
                    with tuner.activate():
                        return super().execute_model(scheduler_output)
                finally:
                    tuner.collecting = False
        return super().execute_model(scheduler_output)

    @contextmanager
    def _get_cudagraph_capture_context(self) -> Iterator[None]:
        tuner = self._sampler
        self._sampler = None
        if tuner is None:
            with super()._get_cudagraph_capture_context():
                yield
            return
        tuner.tune()
        # Graphs reference the immutable indices by address, even after the
        # temporary graphs and all sample activations have been released.
        self._assignment_layouts = tuner.layouts
        with super()._get_cudagraph_capture_context(), tuner.activate():
            yield
        logger.info(
            "MCTLASS direct assignment sizes selected=%s captured=%s",
            sorted(tuner.selected),
            sorted(tuner.captured),
        )
