# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# -----------------------------------------------
# Note: Keep Step5 MTP draft packing inside the scheduled query range.
#
#       Step5 PD + async scheduling can hand ``_prepare_packed_inputs`` a
#       rejected-token count that is larger than the request's scheduled query
#       (observed 1026 on a 4-token decode row; the value matches unrelated
#       index metadata). ``_prepare_step_mtp_input_buffers_kernel`` then
#       derives a negative ``last_token_index`` and the device traps with
#       Xnack Error/ATU Fault(0x8).
#
#       Clamping changes only how the drafter packs its inputs. Step MTP drafts
#       are verified by the target model, so a wrong draft costs acceptance
#       rate and never changes the sampled output. The guard is installed only
#       for Step5 models; Step3.5 engines keep the upstream behaviour.
#
#       The stale count comes from the spec metadata itself: the host computes
#       ``cu_num_draft_tokens``/``logits_indices`` correctly (checked on host)
#       while the GPU tensor holds another step's values. ``async_tensor_h2d``
#       frees its pinned staging block right after queueing a non-blocking
#       copy, so a later step can overwrite the bytes before the DMA reads
#       them. This module also pins each staging block until its copy event
#       fires, which keeps the copies async and makes the metadata coherent.
#
# Affected versions: Step5 engines whose spec metadata can carry stale index
#                    arrays (PD + async scheduling).
#
# Remove at: the upstream metadata is proven coherent for Step5 PD.
# -----------------------------------------------

from __future__ import annotations


import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_INSTALLED = False


def _is_step5(config) -> bool:
    model_config = getattr(config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return False
    text_config = getattr(hf_config, "text_config", hf_config)
    return getattr(text_config, "model_type", None) == "step5"


def _clamp_num_rejected(
    num_rejected: torch.Tensor, common_attn_metadata
) -> torch.Tensor:
    """Bound per-request rejections to ``[0, query_len - 1]``."""
    num_reqs = int(common_attn_metadata.batch_size())
    if num_reqs <= 0:
        return num_rejected
    query_start_loc = common_attn_metadata.query_start_loc
    query_len = query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
    # At least the bonus token is kept, so the kernel always has a valid
    # ``last_token_index`` inside the scheduled query.
    upper = (query_len - 1).clamp_min(0).to(num_rejected.dtype)
    return torch.minimum(num_rejected[:num_reqs].clamp_min(0), upper)


def _install_safe_pinned_h2d() -> None:
    """Keep the pinned staging tensor alive until its H2D copy completes.

    ``async_tensor_h2d`` stages through a temporary pinned tensor and returns
    right after queueing a non-blocking copy. On Maca the host allocator can
    recycle that block before the DMA runs, so a later step's index array is
    written into this step's GPU tensor. The Step5 spec metadata is built this
    way (``cu_num_draft_tokens``, ``logits_indices``, ...) and a stale array
    turns into a negative/out-of-range index in the sampler or the MTP kernel.
    Holding the staging tensor until its event fires keeps the copy async.
    """
    import numpy as np
    import vllm.v1.worker.gpu_model_runner as gpu_model_runner
    from vllm.utils.torch_utils import PIN_MEMORY

    if getattr(gpu_model_runner.async_tensor_h2d, "_metax_safe_staging", False):
        return

    from contextvars import ContextVar
    from functools import wraps

    from vllm_metax.distributed.kv_transfer.step5_mooncake import is_step5_mooncake

    original_h2d = gpu_model_runner.async_tensor_h2d
    original_metadata = gpu_model_runner.GPUModelRunner._calc_spec_decode_metadata
    pending: list[tuple[torch.Tensor, torch.cuda.Event]] = []
    use_safe_staging = ContextVar("step5_mtp_safe_staging", default=False)

    @wraps(original_metadata)
    def calc_spec_decode_metadata(runner, *args, **kwargs):
        config = runner.vllm_config
        token = use_safe_staging.set(_is_step5(config) and is_step5_mooncake(config))
        try:
            return original_metadata(runner, *args, **kwargs)
        finally:
            use_safe_staging.reset(token)

    @wraps(original_h2d)
    def _safe_async_tensor_h2d(data, device=None, dtype=None, out=None):
        if not use_safe_staging.get() or out is not None or device is None:
            return original_h2d(data, device=device, dtype=dtype, out=out)
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data)
        if isinstance(data, torch.Tensor):
            staged = data.pin_memory() if PIN_MEMORY else data
        else:
            staged = torch.tensor(
                data, dtype=dtype, pin_memory=PIN_MEMORY, device="cpu"
            )
        if dtype is not None and staged.dtype != dtype:
            staged = staged.to(dtype)
        out = staged.to(device=device, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        pending.append((staged, event))
        while pending and pending[0][1].query():
            pending.pop(0)
        if len(pending) > 512:
            pending.pop(0)[1].synchronize()
        return out

    setattr(_safe_async_tensor_h2d, "_metax_safe_staging", True)
    gpu_model_runner.GPUModelRunner._calc_spec_decode_metadata = (
        calc_spec_decode_metadata
    )
    gpu_model_runner.async_tensor_h2d = _safe_async_tensor_h2d


def install_step5_mtp_guard() -> None:
    """Patch the shared Step MTP proposer once, for Step5 engines only."""
    global _INSTALLED
    _install_safe_pinned_h2d()
    if _INSTALLED:
        return

    from vllm.v1.spec_decode.step3p5 import Step3p5MTPProposer

    from vllm_metax.distributed.kv_transfer.step5_mooncake import is_step5_mooncake

    # NOTE(metax): vLLM 0.33 restructured Step3p5MTPProposer and no longer
    # packs the drafter inputs here, so the rejected-token clamp has no host
    # to attach to.
    original = getattr(Step3p5MTPProposer, "_prepare_packed_inputs", None)
    if original is None:
        logger.info(
            "Step5 MTP rejected-token guard skipped: host proposer has no "
            "_prepare_packed_inputs."
        )
        _INSTALLED = True
        return

    if getattr(original, "_metax_step5_guard", False):
        _INSTALLED = True
        return

    def _prepare_packed_inputs(
        self,
        target_token_ids,
        target_positions,
        next_token_ids,
        common_attn_metadata,
        num_rejected_tokens_gpu,
        history_slot_mapping,
        prefill_token_overrides,
    ):
        is_step5 = getattr(self, "_metax_is_step5", None)
        if is_step5 is None:
            is_step5 = _is_step5(getattr(self, "vllm_config", None))
            self._metax_is_step5 = is_step5
        if (
            is_step5
            and is_step5_mooncake(self.vllm_config)
            and num_rejected_tokens_gpu is not None
            and common_attn_metadata is not None
        ):
            num_rejected_tokens_gpu = _clamp_num_rejected(
                num_rejected_tokens_gpu, common_attn_metadata
            )
        return original(
            self,
            target_token_ids=target_token_ids,
            target_positions=target_positions,
            next_token_ids=next_token_ids,
            common_attn_metadata=common_attn_metadata,
            num_rejected_tokens_gpu=num_rejected_tokens_gpu,
            history_slot_mapping=history_slot_mapping,
            prefill_token_overrides=prefill_token_overrides,
        )

    setattr(_prepare_packed_inputs, "_metax_step5_guard", True)
    Step3p5MTPProposer._prepare_packed_inputs = _prepare_packed_inputs
    _INSTALLED = True
    logger.info("Installed the Step5 MTP rejected-token guard.")
