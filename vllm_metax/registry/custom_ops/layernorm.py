# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from functools import lru_cache
from importlib import import_module

import torch

from vllm import envs, ir
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated

from vllm_metax import envs as metax_envs


@lru_cache(maxsize=1)
def _gemma_rmsnorm_wave64():
    try:
        import_module("vllm_metax._C_gemma_rmsnorm_wave64")
    except ModuleNotFoundError as exc:
        if exc.name != "vllm_metax._C_gemma_rmsnorm_wave64":
            raise
        return None

    @torch.library.register_fake("_C_gemma_rmsnorm_wave64::gemma_rmsnorm")
    def fake(input, weight, residual=None):
        return (
            torch.empty_like(input),
            torch.empty_like(input) if residual is not None else None,
        )

    return torch.ops._C_gemma_rmsnorm_wave64.gemma_rmsnorm


def _use_gemma_rmsnorm_wave64(x, weight, residual, eps):
    if (
        envs.VLLM_BATCH_INVARIANT
        or torch.compiler.is_compiling()
        or x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 5120
        or not 1024 <= x.shape[0] <= 4096
        or weight.shape != (5120,)
        or eps != 1e-6
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if residual is not None and residual.shape != x.shape:
        return False
    args = (x, weight) if residual is None else (x, weight, residual)
    if not all(
        t.device == x.device
        and t.dtype == x.dtype
        and t.is_contiguous()
        and t.data_ptr() % 8 == 0
        for t in args
    ):
        return False
    op = ir.ops.rms_norm if residual is None else ir.ops.fused_add_rms_norm
    # Gemma's effective weight is FP32, which the vllm_c provider
    # rejects for BF16 inputs. Preserve any other configured provider.
    if not all(p in ("native", "vllm_c") for p in op.get_priority()):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return "C500" in props.name and props.warp_size == 64


@RMSNorm.register_oot
class MacaRMSNorm(RMSNorm):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@GemmaRMSNorm.register_oot
class MacaGemmaRMSNorm(GemmaRMSNorm):
    def forward_oot(self, x, residual=None):
        if (
            metax_envs.VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64
            and _use_gemma_rmsnorm_wave64(
                x, self.weight, residual, self.variance_epsilon
            )
        ):
            op = _gemma_rmsnorm_wave64()
            if op is not None:
                y, residual_out = op(x, self.weight, residual)
                return y if residual is None else (y, residual_out)
        return self.forward_cuda(x, residual)


@RMSNormGated.register_oot
class MacaRMSNormGated(RMSNormGated):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)
