# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import os
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

if TYPE_CHECKING:
    VLLM_TARGET_DEVICE: str = "cuda"
    MAX_JOBS: str | None
    NVCC_THREADS: str | None
    VLLM_USE_PRECOMPILED: bool = False
    VLLM_TEST_USE_PRECOMPILED_NIGHTLY_WHEEL: bool = False
    CMAKE_BUILD_TYPE: str | None
    VERBOSE: bool = False
    USE_PRECOMPILED_KERNEL: bool = True
    VLLM_METAX_OPTIMIZED_DP_ALL2ALL: bool = True
    MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE: bool = True
    MACA_VLLM_ENABLE_FP32_ROUTER_GEMV: bool = True
    USE_VLLM_TRITON_EXPERT: bool = False
    VLLM_METAX_ENABLE_FA_SPLIT_FORWARD: bool = True
    VLLM_METAX_USE_FP8_WO_A: bool = True
    VLLM_METAX_USE_QUANT_MAIN_PROJ: bool = True
    VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK: bool = False
    VLLM_METAX_SUPPORTS_FP8: bool = False
    VLLM_METAX_USE_FLASHINFER_SAMPLER: bool = False
    VLLM_METAX_DISABLE_ASYNC_OUTPUT: bool = True
    VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING: bool = False
    VLLM_METAX_MASKED_INT8_MOE: bool = True
    VLLM_METAX_SOURCE_PACKED_MOE: bool = False
    VLLM_METAX_NATIVE_MASKED_ACT: bool = False
    VLLM_METAX_MOONCAKE_EARLY_READY: bool = True
    VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER: bool = True

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, neuron, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda"),
    # Maximum number of compilation jobs to run in parallel.
    # By default this is the number of CPUs
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # Number of threads to use for nvcc
    # By default this is 1.
    # If set, `MAX_JOBS` will be reduced to avoid oversubscribing the CPU.
    "NVCC_THREADS": lambda: os.getenv("NVCC_THREADS", None),
    # CMake build type
    # If not set, defaults to "Debug" or "RelWithDebInfo"
    # Available options: "Debug", "Release", "RelWithDebInfo"
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # If set, vllm will print verbose logs during installation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "VLLM_MCCL_SO_PATH": lambda: os.environ.get("VLLM_MCCL_SO_PATH", None),
    # when `VLLM_NCCL_SO_PATH` is not set, vllm will try to find the nccl
    # library file in the locations specified by `LD_LIBRARY_PATH`
    "LD_LIBRARY_PATH": lambda: os.environ.get("LD_LIBRARY_PATH", None),
    # if set, vllm-metax kernels would be imported from mcoplib and won't compile
    # during building
    "USE_PRECOMPILED_KERNEL": lambda: bool(
        int(os.environ.get("USE_PRECOMPILED_KERNEL", "1"))
    ),
    # ================== Runtime Env Vars ==================
    # Enable mctlass fused MoE kernels.
    "MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE": lambda: bool(
        int(os.getenv("MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE", "1"))
    ),
    # Bypass the slow MACA 3.10 FP32 single-token MoE router GEMM via Triton.
    # Set to 0 to retain the original GateLinear implementation.
    "MACA_VLLM_ENABLE_FP32_ROUTER_GEMV": lambda: bool(
        int(os.getenv("MACA_VLLM_ENABLE_FP32_ROUTER_GEMV", "1"))
    ),
    # if set, enable combine allreduce all2all
    "VLLM_METAX_OPTIMIZED_DP_ALL2ALL": lambda: bool(
        int(os.environ.get("VLLM_METAX_OPTIMIZED_DP_ALL2ALL", "1"))
    ),
    # if set, enable FA split forward into
    # prefill and decode for better latency
    # and memory usage during decoding
    "VLLM_METAX_ENABLE_FA_SPLIT_FORWARD": lambda: bool(
        int(os.environ.get("VLLM_METAX_ENABLE_FA_SPLIT_FORWARD", "1"))
    ),
    # if set, use fp8 wo_a
    "VLLM_METAX_USE_FP8_WO_A": lambda: bool(
        int(os.environ.get("VLLM_METAX_USE_FP8_WO_A", "1"))
    ),
    # if set, quant config of main_proj is set to default
    "VLLM_METAX_USE_QUANT_MAIN_PROJ": lambda: bool(
        int(os.environ.get("VLLM_METAX_USE_QUANT_MAIN_PROJ", "1"))
    ),
    # if set (default), force tf32_hc_prenorm_gemm to use mctlassEx backend;
    # set to 0 (with SUPPORTS_FP8=1) to fall back to torch.
    "VLLM_METAX_TF32_HC_PRENORM_GEMM_IMPL_MCTLASSEX": lambda: bool(
        int(os.environ.get("VLLM_METAX_TF32_HC_PRENORM_GEMM_IMPL_MCTLASSEX", "0"))
    ),
    # if set, enable sglang fused grouped topk ops on deepseek and kimi model
    "VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK", "0"))
    ),
    # if set, DeepGEMM helper kernels use the triton backend where the
    # platform supports FP8; otherwise fall back to the v0.29 tilelang /
    # mctlassEx path.
    "VLLM_METAX_SUPPORTS_FP8": lambda: bool(
        int(os.getenv("VLLM_METAX_SUPPORTS_FP8", "0"))
    ),
    # if set, enable upstream FlashInfer top-k/top-p sampler on Maca.
    # Defaults to the upstream env only when explicitly set; otherwise disabled.
    "VLLM_METAX_USE_FLASHINFER_SAMPLER": lambda: bool(
        int(
            os.getenv(
                "VLLM_METAX_USE_FLASHINFER_SAMPLER",
                os.getenv("VLLM_USE_FLASHINFER_SAMPLER", "0"),
            )
        )
    ),
    # if set, disable MRV2 asyc output stream
    "VLLM_METAX_DISABLE_ASYNC_OUTPUT": lambda: bool(
        int(os.environ.get("VLLM_METAX_DISABLE_ASYNC_OUTPUT", "1"))
    ),
    # Opt in to MACA queue balancing with MRV2 asynchronous output.
    "VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING": lambda: (
        os.environ.get("VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING", "0") == "1"
    ),
    # Wait for the local FULL replay before an uneven eager batch in multi-node DP.
    "VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER": lambda: (
        os.environ.get("VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER", "1") == "1"
    ),
    # =================== Debug Env Vars ==================
    # if set, use vllm's fused_moe implementation instead of maca's one for debugging and comparison
    "USE_VLLM_TRITON_EXPERT": lambda: bool(
        int(os.getenv("USE_VLLM_TRITON_EXPERT", "0"))
    ),
    # Enable masked MoE with per-token INT8 activations for both INT8 and INT4
    # weights by default. Set to 0 to disable it for both weight formats.
    "VLLM_METAX_MASKED_INT8_MOE": lambda: bool(
        int(os.environ.get("VLLM_METAX_MASKED_INT8_MOE", "1"))
    ),
    # if set, enable the source-packed INT8 MoE path: fused residual+RMSNorm+
    # INT8 quant+pack on the source rank, dispatching a packed INT8 carrier
    # instead of raw bf16 (see source_packed_dispatch.py). Requires
    # VLLM_METAX_MASKED_INT8_MOE=1. The legacy source
    # spelling remains an input alias; either old activation input enables it.
    "VLLM_METAX_SOURCE_PACKED_MOE": lambda: bool(
        int(os.environ.get("VLLM_METAX_SOURCE_PACKED_MOE", "0"))
    )
    or bool(int(os.environ.get("VLLM_METAX_W4A8_SOURCE_PACKED_MOE", "0"))),
    # if set, use mcoplib's native fused_silu_mul_dq_mask_quant kernel
    # (via masked_int8_moe.native_activation) instead of the Triton fallback
    # for the masked INT8 MoE SiLU+quant+pack step
    "VLLM_METAX_NATIVE_MASKED_ACT": lambda: bool(
        int(os.environ.get("VLLM_METAX_NATIVE_MASKED_ACT", "0"))
    ),
    # if set (on the Mooncake prefill instance), the P scheduler tells the P workers
    # "KV ready to send" directly over ZMQ instead of waiting for the next batch
    # Can optimize the chunk prefill latency for P-node once.
    # (see patch/performance/mooncake_early_ready.py)
    "VLLM_METAX_MOONCAKE_EARLY_READY": lambda: bool(
        int(os.environ.get("VLLM_METAX_MOONCAKE_EARLY_READY", "1"))
    ),
}


# end-env-vars-definition
def maybe_override_vllm_env(
    env_name: str, value: Any, reason: str | None, forced: bool = False
) -> None:
    """
    Override a vLLM environment variable at runtime.

    Args:
        env_key: environment variable name (e.g. "VLLM_USE_TRTLLM_ATTENTION")
                 or the callable from envs.environment_variables.
        value: new value. If None, the env var is removed from os.environ and
               the env resolver will return None.
    """
    from vllm import envs
    from vllm.logger import logger

    if not isinstance(env_name, str):
        raise TypeError("env_name must be a string")

    if env_name not in list(envs.environment_variables.keys()) and env_name not in list(
        environment_variables.keys()
    ):
        raise KeyError(f"{env_name} is not a recognized vLLM environment variable")

    logger.info(
        "vllm-metax would try to sets %s default to %s. Reason: %s",
        env_name,
        value,
        reason,
    )

    # Skip if it was manually set by user
    if ori_value := os.environ.get(env_name):
        logger.warning(
            "Detected %s was manually set to %s.",
            env_name,
            ori_value,
        )
        if not forced:
            logger.warning(
                "Not overriding %s to %s because it was manually set. "
                "If you want to override it, set `forced=True`.",
                env_name,
                value,
            )
            return

        logger.warning(
            "Forced override is enabled. Overriding %s to %s.",
            env_name,
            value,
        )

    # Replace the resolver with a callable that returns the desired value.
    envs.environment_variables[env_name] = lambda v=value: v

    # Update os.environ for code that reads it directly.
    if value is None:
        os.environ.pop(env_name, None)
    else:
        if isinstance(value, bool):
            os.environ[env_name] = "1" if value else "0"
        else:
            os.environ[env_name] = str(value)


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
