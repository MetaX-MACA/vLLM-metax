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
    USE_VLLM_TRITON_EXPERT: bool = False
    VLLM_METAX_ENABLE_FA_SPLIT_FORWARD: bool = True
    VLLM_METAX_USE_FP8_WO_A: bool = True
    VLLM_METAX_USE_QUANT_MAIN_PROJ: bool = True
    VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK: bool = False
    VLLM_METAX_USE_FLASHINFER_SAMPLER: bool = False
    VLLM_METAX_DISABLE_ASYNC_OUTPUT: bool = True
    VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING: bool = False
    VLLM_METAX_MASKED_INT8_MOE: bool = True
    VLLM_METAX_SOURCE_PACKED_MOE: bool = False
    VLLM_METAX_NATIVE_MASKED_ACT: bool = False
    VLLM_METAX_MOONCAKE_EARLY_READY: bool = True
    VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER: bool = True
    VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB: bool = False
    VLLM_METAX_QSA_C500_FAST_ATTN: bool = True

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, neuron, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower(),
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
    # if set, enable sglang fused grouped topk ops on deepseek and kimi model
    "VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK", "0"))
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
    # Enable masked MoE with per-token INT8 activations for INT8 and INT4
    # weights. Set to 0 to disable it for both weight formats.
    "VLLM_METAX_MASKED_INT8_MOE": lambda: bool(
        int(os.environ.get("VLLM_METAX_MASKED_INT8_MOE", "1"))
    ),
    # Opt in to source-ranked fused norm/quant/pack transport. The legacy
    # W4A8 spelling remains an input alias.
    "VLLM_METAX_SOURCE_PACKED_MOE": lambda: bool(
        int(os.environ.get("VLLM_METAX_SOURCE_PACKED_MOE", "0"))
    )
    or bool(int(os.environ.get("VLLM_METAX_W4A8_SOURCE_PACKED_MOE", "0"))),
    # Use mcoplib's native fused activation/quant/pack kernel when available.
    "VLLM_METAX_NATIVE_MASKED_ACT": lambda: bool(
        int(os.environ.get("VLLM_METAX_NATIVE_MASKED_ACT", "0"))
    ),
    # Notify Mooncake P workers as soon as a request becomes ready to send,
    # without waiting for the next batch metadata.
    "VLLM_METAX_MOONCAKE_EARLY_READY": lambda: bool(
        int(os.environ.get("VLLM_METAX_MOONCAKE_EARLY_READY", "1"))
    ),
    # Wait for a preceding FULL graph replay before submitting a non-FULL
    # (eager/PIECEWISE) DP batch. Keeps multi-node MCCL mixed graph/eager
    # submissions from overlapping a FULL replay's host/proxy work.
    "VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER": lambda: bool(
        int(os.environ.get("VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER", "1"))
    ),
    # Use exact in-flight base scores for internal DP routing with one frontend.
    "VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB": lambda: (
        os.environ.get("VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB", "0") == "1"
    ),
    # Use the MetaX C500-tuned BF16 QSA sparse attention kernels (grouped-token
    # FMA, reverse-tile MMA, and FlashAttention physical subpages) instead of
    # the generic Triton split-K kernel.
    "VLLM_METAX_QSA_C500_FAST_ATTN": lambda: bool(
        int(os.environ.get("VLLM_METAX_QSA_C500_FAST_ATTN", "1"))
    ),
    # =================== Debug Env Vars ==================
    # if set, use vllm's fused_moe implementation instead of maca's one for debugging and comparison
    "USE_VLLM_TRITON_EXPERT": lambda: bool(
        int(os.getenv("USE_VLLM_TRITON_EXPERT", "0"))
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
