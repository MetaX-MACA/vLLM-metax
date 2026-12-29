# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import importlib
import os
from collections.abc import Callable
from datetime import timedelta
from functools import cache, lru_cache, wraps
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypeVar

import torch
from torch.distributed import PrefixStore, ProcessGroup
from torch.distributed.distributed_c10d import is_nccl_available
from typing_extensions import ParamSpec

import vllm_metax.envs as mx_envs
import vllm.envs as envs
from vllm.logger import logger

from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm_metax.utils import import_pymxsml
from vllm_metax.utils.msprobe_debug import resolve_worker_cls


from vllm.platforms.interface import DeviceCapability, Platform, PlatformEnum
from vllm.utils.argparse_utils import FlexibleArgumentParser

# NOTE(metax): Native and MCOPLIB operators have different schemas; include the
# selected mode in vLLM's compile factors so their cached graphs cannot collide.
envs.environment_variables["USE_PRECOMPILED_KERNEL"] = mx_envs.environment_variables[
    "USE_PRECOMPILED_KERNEL"
]

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    VllmConfig = None
    CacheDType = None

_P = ParamSpec("_P")
_R = TypeVar("_R")

pymxsml = import_pymxsml()

# pytorch 2.5 uses cudnn sdpa by default, which will cause crash on some models
# see https://github.com/huggingface/diffusers/issues/9704 for details
# torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)


@lru_cache(maxsize=8)
def _cuda_device_count_stateless(cuda_visible_devices: str | None = None) -> int:
    """Get number of CUDA devices, caching based on the value of CUDA_VISIBLE_DEVICES
    at the time of call.

    This should be used instead of torch.accelerator.device_count() unless
    CUDA_VISIBLE_DEVICES has already been set to the desired value.

    # This can be removed and simply replaced with torch.cuda.get_device_count
    # after https://github.com/pytorch/pytorch/pull/122815 is released."""
    # Note: cuda_visible_devices is not used, but we keep it as an argument for
    # LRU Cache purposes.

    # Code below is based on
    # https://github.com/pytorch/pytorch/blob/
    # c1cd946818442aca8c7f812b16d187ce1586c3bc/
    # torch/cuda/__init__.py#L831C1-L831C17
    import torch.cuda

    if not torch.cuda._is_compiled():
        return 0
    raw_count = torch.cuda._device_count_nvml()
    r = torch._C._cuda_getDeviceCount() if raw_count < 0 else raw_count
    return r


@cache
def _get_backend_priorities(
    use_mla: bool,
    device_capability: DeviceCapability,
    num_heads: int | None = None,
    kv_cache_dtype: "CacheDType | None" = None,
    use_non_causal: bool = False,
    head_size: int | None = None,
    use_mm_prefix: bool = False,
) -> list[AttentionBackendEnum]:
    """Get backend priorities with lazy import to avoid circular dependency."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    if use_mla:
        return [
            AttentionBackendEnum.FLASHMLA,
            AttentionBackendEnum.TRITON_MLA,
            # AttentionBackendEnum.CUTLASS_MLA,
            # AttentionBackendEnum.FLASHINFER_MLA,
            # AttentionBackendEnum.FLASH_ATTN_MLA,
            AttentionBackendEnum.FLASHMLA_SPARSE,
        ]
    else:
        return [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.FLASHINFER,
            AttentionBackendEnum.FLEX_ATTENTION,
            AttentionBackendEnum.TURBOQUANT,
        ]


def _backend_cls_path(backend_cls: type["AttentionBackend"]) -> str:
    module, qualname = backend_cls.full_cls_name()
    return f"{module}.{qualname}"


class _BackendCandidate(NamedTuple):
    backend_class: type["AttentionBackend"]
    backend: AttentionBackendEnum
    priority: int


def with_mxsml_context(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        pymxsml.nvmlInit()
        try:
            return fn(*args, **kwargs)
        finally:
            pymxsml.nvmlShutdown()

    return wrapper


class MacaPlatformBase(Platform):
    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str:
        from vllm_metax.models.step5 import is_step5_model

        if is_step5_model(vllm_config):
            return "vllm_metax.models.step5.kv_cache_config.Step5KVCacheConfigBuilder"
        return "vllm_metax.v1.core.kv_cache_config_builder.MacaKVCacheConfigBuilder"

    _enum = PlatformEnum.OOT
    device_name: str = "maca"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"
    ray_device_key: str = "GPU"
    dist_backend: str = "nccl"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    ]

    supported_quantization: list[str] = [
        "auto_awq",
        "awq",
        "auto_gptq",
        "gptq",
        "compressed-tensors",
        "compressed_tensors",  # This is `_` version of `-`
        "moe_wna16",
        "gguf",
        "mxfp8",
        "modelopt_mxfp8",
        # Registration is independent of the executing device. Reject unsupported
        # hardware in verify_quantization before constructing the model.
        "fp8",
        "deepseek_v4_fp8",
        "mxfp4",
    ]

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        torch.cuda.set_device(device)
        # With this trick we can force the device to be set eagerly
        # see https://github.com/pytorch/pytorch/issues/155668
        # for why and when it is needed
        _ = torch.zeros(1, device=device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    @classmethod
    def get_cuda_runtime_major(cls) -> int:
        """Major `torch.version.cuda` version, or `0` if undetermined."""
        major = (torch.version.cuda or "0").split(".", 1)[0]
        return int(major) if major.isdigit() else 0

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        raise NotImplementedError

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        raise NotImplementedError

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        raise NotImplementedError

    def is_cuda_alike(self) -> bool:
        return True

    def is_maca(self) -> bool:
        assert self.is_out_of_tree()
        return True

    def is_sleep_mode_available(cls) -> bool:
        return True

    def is_cumem_allocator_available(self) -> bool:
        try:
            from vllm_metax.device_allocator.cumem import cumem_available
        except ImportError:
            return False

        return cumem_available

    @classmethod
    def is_fully_connected(cls, device_ids: list[int]) -> bool:
        raise NotImplementedError

    @classmethod
    def log_warnings(cls):
        pass

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return True

    @classmethod
    def is_device_capability_family(
        cls,
        capability: int,
        device_id: int = 0,
    ) -> bool:
        """
        Maca does not support devicee capability (at current)
        """
        return False

    @classmethod
    def import_kernels(cls) -> None:
        """Import any platform-specific C kernels."""
        try:
            if mx_envs.USE_PRECOMPILED_KERNEL:
                import mcoplib._C  # noqa: F401
            else:
                import vllm_metax._C_stable_libtorch  # noqa: F401
        except ImportError as e:
            # NOTE(metax): An explicit source build must not continue with an
            # absent or incompatible native extension.
            if not mx_envs.USE_PRECOMPILED_KERNEL:
                raise ImportError(
                    "USE_PRECOMPILED_KERNEL=0 requires a working "
                    "vllm_metax._C_stable_libtorch source build"
                ) from e
            logger.warning(
                "Failed to import  _C: %r with USE_PRECOMPILED_KERNEL=%s",
                e,
                mx_envs.USE_PRECOMPILED_KERNEL,
            )

        try:
            if mx_envs.USE_PRECOMPILED_KERNEL:
                import mcoplib._moe_C  # noqa: F401
            else:
                import vllm_metax._moe_C_stable_libtorch  # noqa: F401
        except ImportError as e:
            if not mx_envs.USE_PRECOMPILED_KERNEL:
                raise ImportError(
                    "USE_PRECOMPILED_KERNEL=0 requires a working "
                    "vllm_metax._moe_C_stable_libtorch source build"
                ) from e
            logger.warning(
                "Failed to import _moe_C: %r with USE_PRECOMPILED_KERNEL=%s",
                e,
                mx_envs.USE_PRECOMPILED_KERNEL,
            )

        try:
            if (
                mx_envs.USE_PRECOMPILED_KERNEL
                and mx_envs.VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK
            ):
                import mcoplib.sgl_kernel  # noqa: F401
        except ImportError as e:
            logger.warning(
                "Failed to import sgl_kernel: %r with VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK=%s",
                e,
                mx_envs.VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK,
            )

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        # Config Override
        parallel_config = vllm_config.parallel_config
        compilation_config = vllm_config.compilation_config
        model_config = vllm_config.model_config

        if (
            parallel_config.prefill_context_parallel_size > 1
            and parallel_config.data_parallel_size > 1
        ):
            raise ValueError("PCP does not support data parallelism on CUDA yet.")

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = resolve_worker_cls(
                vllm_config.additional_config,
                model_config.enforce_eager if model_config is not None else None,
            )
            if (
                mx_envs.VLLM_METAX_ENABLE_MOE_ASSIGNMENT_TUNING
                and parallel_config.worker_cls == "vllm.v1.worker.gpu_worker.Worker"
                and model_config is not None
                and not model_config.enforce_eager
                and model_config.is_moe
            ):
                parallel_config.worker_cls = (
                    "vllm_metax.v1.worker.moe_tuning_worker.MoeTuningWorker"
                )

        # --------------------------------------------------------
        # Note: model_config may be None during testing
        if (
            model_config is not None
            and model_config.is_mm_prefix_lm
            and model_config.hf_config.model_type == "gemma4"
        ):
            logger.warning(
                "Forcing disable mm_prefix for gemma4 "
                "since we don't support multimodal-bidirectional "
                "attention."
            )
            model_config.is_mm_prefix_lm = False
            # if attention_config:= vllm_config.attention_config:
            #     attention_config.backend = AttentionBackendEnum.FLASH_ATTN

        # -------------------------------------------------------
        # switch cumem to macamem for Maca platform
        if model_config is not None and model_config.sleep_mode_backend == "cumem":
            logger.info(
                "Switching sleep_mode_backend from 'cumem' to 'macamem' for Maca platform"
            )
            model_config.sleep_mode_backend = "macamem"

        # -------------------------------------------------------
        # Append sparse attention op for Maca platform
        if compilation_config is not None:
            compilation_config._attention_ops.append("vllm::mx_sparse_attn_indexer")
            compilation_config._attention_ops.append(
                "vllm::mx_sparse_attn_indexer_bf16"
            )
            compilation_config._attention_ops.append(
                "vllm::mx_sparse_attn_indexer_int8"
            )
            compilation_config._attention_ops.append("vllm::mx_deepseek_v4_attention")

        from vllm_metax.models.step5 import is_step5_model

        if is_step5_model(vllm_config):
            from vllm_metax.models.step5.config import configure_step5

            configure_step5(vllm_config)

        # -------------------------------------------------------
        # Disable cascade attention for Maca platform currently
        if vllm_config.model_config is not None:
            vllm_config.model_config.disable_cascade_attn = True

        # -------------------------------------------------------
        # Force MLAPrefill to FLASH_ATTN
        if attention_config := vllm_config.attention_config:
            attention_config.mla_prefill_backend = MLAPrefillBackendEnum.FLASH_ATTN

        # -------------------------------------------------------
        # Append H=hidden_size at runtime (once model config is available)
        # Base configs dir (no H here; H is appended at runtime once model is known)
        _fused_moe_mod = importlib.import_module(
            "vllm_metax.model_executor.layers.fused_moe.fused_moe"
        )
        if _fused_moe_mod.__file__ is None:
            raise RuntimeError("Unable to locate the fused_moe module")
        _FUSED_MOE_CONFIGS_DIR = (
            Path(_fused_moe_mod.__file__).resolve().parent / "configs"
        )

        if model_config is not None:
            hidden_size = model_config.get_hidden_size()
            assert hidden_size > 0, (
                "Failed to infer hidden_size from model_config (multimodal?)"
            )

            tuned_dir_with_h = os.path.join(
                str(_FUSED_MOE_CONFIGS_DIR), f"H={hidden_size}"
            )
            mx_envs.maybe_override_vllm_env(
                "VLLM_TUNED_CONFIG_FOLDER",
                tuned_dir_with_h,
                f"set FusedMoE tuned config dir by hidden_size={hidden_size}",
            )

        # -------------------------------------------------------
        # NOTE(metax): CUDA vendor warmups are unavailable on MACA. Preserve the
        # target/user JIT warmup setting, including enforce_eager normalization.
        if kernel_config := vllm_config.kernel_config:
            kernel_config.enable_jit_warmup = True
            kernel_config.enable_cutedsl_warmup = False
            kernel_config.enable_flashinfer_autotune = False

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.max_memory_allocated(device)

    @classmethod
    def get_valid_backends(
        cls,
        device_capability: DeviceCapability,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> tuple[
        list[_BackendCandidate],
        dict["AttentionBackendEnum", tuple[int, list[str]]],
    ]:
        valid_backends_priorities = []
        invalid_reasons: dict[AttentionBackendEnum, tuple[int, list[str]]] = {}

        backend_priorities = _get_backend_priorities(
            use_mla=attn_selector_config.use_mla,
            device_capability=device_capability,
            num_heads=num_heads,
            kv_cache_dtype=attn_selector_config.kv_cache_dtype,
            use_non_causal=attn_selector_config.use_non_causal,
            head_size=attn_selector_config.head_size,
            use_mm_prefix=attn_selector_config.use_mm_prefix,
        )
        for priority, backend in enumerate(backend_priorities):
            try:
                backend_class = backend.get_class()
                invalid_reasons_i = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except (ImportError, OSError) as e:
                logger.debug(
                    "Attention backend %s is unavailable", backend.name, exc_info=True
                )
                invalid_reasons_i = [f"{type(e).__name__}: {e}"]
            if invalid_reasons_i:
                invalid_reasons[backend] = (priority, invalid_reasons_i)
            else:
                valid_backends_priorities.append(
                    _BackendCandidate(backend_class, backend, priority)
                )

        return valid_backends_priorities, invalid_reasons

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum | None",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        device_capability = cls.get_device_capability()
        assert device_capability is not None

        # First try checking just the selected backend, if there is one.
        if selected_backend is not None:
            try:
                backend_class = selected_backend.get_class()
                invalid_reasons = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except (ImportError, OSError) as e:
                raise ValueError(
                    f"Selected backend {selected_backend} is not valid for "
                    f"this configuration. Reason: [{type(e).__name__}: {e}]"
                ) from e
            if invalid_reasons:
                raise ValueError(
                    f"Selected backend {selected_backend} is not valid for "
                    f"this configuration. Reason: {invalid_reasons}"
                )
            else:
                logger.info("Using %s backend.", selected_backend)
                return _backend_cls_path(backend_class)

        # No selected backend or the selected backend is invalid,
        # so we try finding a valid backend.
        valid_backends_priorities, all_invalid_reasons = cls.get_valid_backends(
            device_capability=device_capability,
            attn_selector_config=attn_selector_config,
            num_heads=num_heads,
        )
        reasons_str = (
            "{"
            + ", ".join(
                f"{backend.name}: [{', '.join(reasons)}]"
                for backend, (_, reasons) in all_invalid_reasons.items()
            )
            + "}"
        )
        config_str = attn_selector_config.__repr__()
        logger.debug_once(
            f"Some attention backends are not valid for {cls.device_name} with "
            f"{config_str}. Reasons: {reasons_str}."
        )
        if len(valid_backends_priorities) == 0:
            raise ValueError(
                f"No valid attention backend found for {cls.device_name} "
                f"with {config_str}. Reasons: {reasons_str}."
            )

        # We have found some valid backends. Select the one with the
        # highest priority.
        logger.info(
            "Valid backends: %s",
            [candidate.backend.name for candidate in valid_backends_priorities],
        )
        selected_candidate = min(
            valid_backends_priorities,
            key=lambda candidate: candidate.priority,
        )
        selected_backend_class = selected_candidate.backend_class
        selected_backend = selected_candidate.backend
        selected_priority = selected_candidate.priority

        # If the user specified --block-size (but not --attention-backend),
        # check whether that constraint precluded any higher-priority backends.
        if attn_selector_config.block_size is not None:
            excluded = [
                backend
                for backend, (priority, reasons) in all_invalid_reasons.items()
                if priority < selected_priority
                and reasons == ["block_size not supported"]
            ]
            if excluded:
                names = ", ".join(b.name for b in excluded)
                logger.warning(
                    "--block-size %d precluded higher-priority backend(s) "
                    "%s. Using %s instead, which may result in reduced "
                    "performance. Consider removing --block-size to "
                    "auto-select the optimal block size.",
                    attn_selector_config.block_size,
                    names,
                    selected_backend.name,
                )
        logger.debug_once(
            "Using %s attention backend out of potential backends: %s.",
            selected_backend.name,
            "["
            + ", ".join(
                f"'{candidate.backend.name}'" for candidate in valid_backends_priorities
            )
            + "]",
        )

        return _backend_cls_path(selected_backend_class)

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        return [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention. "
                f"Supported backends are: {cls.get_supported_vit_attn_backends()}"
            )
            logger.debug_once(f"Using backend {backend} for vit attention")
            return backend

        # TODO(Hank) Need to check which is better between
        # TORCH_SDPA and FLASH_ATTN on Maca platform
        from vllm_metax.v1.attention.backends.fa_utils import get_flash_attn_version

        backend_class = AttentionBackendEnum.FLASH_ATTN.get_class()
        if (
            backend_class.supports_head_size(head_size)
            and backend_class.supports_dtype(dtype)
            and get_flash_attn_version(head_size=head_size) is not None
        ):
            return AttentionBackendEnum.FLASH_ATTN
        else:
            logger.error(
                "Fallback to Backend TORCH_SDPA as vit_attn_backend since head_size or dtype is "
                "not supported on FLASH_ATTN."
            )
            return AttentionBackendEnum.TORCH_SDPA

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_metax.distributed.device_communicators.cuda_communicator.MacaCommunicator"  # noqa

    @classmethod
    def supports_fp8(cls) -> bool:
        return cls.has_device_capability(89)

    @classmethod
    def verify_quantization(cls, quant: str) -> None:
        super().verify_quantization(quant)
        if quant in {"fp8", "deepseek_v4_fp8"} and not cls.supports_fp8():
            capability = cls.get_device_capability()
            raise ValueError(
                f"{quant} quantization requires MetaX FP8 support "
                f"(device capability >= 8.9), but got {capability}."
            )

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        return False

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        return "vllm.compilation.cuda_graph.CUDAGraphWrapper"

    @classmethod
    def is_current_stream_capturing(cls) -> bool:
        return torch.cuda.is_current_stream_capturing()

    @classmethod
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: PrefixStore,
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> ProcessGroup:
        assert is_nccl_available()
        pg: ProcessGroup = ProcessGroup(
            prefix_store,
            group_rank,
            group_size,
        )
        from torch.distributed.distributed_c10d import ProcessGroupNCCL

        backend_options = ProcessGroupNCCL.Options()
        backend_options._timeout = timeout

        backend_class = ProcessGroupNCCL(
            prefix_store, group_rank, group_size, backend_options
        )
        backend_type = ProcessGroup.BackendType.NCCL
        device = torch.device("cuda")
        pg._set_default_backend(backend_type)
        backend_class._set_sequence_number_for_group()

        pg._register_backend(device, backend_type, backend_class)
        return pg

    @classmethod
    def device_count(cls) -> int:
        return _cuda_device_count_stateless(envs.CUDA_VISIBLE_DEVICES)

    @classmethod
    def check_if_supports_dtype(cls, torch_dtype: torch.dtype):
        if torch_dtype == torch.float8_e4m3fn or torch_dtype == torch.float8_e5m2:  # noqa
            raise ValueError("FP8 is not supported on GPUs ")

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache on GPU."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.to(dst_cache.device)

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from GPU to host (CPU)."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.cpu()

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def support_deep_gemm(cls) -> bool:
        return True

    @classmethod
    @cache
    def is_integrated_gpu(cls, device_id: int | None = 0) -> bool:
        return bool(torch.cuda.get_device_properties(device_id).is_integrated)

    @classmethod
    def num_compute_units(cls, device_id=0) -> int:
        return torch.cuda.get_device_properties(device_id).multi_processor_count

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        return True

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: VllmConfig
    ) -> "IrOpPriorityConfig":
        from vllm.config.compilation import CompilationMode
        from vllm.config.kernel import IrOpPriorityConfig

        # Native used by default when compiling,
        # use vllm_c kernels where available when no codegen
        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE  # noqa: F841

        # TODO(metax): need to check native accuracy problem
        # default = ["native"] if using_inductor else ["vllm_c", "native"]
        default = ["vllm_c", "native"]

        # Use oink if enabled for rms_norm
        # TODO(Laurawly/luka): remove this env var,
        #  users can just use IR op priority directly
        rms_norm = default
        if envs.VLLM_USE_OINK_OPS:
            rms_norm = ["oink"] + default

        return IrOpPriorityConfig.with_default(
            default,
            rms_norm=rms_norm,
            fused_add_rms_norm=rms_norm,
            gelu_and_mul_sparse=["triton", "native"],
        )

    @classmethod
    def pre_register_and_update(
        cls, parser: FlexibleArgumentParser | None = None
    ) -> None:
        """Pre-register and update Maca platform."""
        if parser is not None:
            parser.set_defaults(async_scheduling=False)

    @classmethod
    def validate_environ(cls, hard_fail: bool) -> None:
        """Validate upstream and MetaX environment variables."""
        from vllm_metax.models.step5.envs import environment_variables as step5_envs

        known_variables = envs.environment_variables.keys() | set(
            mx_envs.environment_variables
        )
        known_variables.update(step5_envs)
        for name, value in os.environ.items():
            if name == "VLLM_USE_V2_MODEL_RUNNER":
                if value != "1":
                    raise ValueError(
                        f"VLLM_USE_V2_MODEL_RUNNER={value} is no longer supported: "
                        "Model Runner V1 has been removed. Unset this variable."
                    )
                logger.warning(
                    "VLLM_USE_V2_MODEL_RUNNER=1 is redundant and can be unset: "
                    "Model Runner V1 has been removed."
                )
                continue
            if hint := envs.removed_environment_variables.get(name):
                raise ValueError(f"{name} has been removed. {hint}")
            if name.startswith("VLLM_") and name not in known_variables:
                if hard_fail:
                    raise ValueError(
                        f"Unknown vLLM environment variable detected: {name}"
                    )
                logger.warning("Unknown vLLM environment variable detected: %s", name)


# NVML utils
# Note that NVML is not affected by `CUDA_VISIBLE_DEVICES`,
# all the related functions work on real physical device ids.
# the major benefit of using NVML is that it will not initialize CUDA
class MxsmlMacaPlatform(MacaPlatformBase):
    @classmethod
    @cache
    @with_mxsml_context
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        try:
            physical_device_id = cls.device_id_to_physical_device_id(device_id)
            isa_version = pymxsml.mxSmlGetDeviceIsaVersion(physical_device_id)
            if isa_version >= 16:
                major, minor = 8, 9
            elif 15 <= isa_version < 16:
                major, minor = 8, 6
            elif 10 <= isa_version < 11:
                major, minor = 8, 0
            else:
                return None
            return DeviceCapability(major=major, minor=minor)
        except RuntimeError:
            return None

    @classmethod
    @with_mxsml_context
    def has_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        try:
            return super().has_device_capability(capability, device_id)
        except RuntimeError:
            return False

    @classmethod
    @with_mxsml_context
    def get_device_name(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        return cls._get_physical_device_name(physical_device_id)

    @classmethod
    @with_mxsml_context
    def get_device_uuid(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        handle = pymxsml.nvmlDeviceGetHandleByIndex(physical_device_id)
        return pymxsml.nvmlDeviceGetUUID(handle)

    @classmethod
    @with_mxsml_context
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        handle = pymxsml.nvmlDeviceGetHandleByIndex(physical_device_id)
        try:
            return int(pymxsml.nvmlDeviceGetMemoryInfo(handle).total)
        except pymxsml.NVMLError:
            return int(torch.cuda.get_device_properties(device_id).total_memory)

    @classmethod
    @with_mxsml_context
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        """
        query if the set of gpus are fully connected by nvlink (1 hop)
        """
        handles = [pymxsml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i < j:
                    try:
                        p2p_status = pymxsml.nvmlDeviceGetP2PStatus(
                            handle,
                            peer_handle,
                            pymxsml.NVML_P2P_CAPS_INDEX_NVLINK,
                        )
                        if p2p_status != pymxsml.NVML_P2P_STATUS_OK:
                            return False
                    except pymxsml.NVMLError:
                        logger.exception(
                            "NVLink detection failed. This is normal if"
                            " your machine has no NVLink equipped."
                        )
                        return False
        return True

    @classmethod
    def _get_physical_device_name(cls, device_id: int = 0) -> str:
        handle = pymxsml.nvmlDeviceGetHandleByIndex(device_id)
        return pymxsml.nvmlDeviceGetName(handle)

    @classmethod
    @with_mxsml_context
    def get_device_numa_node(cls, device_id: int = 0) -> int | None:
        """Get the NUMA node ID for a GPU device."""
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        handle = pymxsml.nvmlDeviceGetHandleByIndex(physical_device_id)

        try:
            numa_node = pymxsml.nvmlDeviceGetNumaNodeId(handle)
            if cls._numa_node_has_cpus(numa_node):
                return numa_node
            # On non-CDMM Grace-Blackwell systems (e.g. GB200), each GPU's HBM
            # is a separate NUMA node with no CPUs.  Fall through to
            # CPU-affinity-based detection to find the nearest CPU node.
            logger.debug(
                "NUMA node %d for GPU %d has no CPUs (non-CDMM topology), "
                "falling back to CPU-affinity-based detection",
                numa_node,
                device_id,
            )
        except Exception:
            pass

        try:
            cpu_ids = cls._get_device_cpu_affinity(handle)
            if cpu_ids:
                numa_node = cls._get_numa_node_for_cpu(cpu_ids[0])
                if numa_node is not None:
                    logger.debug(
                        "Determined NUMA node %d for GPU %d via CPU affinity",
                        numa_node,
                        device_id,
                    )
                    return numa_node
        except Exception as e:
            logger.warning("Failed to get NUMA node for GPU %d: %s", device_id, e)

        return None

    @classmethod
    def _numa_node_has_cpus(cls, node_id: int) -> bool:
        """Check whether a NUMA node has any CPUs assigned to it."""
        from pathlib import Path

        cpulist_file = Path(f"/sys/devices/system/node/node{node_id}/cpulist")
        try:
            return cpulist_file.read_text().strip() != ""
        except (OSError, ValueError):
            return False

    @classmethod
    def _get_device_cpu_affinity(cls, handle) -> list[int]:
        """Get the list of CPU IDs associated with a GPU via NVML."""
        cpu_count = os.cpu_count()
        if cpu_count is None:
            return []

        cpu_set_size = (cpu_count + 63) // 64
        cpu_affinity_mask = pymxsml.nvmlDeviceGetCpuAffinity(handle, cpu_set_size)

        cpu_ids = []
        for i, mask in enumerate(cpu_affinity_mask):
            for bit in range(64):
                cpu_id = i * 64 + bit
                if cpu_id >= cpu_count:
                    break
                if mask & (1 << bit):
                    cpu_ids.append(cpu_id)
        return cpu_ids

    @classmethod
    def _get_numa_node_for_cpu(cls, cpu_id: int) -> int | None:
        """Determine which NUMA node a CPU belongs to."""
        from pathlib import Path

        node_path = Path("/sys/devices/system/node")
        if not node_path.exists():
            return None

        for node_dir in node_path.iterdir():
            if not node_dir.name.startswith("node"):
                continue
            try:
                node_id = int(node_dir.name[4:])
                cpulist_file = node_dir / "cpulist"
                if cpulist_file.exists():
                    cpulist = cpulist_file.read_text().strip()
                    if cls._cpu_in_cpulist(cpu_id, cpulist):
                        return node_id
            except (ValueError, OSError):
                continue
        return None

    @classmethod
    def _cpu_in_cpulist(cls, cpu_id: int, cpulist: str) -> bool:
        """Check if a CPU ID is in a cpulist string such as '0-3,8-11'."""
        for part in cpulist.split(","):
            part = part.strip()
            if "-" in part:
                start, end = part.split("-", 1)
                if int(start) <= cpu_id <= int(end):
                    return True
            elif part.isdigit() and int(part) == cpu_id:
                return True
        return False

    @classmethod
    @with_mxsml_context
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        """Get NUMA nodes for all visible GPU devices."""
        try:
            numa_nodes = []
            for device_id in range(cls.device_count()):
                numa_node = cls.get_device_numa_node(device_id)
                if numa_node is None:
                    logger.warning(
                        "Could not detect NUMA node for GPU %d, "
                        "disabling automatic NUMA binding",
                        device_id,
                    )
                    return None
                numa_nodes.append(numa_node)
            return numa_nodes
        except Exception as e:
            logger.warning("Failed to get NUMA nodes for GPUs: %s", e)
            return None

    @classmethod
    @with_mxsml_context
    def get_all_gpu_pci_bus_ids(cls) -> dict[int, str]:
        """Query NVML for GPU index -> PCI bus ID mapping."""
        out: dict[int, str] = {}
        for idx in range(pymxsml.nvmlDeviceGetCount()):
            handle = pymxsml.nvmlDeviceGetHandleByIndex(idx)
            pci_info = pymxsml.nvmlDeviceGetPciInfo(handle)
            bus_id = pci_info.busId
            if isinstance(bus_id, bytes):
                bus_id = bus_id.decode("utf-8")
            out[idx] = bus_id.rstrip("\x00")
        if not out:
            raise RuntimeError("NVML returned no GPU PCI bus ID rows")
        return out

    @classmethod
    @with_mxsml_context
    def log_warnings(cls):
        device_ids: int = pymxsml.nvmlDeviceGetCount()
        if device_ids > 1:
            device_names = [cls._get_physical_device_name(i) for i in range(device_ids)]
            if (
                len(set(device_names)) > 1
                and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            ):
                logger.warning(
                    "Detected different devices in the system: %s. Please"
                    " make sure to set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to "
                    "avoid unexpected behavior.",
                    ", ".join(device_names),
                )


class NonMxsmlMacaPlatform(MacaPlatformBase):
    @classmethod
    @cache
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.cuda.get_device_name(device_id)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        device_props = torch.cuda.get_device_properties(device_id)
        return device_props.total_memory

    @classmethod
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        logger.exception(
            "MetaXLink detection not possible, as context support was"
            " not found. Assuming no MetaXLink available."
        )
        return False

    @classmethod
    def get_device_numa_node(cls, device_id: int = 0) -> int | None:
        return None

    @classmethod
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        return None


# Autodetect either NVML-enabled or non-NVML platform
# based on whether NVML is available.
mxsml_available = False
try:
    try:
        pymxsml.nvmlInit()
        mxsml_available = True
    except Exception:
        # On Jetson, NVML is not supported.
        mxsml_available = False
finally:
    if mxsml_available:
        pymxsml.nvmlShutdown()

MacaPlatform = MxsmlMacaPlatform if mxsml_available else NonMxsmlMacaPlatform
MacaPlatform.log_warnings()


# --------------------------------------------------
# Note: Put all env Override here for Maca platform
mx_envs.maybe_override_vllm_env(
    "VLLM_USE_FLASHINFER_SAMPLER",
    mx_envs.VLLM_METAX_USE_FLASHINFER_SAMPLER,
    "controlled by VLLM_METAX_USE_FLASHINFER_SAMPLER; disabled by default",
)
mx_envs.maybe_override_vllm_env(
    "VLLM_ENGINE_READY_TIMEOUT_S", 7200, "set timeout to 7200s for model loading"
)

mx_envs.maybe_override_vllm_env(
    "VLLM_FLOAT32_MATMUL_PRECISION",
    "high",
    "set float32 matmul precision to high for better performance on Maca platform",
)

mx_envs.maybe_override_vllm_env(
    "VLLM_USE_DEEP_GEMM_E8M0",
    False,
    "USE_DEEP_GEMM_E8M0 default to false on Maca platform",
)

mx_envs.maybe_override_vllm_env(
    "VLLM_DEEP_GEMM_WARMUP",
    "skip",
    "Skip deep gemm warmup on Maca platform to avoid potential issues with some models",
)

mx_envs.maybe_override_vllm_env(
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
    True,
    "Disabling MoE shared_experts cuda stream on Maca",
)

mx_envs.maybe_override_vllm_env(
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
    False,
    "disable CUDA graph memory estimate in the KV cache budget on Maca platform",
)

mx_envs.maybe_override_vllm_env(
    "VLLM_TRITON_USE_TD",
    False,
    "disable Triton tensor descriptor on Maca platform",
)

# --------------------------------------------------
# Note: vllm_metax currently does not support third-party
#       Triton kernels; Triton upgrade required.
import vllm.utils.import_utils as iu  # noqa: E402

iu.has_triton_kernels = lambda: False
