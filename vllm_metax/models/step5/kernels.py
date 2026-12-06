# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, fields
from typing import Any

import torch

from vllm import envs

from . import envs as step5_envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class Step5SparseConfig:
    enabled: bool = True
    proxy_dim: int = 256
    sparse_indexer_rope_dim: int = 32
    sparse_indexer_use_rope: bool = True
    sparse_indexer_num_heads: int = 16
    sparse_indexer_num_k_heads: int = 1
    sparse_indexer_q_norm_type: str = "rmsnorm"
    sparse_indexer_k_norm_type: str = "layernorm"
    sparse_indexer_csa_z_norm_type: str = "none"
    index_tp_size: int = 4
    topk: int = 512
    region_block_size: int = 8
    compression_method: str = "csa_block_compress"
    attention_impl: str = "sparse_gqa"
    decode_split_max: int = 16
    sparse_indexer_softmax_variant: str = "softmax"
    sparse_indexer_ssmax_s_granularity: str = "q_head"
    apply_to_layer_types: tuple[str, ...] = ("full_attention",)


_STEP5_SPARSE_SECTION_NAMES = (
    "step5_sparse_config",
    "step3p5_sparse_config",
    "sparse_config",
)
_STEP5_SPARSE_ENABLE_ENV = "VLLM_STEP5_SPARSE"
_STEP5_SPARSE_ENV = {
    "proxy_dim": "VLLM_STEP5_SPARSE_PROXY_DIM",
    "sparse_indexer_rope_dim": "VLLM_STEP5_SPARSE_INDEXER_ROPE_DIM",
    "index_tp_size": "VLLM_STEP5_DSA_INDEX_TP_SIZE",
    "topk": "VLLM_STEP5_SPARSE_TOPK",
    "region_block_size": "VLLM_STEP5_SPARSE_REGION_BLOCK_SIZE",
    "attention_impl": "VLLM_STEP5_SPARSE_ATTENTION_IMPL",
    "decode_split_max": "VLLM_STEP5_SPARSE_DECODE_SPLIT_MAX",
}

_SUPPORTED_SOFTMAX_VARIANTS = {"softmax", "standard", "ssmax"}
_SUPPORTED_INDEXER_Q_HEADS_PER_PROVIDER = (4,)
_SUPPORTED_DECODE_SPLIT_MAX = (1, 2, 4, 16)
_STEP5_SPARSE_PROXY_DIM = 256
_STEP5_SPARSE_REGION_BLOCK_SIZE = 8
_STEP5_SPARSE_TOPK_MAX = 1024
# The stable CuTeDSL selector currently uses a fixed 512-entry shared-memory
# selection buffer. Keep config validation aligned with that implementation;
# allowing larger values would defer the failure until warmup/first request.
_STEP5_SPARSE_STABLE_TOPK_MAX = 512
_STEP5_SPARSE_FIXED_OPTIONS = {
    "sparse_indexer_use_rope": True,
    "sparse_indexer_q_norm_type": "rmsnorm",
    "sparse_indexer_k_norm_type": "layernorm",
    "sparse_indexer_csa_z_norm_type": "none",
    "compression_method": "csa_block_compress",
    "attention_impl": "sparse_gqa",
    "sparse_indexer_ssmax_s_granularity": "q_head",
}


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _config_value(config: Any, name: str) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def _get_sparse_config_section(config: Any) -> Any:
    for name in _STEP5_SPARSE_SECTION_NAMES:
        value = _config_value(config, name)
        if value is not None:
            return value
    return None


def checkpoint_has_step5_sparse_config(config: Any) -> bool:
    """Return whether the checkpoint declares the Step5 sparse layout.

    The runtime ``VLLM_STEP5_SPARSE`` switch controls whether DSA kernels are
    enabled, but it must not erase model capabilities that affect shared cache
    layout and replay contracts.  Presence of a recognized sparse section is
    therefore the structural capability bit, including a section serialized
    with ``enabled: false``. Native dense checkpoints without a sparse section
    stay out of the model-specific contract.
    """
    section = _get_sparse_config_section(config)
    return section is not None


def get_step5_sparse_config(config: Any) -> Step5SparseConfig | None:
    defaults = Step5SparseConfig()
    section = _get_sparse_config_section(config)
    if step5_envs.is_set(_STEP5_SPARSE_ENABLE_ENV):
        enabled = step5_envs.VLLM_STEP5_SPARSE
        if enabled and section is None:
            raise ValueError(
                "VLLM_STEP5_SPARSE=1 requires a checkpoint-declared "
                "Step5 sparse config section; refusing to apply DSA defaults "
                "to a native dense checkpoint."
            )
    elif section is None:
        enabled = False
    else:
        # The model config may carry a sparse_config section with
        # ``enabled: false``.  Preserve that switch, while still allowing the
        # environment variable above to force-enable/disable the path.
        enabled = _truthy(_config_value(section, "enabled"))
        if _config_value(section, "enabled") is None:
            enabled = True
    if not enabled:
        return None
    softmax_variant = _config_value(
        section, "sparse_indexer_softmax_variant"
    ) or _config_value(section, "softmax_variant")
    if softmax_variant is not None and str(softmax_variant).lower() not in (
        _SUPPORTED_SOFTMAX_VARIANTS
    ):
        raise ValueError(
            "Step5 sparse indexer softmax variant is unsupported by the "
            f"current kernels: {softmax_variant!r}. Supported variants are "
            f"{sorted(_SUPPORTED_SOFTMAX_VARIANTS)}."
        )
    if softmax_variant is not None and str(softmax_variant).lower() == "ssmax":
        logger.warning_once(
            "Step5 sparse config carries ssmax metadata, but the DSA "
            "selector uses its fixed weighted-ReLU scoring path; ssmax_s is "
            "loaded for checkpoint completeness but is not consumed."
        )
    values: dict[str, Any] = {}
    for field in fields(Step5SparseConfig):
        default = getattr(defaults, field.name)
        if field.name == "apply_to_layer_types":
            continue
        env_name = _STEP5_SPARSE_ENV.get(field.name)
        value = (
            getattr(step5_envs, env_name)
            if env_name is not None and step5_envs.is_set(env_name)
            else None
        )
        if value is None:
            value = _config_value(section, field.name)
        if field.name == "sparse_indexer_softmax_variant" and value is None:
            value = _config_value(section, "softmax_variant")
        if field.name == "index_tp_size" and value is None:
            # The checkpoint schema calls this field num_provider_groups.
            value = _config_value(section, "num_provider_groups")
        if value is None or value == "":
            value = default
        elif isinstance(default, bool):
            value = _truthy(value)
        elif isinstance(default, int):
            value = int(value)
        elif isinstance(default, str):
            value = str(value)
        values[field.name] = value
    # Reconcile the serialized field with the enable switch resolved above.
    # Reaching this point means DSA is enabled, including an environment
    # force-enable over ``section.enabled=false``.
    values["enabled"] = True
    apply_to_layer_types = _config_value(section, "apply_to_layer_types")
    if apply_to_layer_types is None:
        apply_to_layer_types = defaults.apply_to_layer_types
    if isinstance(apply_to_layer_types, str):
        apply_to_layer_types = tuple(
            item.strip().lower()
            for item in apply_to_layer_types.split(",")
            if item.strip()
        )
    else:
        apply_to_layer_types = tuple(
            str(item).strip().lower()
            for item in apply_to_layer_types
            if str(item).strip()
        )
    if apply_to_layer_types != ("full_attention",):
        raise ValueError(
            "Step5 DSA integration requires "
            "apply_to_layer_types=('full_attention',); sliding, empty, or "
            f"mixed layer selections are unsupported, got {apply_to_layer_types!r}."
        )
    values["apply_to_layer_types"] = apply_to_layer_types
    proxy_dim = int(values["proxy_dim"])
    if proxy_dim != _STEP5_SPARSE_PROXY_DIM:
        raise ValueError(f"Step5 DSA kernels require proxy_dim=256, got {proxy_dim}.")
    region_block_size = int(values["region_block_size"])
    if region_block_size != _STEP5_SPARSE_REGION_BLOCK_SIZE:
        raise ValueError(
            f"Step5 DSA kernels require region_block_size=8, got {region_block_size}."
        )
    topk = int(values["topk"])
    if not 1 <= topk <= _STEP5_SPARSE_TOPK_MAX:
        raise ValueError(f"Step5 DSA kernels require topk in [1, 1024], got {topk}.")
    if (
        step5_envs.VLLM_STEP5_DSA_FORCE_STABLE_TOPK
        and topk > _STEP5_SPARSE_STABLE_TOPK_MAX
    ):
        raise ValueError(
            "Step5 DSA stable top-k currently requires topk in [1, 512] "
            "because the CuTeDSL stable selector supports at most 512 "
            f"entries; got topk={topk}."
        )
    indexer_num_k_heads = int(values["sparse_indexer_num_k_heads"])
    if indexer_num_k_heads != 1:
        raise ValueError(
            "Step5 sparse indexer currently requires exactly one KV head, got "
            f"sparse_indexer_num_k_heads={indexer_num_k_heads}."
        )
    index_tp_size = int(values["index_tp_size"])
    if index_tp_size <= 0:
        raise ValueError(
            f"Step5 sparse indexer index_tp_size must be positive, got {index_tp_size}."
        )
    indexer_num_heads = int(values["sparse_indexer_num_heads"])
    if indexer_num_heads <= 0 or indexer_num_heads % index_tp_size != 0:
        raise ValueError(
            "Step5 sparse_indexer_num_heads must be positive and divisible by "
            "index_tp_size, got "
            f"sparse_indexer_num_heads={indexer_num_heads}, "
            f"index_tp_size={index_tp_size}."
        )
    indexer_q_heads_per_provider = indexer_num_heads // index_tp_size
    if indexer_q_heads_per_provider not in _SUPPORTED_INDEXER_Q_HEADS_PER_PROVIDER:
        raise ValueError(
            "Step5 DSA indexer logits kernels require "
            "sparse_indexer_num_heads / index_tp_size == 4, got "
            f"{indexer_q_heads_per_provider} "
            f"({indexer_num_heads} / {index_tp_size})."
        )
    indexer_rope_dim = int(values["sparse_indexer_rope_dim"])
    if (
        indexer_rope_dim <= 0
        or indexer_rope_dim > proxy_dim
        or indexer_rope_dim % 2 != 0
    ):
        raise ValueError(
            "Step5 sparse indexer RoPE dimension must be positive, even, and "
            "no larger than proxy_dim, got "
            f"sparse_indexer_rope_dim={indexer_rope_dim}, "
            f"proxy_dim={proxy_dim}."
        )
    for name, expected in _STEP5_SPARSE_FIXED_OPTIONS.items():
        actual = values[name]
        normalized = (
            bool(actual) if isinstance(expected, bool) else str(actual).strip().lower()
        )
        if normalized != expected:
            raise ValueError(
                f"Step5 DSA kernels require {name}={expected!r}, got {actual!r}."
            )
        values[name] = expected
    decode_split_max = int(values["decode_split_max"])
    if decode_split_max not in _SUPPORTED_DECODE_SPLIT_MAX:
        raise ValueError(
            "Step5 DSA decode_split_max must be one of {1, 2, 4, 16}, got "
            f"{decode_split_max}."
        )
    return Step5SparseConfig(**values)


def is_supported_step5_qknorm_cache_rotary(
    head_dim: int,
    rotary_pairs: int,
) -> bool:
    """Whether the native QKNorm+RoPE+cache kernel supports this RoPE shape."""
    if head_dim not in (64, 128, 192, 256):
        return False
    return 0 <= rotary_pairs <= head_dim // 2 and rotary_pairs % 4 == 0


def router_bias_func(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    router_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    nan_row_i_out: int = 0,
    indices_dtype: torch.dtype = torch.int32,
    sequence_parallel_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Step5 biased top-k to ``mcoplib.op.router_bias_topk``."""
    del hidden_states
    if indices_dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "Step5 router indices_dtype must be torch.int32 or torch.int64, "
            f"got {indices_dtype}."
        )

    if router_bias is None:
        raise ValueError("Step5 router_bias must be provided.")

    try:
        from .step5_kernel.router_bias import router_bias_topk
    except ImportError as exc:
        raise RuntimeError(
            "Step5 MoE router top-k: `import mcoplib.op` failed, so "
            "router_bias_topk is unreachable and every MoE forward will "
            f"fail.\n"
            f"  cause: {type(exc).__name__}: {exc}\n"
            f"  call: gating_output={tuple(gating_output.shape)} "
            f"{gating_output.dtype} on {gating_output.device}, "
            f"router_bias={tuple(router_bias.shape)}, topk={topk}, "
            f"renormalize={renormalize}\n"
            '  Verify with: python -c "import mcoplib.op as o; '
            "print(o.__file__, hasattr(o, 'router_bias_topk'))\""
        ) from exc

    is_padding = None
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding

    return router_bias_topk(
        gating_output,
        router_bias,
        topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        nan_row_i_out=nan_row_i_out,
        indices_dtype=indices_dtype,
        is_padding=is_padding,
        token_offset=sequence_parallel_rank * gating_output.shape[0],
    )
