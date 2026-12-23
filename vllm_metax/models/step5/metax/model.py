# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Step5 model."""

import copy
import functools
import typing
from collections.abc import Callable, Iterable
from typing import Any

import regex as re
import torch
from torch import nn
from torch.nn.parameter import Parameter
from typing_extensions import TypeIs

import vllm.envs as envs
import vllm_metax.models.step5.envs as step5_envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    unified_kv_cache_update,
)
from vllm.model_executor.determinism.batch_invariant import (
    linear_batch_invariant,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
    skip_spec_layers,
)
from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backend import AttentionBackend, AttentionType

from ..common.config import (
    Step5SparseConfig,
    checkpoint_has_step5_sparse_config,
    get_step5_sparse_config,
)
from ..kernels import (
    is_supported_step5_qknorm_cache_rotary,
    router_bias_func,
)
from ..step5_kernel import (
    fused_indexer_norm_rope_forward_impl,
    fused_qknorm_rope_cache_forward_impl,
    fused_qknorm_rope_forward_impl,
    install_query_quant_takeover,
)
from ..step5_kernel.norm_rope_ops import fused_qknorm_rope_fp8_cache_forward_impl
from ..model_ops import (
    register_moe_layer,
    step5_dsa_attention_with_output,
)
from ..pp_contract import cast_step5_pp_intermediate
from .layernorm import (
    Step5IndexerLayerNorm,
    Step5RMSNorm,
    get_step5_norm_dtype,
    make_step5_rms_norm,
)

logger = init_logger(__name__)

_STEP5_QKNORM_CACHE_FUSION_MAX_TOKENS = 256


STEP5_PACKED_MODULES_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "qkvg_proj": ["q_proj", "k_proj", "v_proj", "g_proj"],
    "qkv_indexer_proj": [
        "q_proj",
        "k_proj",
        "v_proj",
        "sparse_indexer_q",
        "sparse_indexer_k",
        "sparse_indexer_z",
        "g_proj",
    ],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def _require_resolved_valid_vocab_size(model_config: ModelConfig) -> int:
    # NOTE(metax): vLLM 0.33 resolves no valid-vocab bound and scores the full
    # checkpoint vocab, so keep the tokenizer-trimmed value only when the host
    # provides one.
    valid_vocab_size = getattr(model_config, "valid_vocab_size", None)
    if valid_vocab_size is not None:
        get_valid_vocab_size = getattr(model_config, "get_valid_vocab_size", None)
        if get_valid_vocab_size is not None:
            return get_valid_vocab_size()
        return int(valid_vocab_size)
    return model_config.get_vocab_size()


def _get_step5_layer_types(config: Any) -> list[str]:
    """Per-layer attention types spanning the dense stack and the MTP layers.

    `config.layer_types` only covers the dense stack so that transformers' own
    length validation passes; the MTP block indexes past it.
    """
    return (
        getattr(config, "layer_types_with_mtp", None)
        or getattr(config, "layer_types", None)
        or []
    )


def _parse_step5_layer_indices(
    value: str | Iterable[int] | None,
    *,
    name: str,
) -> set[int] | None:
    if value is None:
        return None
    raw_values = value.split(",") if isinstance(value, str) else value
    try:
        indices = [int(item) for item in raw_values if str(item).strip()]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Step5 {name} must contain integer layer indices.") from exc
    if len(indices) != len(set(indices)):
        raise ValueError(f"Step5 {name} contains duplicate layer indices.")
    return set(indices)


def _get_step5_moe_layer_indices(config: Any) -> set[int]:
    enum_indices = _parse_step5_layer_indices(
        getattr(config, "moe_layers_enum", None),
        name="moe_layers_enum",
    )
    list_indices = _parse_step5_layer_indices(
        getattr(config, "moe_layer_list", None),
        name="moe_layer_list",
    )
    if (
        enum_indices is not None
        and list_indices is not None
        and enum_indices != list_indices
    ):
        raise ValueError(
            "Step5 moe_layers_enum and moe_layer_list describe different layers."
        )

    indices = enum_indices if enum_indices is not None else list_indices
    if indices is None:
        indices = set(range(1, int(config.num_hidden_layers)))
    total_layers = int(config.num_hidden_layers) + int(
        getattr(config, "num_nextn_predict_layers", 0) or 0
    )
    invalid = sorted(index for index in indices if not 0 <= index < total_layers)
    if invalid:
        raise ValueError(
            f"Step5 MoE layer indices must be in [0, {total_layers}), got {invalid}."
        )
    return indices


def _set_step5_moe_protocol_metadata(
    model: Any,
    example_layer: Any | None,
) -> None:
    """Populate the MoE protocol for the layers local to this PP rank."""
    model.num_moe_layers = len(model.moe_layers)
    model.num_expert_groups = 1
    model.num_shared_experts = 0
    if example_layer is None:
        # A valid pipeline stage can contain only dense layers. Reporting zero
        # local MoE layers keeps that rank out of EPLB while other stages still
        # expose their local expert runners.
        model.num_logical_experts = 0
        model.num_physical_experts = 0
        model.num_local_physical_experts = 0
        model.num_routed_experts = 0
        model.num_redundant_experts = 0
        return

    model.num_logical_experts = example_layer.n_logical_experts
    model.num_physical_experts = example_layer.n_physical_experts
    model.num_local_physical_experts = example_layer.n_local_physical_experts
    model.num_routed_experts = example_layer.n_routed_experts
    model.num_redundant_experts = example_layer.n_redundant_experts


def _verify_step5_dsa_kv_transfer_compatibility(vllm_config: VllmConfig) -> None:
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        from ..pd_paged_tail import validate_config

        validate_config(vllm_config)


def _step5_groups_per_rank(total_groups: int, tp_size: int) -> int:
    """Return the number of contiguous groups visible on one TP rank."""
    total_groups = int(total_groups)
    tp_size = int(tp_size)
    if total_groups <= 0 or tp_size <= 0:
        raise ValueError(
            "Step5 parallel group counts must be positive, got "
            f"groups={total_groups}, tp_size={tp_size}."
        )
    if total_groups % tp_size == 0:
        return total_groups // tp_size
    if tp_size % total_groups == 0:
        return 1
    raise ValueError(
        f"Step5 tensor parallel size {tp_size} is incompatible with "
        f"group count {total_groups}: one must divide the other."
    )


def _step5_group_partition(
    *,
    total_groups: int,
    tp_size: int,
    tp_rank: int,
) -> tuple[int, int, int]:
    """Return ``(group_start, local_groups, replicas)`` for one TP rank.

    When ``tp_size <= total_groups`` the rank owns ``total_groups // tp_size``
    consecutive groups and nothing is replicated. Otherwise one group is
    copied onto ``tp_size // total_groups`` ranks. One of the two counts must
    divide the other.
    """
    total_groups = int(total_groups)
    tp_size = int(tp_size)
    tp_rank = int(tp_rank)
    if total_groups <= 0 or tp_size <= 0:
        raise ValueError(
            "Step5 group counts must be positive, got "
            f"groups={total_groups}, tp_size={tp_size}."
        )
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"Step5 TP rank must be in [0, {tp_size}), got {tp_rank}.")
    local_groups = _step5_groups_per_rank(total_groups, tp_size)
    if tp_size <= total_groups:
        return tp_rank * local_groups, local_groups, 1
    ranks_per_group = tp_size // total_groups
    return tp_rank // ranks_per_group, 1, ranks_per_group


def _validate_step5_dsa_parallel_geometry(
    *,
    total_num_heads: int,
    total_num_kv_heads: int,
    indexer_num_heads: int,
    index_tp_size: int,
    tp_size: int,
) -> None:
    """Fail fast when DSA provider and attention GQA groups diverge.

    The sparse indexer reduces scores within provider groups, while the
    attention kernel consumes the corresponding KV groups.  These partitions
    must describe the same global and per-rank geometry; otherwise the model
    still constructs but selects regions for the wrong query/KV heads.
    """
    total_num_heads = int(total_num_heads)
    total_num_kv_heads = int(total_num_kv_heads)
    indexer_num_heads = int(indexer_num_heads)
    index_tp_size = int(index_tp_size)
    tp_size = int(tp_size)
    if total_num_heads <= 0 or total_num_kv_heads <= 0:
        raise ValueError(
            "Step5 attention head counts must be positive, got "
            f"num_heads={total_num_heads}, num_kv_heads={total_num_kv_heads}."
        )
    if index_tp_size <= 0:
        raise ValueError(
            "Step5 DSA provider group count must be positive, got "
            f"index_tp_size={index_tp_size}."
        )
    if index_tp_size != total_num_kv_heads:
        raise ValueError(
            "Step5 DSA provider groups must align with attention KV groups: "
            f"{index_tp_size} != {total_num_kv_heads}"
        )
    if indexer_num_heads <= 0 or indexer_num_heads % index_tp_size:
        raise ValueError(
            f"{indexer_num_heads} sparse indexer heads do not divide into "
            f"{index_tp_size} provider groups."
        )
    local_kv_groups = _step5_groups_per_rank(total_num_kv_heads, tp_size)
    local_provider_groups = _step5_groups_per_rank(index_tp_size, tp_size)
    if local_provider_groups != local_kv_groups:
        raise ValueError(
            "local DSA provider groups must align with local KV groups: "
            f"{local_provider_groups} != {local_kv_groups}"
        )
    if total_num_heads % tp_size:
        raise ValueError(
            "Step5 attention heads must be divisible by tensor parallel size: "
            f"num_heads={total_num_heads}, tp_size={tp_size}."
        )
    local_q_heads = total_num_heads // tp_size
    if local_q_heads % local_kv_groups:
        raise ValueError(
            f"{local_q_heads} local Q heads do not divide into "
            f"{local_kv_groups} local KV groups."
        )
    q_heads_per_kv = local_q_heads // local_kv_groups
    if q_heads_per_kv not in (4, 8, 16):
        raise ValueError(
            "Step5 DSA kernels require 4, 8, or 16 local query "
            "heads per KV group, got "
            f"{q_heads_per_kv} (num_heads={total_num_heads}, tp_size={tp_size})."
        )


def _per_layer_value(
    values: list[Any] | tuple[Any, ...] | None,
    layer_idx: int,
    *,
    name: str,
    default: Any,
) -> Any:
    if not values:
        return default
    if layer_idx >= len(values):
        raise ValueError(
            f"Step5 {name} has {len(values)} entries, but layer {layer_idx} "
            "requires an entry."
        )
    return values[layer_idx]


def _is_step5_full_attention_layer(
    config: Any,
    layer_idx: int,
    sparse_config: Any | None = None,
) -> bool:
    layer_types = _get_step5_layer_types(config)
    layer_type = (
        layer_types[layer_idx] if layer_idx < len(layer_types) else "full_attention"
    )
    if sparse_config is not None:
        apply_to = getattr(
            sparse_config,
            "apply_to_layer_types",
            ("full_attention",),
        )
        return layer_type in apply_to
    return layer_type == "full_attention"


class Step5FP32RouterLinear(ReplicatedLinear):
    """Step5 router projection with FP32 accumulation."""

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        assert self.params_dtype == torch.float32
        return super().forward(x.to(torch.float32))


class Step5FusedQKVIndexerLinear(QKVParallelLinear):
    """Main-attention qkv and the sparse-indexer q/k/z/g in one GEMM.

    Both projections consume the same normed hidden state, so they live in a
    single weight `[qkv_rows | indexer_rows]` and one `hidden @ W` replaces two
    GEMMs. The indexer rows are appended to the qkv rows of the base class, which
    keeps every q/k/v shard offset (and the kv-head replication for
    total_num_kv_heads < tp_size) inside `QKVParallelLinear.weight_loader_v2`
    instead of being reimplemented here.
    """

    INDEXER_SHARD_IDS = ("index_q", "index_k", "index_z", "index_g")

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        *,
        indexer_q_output_size: int,
        indexer_kv_output_size: int,
        gate_output_size: int | None,
        proxy_dim: int,
        index_tp_size: int,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            hidden_size,
            head_size,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
        )
        if not isinstance(self.quant_method, UnquantizedLinearMethod):
            raise ValueError(
                "Step5 DSA layers fuse qkv with the sparse indexer into one "
                "plain GEMM and cannot be quantized, but "
                f"{prefix}.weight resolved to "
                f"{type(self.quant_method).__name__}."
            )

        tp_size = self.tp_size
        self.proxy_dim = int(proxy_dim)
        self.has_gate = gate_output_size is not None and int(gate_output_size) > 0
        self._fused_checkpoint_shard_sizes = (
            ("q", self.total_num_heads * self.head_size),
            ("k", self.total_num_kv_heads * self.head_size),
            ("v", self.total_num_kv_heads * self.v_head_size),
            ("index_q", int(indexer_q_output_size)),
            ("index_k", int(indexer_kv_output_size)),
            ("index_z", int(indexer_kv_output_size)),
            ("index_g", int(gate_output_size or 0)),
        )

        total_index_q_heads = int(indexer_q_output_size) // self.proxy_dim
        total_index_kv_heads = int(indexer_kv_output_size) // self.proxy_dim
        if tp_size >= total_index_kv_heads:
            self.local_index_kv_heads = 1
            self.index_kv_head_replicas = tp_size // total_index_kv_heads
        else:
            self.local_index_kv_heads = total_index_kv_heads // tp_size
            self.index_kv_head_replicas = 1
        # Indexer Q is sharded by provider group, not by the raw TP size.
        # A rank owns ``local_groups`` consecutive groups (TP4 → 1, TP2 → 2,
        # TP1 → 4 when there are 4 groups). When TP exceeds the group count,
        # one group is replicated. Q heads inside a group stay together so
        # the weighted-ReLU reduction is unchanged.
        index_tp_size = int(index_tp_size)
        if index_tp_size <= 0:
            index_tp_size = tp_size
        (
            self.index_group_start,
            self.local_index_groups,
            ranks_per_index,
        ) = _step5_group_partition(
            total_groups=index_tp_size,
            tp_size=tp_size,
            tp_rank=self.tp_rank,
        )
        if total_index_q_heads <= 0 or total_index_q_heads % index_tp_size != 0:
            raise ValueError(
                "Step5 sparse indexer q heads must be divisible by "
                f"index_tp_size, got total_index_q_heads={total_index_q_heads}, "
                f"index_tp_size={index_tp_size}."
            )
        if total_index_kv_heads <= 0:
            raise ValueError(
                "Step5 sparse indexer requires at least one KV head, got "
                f"{total_index_kv_heads}."
            )
        if total_index_kv_heads > tp_size:
            if total_index_kv_heads % tp_size != 0:
                raise ValueError(
                    "Step5 sparse indexer KV heads must divide the tensor "
                    "parallel size when sharded, got "
                    f"total_index_kv_heads={total_index_kv_heads}, "
                    f"tp_size={tp_size}."
                )
        elif tp_size % total_index_kv_heads != 0:
            raise ValueError(
                "Step5 sparse indexer KV heads must divide tensor parallel "
                "size when replicated, got "
                f"total_index_kv_heads={total_index_kv_heads}, tp_size={tp_size}."
            )
        _validate_step5_dsa_parallel_geometry(
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
            indexer_num_heads=total_index_q_heads,
            index_tp_size=index_tp_size,
            tp_size=tp_size,
        )
        q_heads_per_group = total_index_q_heads // index_tp_size
        self._index_q_heads_per_group = q_heads_per_group
        self.local_index_q_heads = q_heads_per_group * int(self.local_index_groups)
        self.index_q_head_replicas = ranks_per_index
        self.local_gate_size = (
            typing.cast(int, gate_output_size) // tp_size if self.has_gate else 0
        )

        self.qkv_size = int(self.output_size_per_partition)
        self.indexer_size = (
            self.local_index_q_size
            + self.local_index_k_size
            + self.local_index_z_size
            + self.local_gate_size
        )
        # The base class only allocated the qkv rows; replace that parameter with
        # one that also covers the indexer rows, since a single GEMM requires a
        # single storage. Done before any weight loading, so this is the only
        # weight this module ever owns.
        weight = ModelWeightParameter(
            data=torch.zeros(
                self.qkv_size + self.indexer_size,
                self.input_size_per_partition,
                dtype=self.params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=self.weight_loader_v2,
        )
        self.register_parameter("weight", weight)
        self.update_param_tp_status()
        self._loaded_shards: set[str] = set()

    @property
    def local_index_q_size(self) -> int:
        return int(self.local_index_q_heads * self.proxy_dim)

    @property
    def local_index_k_size(self) -> int:
        return int(self.local_index_kv_heads * self.proxy_dim)

    @property
    def local_index_z_size(self) -> int:
        return int(self.local_index_kv_heads * self.proxy_dim)

    def validate_shard_id(
        self, loaded_shard_id: Any, param: Parameter | None = None
    ) -> TypeIs[str | None]:
        if loaded_shard_id in self.INDEXER_SHARD_IDS:
            return True
        return super().validate_shard_id(loaded_shard_id, param)

    def _indexer_source_offset(self, shard_id: str) -> tuple[int, int]:
        if shard_id == "index_q":
            # Consecutive local groups. The source offset is the first group's
            # row, not ``group_start * local_size`` (that would skip groups
            # when a rank owns more than one).
            per_group = int(self._index_q_heads_per_group * self.proxy_dim)
            return self.index_group_start * per_group, self.local_index_q_size
        if shard_id in ("index_k", "index_z"):
            shard_index = self.tp_rank // self.index_kv_head_replicas
            return shard_index * self.local_index_k_size, self.local_index_k_size
        if shard_id == "index_g":
            if not self.has_gate:
                raise ValueError("Sparse indexer gate is disabled.")
            return self.tp_rank * self.local_gate_size, self.local_gate_size
        raise ValueError(f"Unsupported sparse indexer shard: {shard_id}.")

    def _indexer_dest_offset(self, shard_id: str) -> int:
        offset = self.qkv_size
        if shard_id == "index_q":
            return offset
        offset += self.local_index_q_size
        if shard_id == "index_k":
            return offset
        offset += self.local_index_k_size
        if shard_id == "index_z":
            return offset
        offset += self.local_index_z_size
        if shard_id == "index_g":
            return offset
        raise ValueError(f"Unsupported sparse indexer shard: {shard_id}.")

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ) -> None:
        if loaded_shard_id is None:
            self._load_fused_checkpoint_weight(param, loaded_weight)
            return
        if loaded_shard_id in self.INDEXER_SHARD_IDS:
            src_offset, shard_size = self._indexer_source_offset(loaded_shard_id)
            dst_offset = self._indexer_dest_offset(loaded_shard_id)
            shard = loaded_weight.narrow(0, src_offset, shard_size)
            param.data.narrow(0, dst_offset, shard_size).copy_(shard)
        else:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        self._loaded_shards.add(loaded_shard_id)

    def _load_fused_checkpoint_weight(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
    ) -> None:
        if loaded_weight.ndim != 2 or loaded_weight.shape[1] != param.data.shape[1]:
            raise ValueError(
                "Step5 fused qkv+indexer checkpoint weight must be a 2D tensor "
                f"with input dimension {param.data.shape[1]}, got "
                f"{tuple(loaded_weight.shape)}."
            )
        if loaded_weight.shape == param.data.shape:
            param.data.copy_(loaded_weight)
            self._loaded_shards.update(self.required_shard_ids())
            return

        shard_sizes = [
            (shard_id, shard_size)
            for shard_id, shard_size in self._fused_checkpoint_shard_sizes
            if shard_size > 0
        ]
        expected_rows = sum(shard_size for _, shard_size in shard_sizes)
        if loaded_weight.shape[0] != expected_rows:
            raise ValueError(
                "Step5 fused qkv+indexer checkpoint weight has an unexpected "
                f"output dimension: expected local {param.data.shape[0]} or "
                f"global {expected_rows}, got {loaded_weight.shape[0]}."
            )

        offset = 0
        for shard_id, shard_size in shard_sizes:
            shard = loaded_weight.narrow(0, offset, shard_size)
            self.weight_loader_v2(param, shard, shard_id)
            offset += shard_size

    def required_shard_ids(self) -> set[str]:
        required = {"q", "k", "v", "index_q", "index_k", "index_z"}
        if self.has_gate:
            required.add("index_g")
        return required

    def assert_fully_loaded(self, prefix: str) -> None:
        """Fail unless this load covered every shard, then forget the record.

        Tracking per load (instead of latching a flag on first success) is what
        makes weight reloading safe: a reload materializes fresh uninitialized
        storage for the whole parameter, so a shard the new weight stream omits
        would otherwise silently become garbage.
        """
        required = self.required_shard_ids()
        missing = sorted(required - self._loaded_shards)
        if missing:
            raise ValueError(
                f"Incomplete fused qkv+indexer weight for {prefix}: "
                f"missing shards {missing}."
            )
        self._loaded_shards.clear()

    def reset_load_state(self) -> None:
        self._loaded_shards.clear()

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Both halves are column slices, so fused-kernel consumers see a dim-0
        # stride wider than the slice. That is supported: those kernels compile
        # dim-0 stride as a symbolic value, dim 1 stays contiguous, and the base
        # pointer alignment is inferred from the tensor rather than assumed.
        if envs.VLLM_BATCH_INVARIANT and current_platform.is_cuda_alike():
            combined = linear_batch_invariant(hidden_states, self.weight)
        else:
            combined = torch.nn.functional.linear(hidden_states, self.weight)
        return combined[..., : self.qkv_size], combined[..., self.qkv_size :]

    def split_indexer(
        self,
        qkzg: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        sections = [
            self.local_index_q_size,
            self.local_index_k_size,
            self.local_index_z_size,
        ]
        if not self.has_gate:
            index_q, index_k, index_z = qkzg.split(sections, dim=-1)
            return index_q, index_k, index_z, None
        sections.append(self.local_gate_size)
        index_q, index_k, index_z, gate = qkzg.split(sections, dim=-1)
        return index_q, index_k, index_z, gate


def _reset_fused_qkv_indexer_load_state(module: nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, Step5FusedQKVIndexerLinear):
            submodule.reset_load_state()
        elif isinstance(submodule, Step5SparseIndexerIndexTPLinear):
            submodule.weight_loaded = False


def _validate_sparse_indexer_w_loaded(module: nn.Module) -> None:
    """Every sparse indexer weight must come from the checkpoint.

    The projection is zeroed at construction, so an unloaded one silently
    scores every region at zero instead of failing.
    """
    missing = [
        f"{name}.weight"
        for name, submodule in module.named_modules()
        if isinstance(submodule, Step5SparseIndexerIndexTPLinear)
        and not submodule.weight_loaded
    ]
    if missing:
        shown = missing[:4]
        if len(missing) > len(shown):
            shown.append(f"... ({len(missing)} total)")
        raise ValueError(
            "Step5 sparse indexer weights were not initialized from the "
            f"checkpoint: {shown}"
        )


def _validate_fused_qkv_indexer_weights(module: nn.Module) -> set[str]:
    loaded_params: set[str] = set()
    for name, submodule in module.named_modules():
        if not isinstance(submodule, Step5FusedQKVIndexerLinear):
            continue
        param_name = f"{name}.weight" if name else "weight"
        submodule.assert_fully_loaded(param_name)
        loaded_params.add(param_name)
    return loaded_params


class Step5SparseIndexerIndexTPLinear(nn.Module):
    """Sparse-indexer linear sharded by its own tensor-parallel size."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        params_dtype: torch.dtype,
        index_tp_size: int,
    ) -> None:
        super().__init__()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        index_tp_size = int(index_tp_size)
        if index_tp_size <= 0:
            index_tp_size = tp_size
        (
            self.index_group_start,
            self.local_index_groups,
            self.index_tp_rank_replicas,
        ) = _step5_group_partition(
            total_groups=index_tp_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        if output_size <= 0 or output_size % index_tp_size != 0:
            raise ValueError(
                "Step5 sparse indexer output size must be divisible by "
                f"index_tp_size, got output_size={output_size}, "
                f"index_tp_size={index_tp_size}."
            )
        self._heads_per_group = output_size // index_tp_size
        self.output_size_per_partition = self._heads_per_group * int(
            self.local_index_groups
        )
        self.weight = Parameter(
            torch.empty(
                self.output_size_per_partition,
                input_size,
                dtype=params_dtype,
            )
        )
        self.weight.weight_loader = self.weight_loader
        # Poison value: a skipped load leaves the projection identically zero,
        # which zeroes every indexer score and no shape check notices.
        self.weight.data.zero_()
        self.weight_loaded = False

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        start = int(self.index_group_start) * int(self._heads_per_group)
        shard = loaded_weight.narrow(0, start, self.output_size_per_partition)
        if not bool(shard.any()):
            raise ValueError(
                "Step5 sparse indexer weight shard is all zero: "
                f"index_tp_rank={self.index_tp_rank}, "
                f"rows=[{start}, {start + self.output_size_per_partition}) of "
                f"{tuple(loaded_weight.shape)}."
            )
        param.data.copy_(shard)
        self.weight_loaded = True

    def forward(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if envs.VLLM_BATCH_INVARIANT and current_platform.is_cuda_alike():
            return linear_batch_invariant(input_, self.weight), None
        return torch.nn.functional.linear(input_, self.weight, None), None


class Step5MLP(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
        replicate_weights: bool = False,
    ) -> None:
        super().__init__()
        disable_tp = is_sequence_parallel or replicate_weights
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=disable_tp,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=disable_tp,
            prefix=f"{prefix}.down_proj",
        )

        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.limit = None
        layer_idx = extract_layer_index(prefix)
        swiglu_limit = _per_layer_value(
            getattr(config, "swiglu_limits_shared", None),
            layer_idx,
            name="swiglu_limits_shared",
            default=None,
        )
        if swiglu_limit not in (None, 0):
            from vllm_metax._custom_ops import swiglustep_and_mul

            self.limit = swiglu_limit
            # Must not assign SiluAndMul() first: that registers act_fn as a
            # submodule and nn.Module then rejects this functools.partial.
            self.act_fn: Any = functools.partial(
                swiglustep_and_mul, clamp_limit=float(self.limit)
            )
        else:
            self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        if self.limit is not None:
            d = gate_up.shape[-1] // 2
            intermediate_act = torch.empty(
                (*gate_up.shape[:-1], d),
                dtype=gate_up.dtype,
                device=gate_up.device,
            )
            self.act_fn(intermediate_act, gate_up)
        else:
            intermediate_act = self.act_fn(gate_up)
        output, _ = self.down_proj(intermediate_act)
        return output


def _step5_use_all2all_kernels(
    tp_size: int,
    dp_size: int,
    pcp_size: int,
    enable_expert_parallel: bool,
    is_sequence_parallel: bool,
) -> bool:
    """Match ``FusedMoEParallelConfig.use_all2all_kernels``.

    This includes AG/RS, whose combine still leaves TP partial outputs.
    """
    use_ep = dp_size * pcp_size * tp_size > 1 and enable_expert_parallel
    return use_ep and (dp_size > 1 or pcp_size > 1 or is_sequence_parallel)


def _step5_moe_reduce_policy(
    tp_size: int,
    dp_size: int,
    *,
    use_all2all_kernels: bool = False,
) -> tuple[bool, bool]:
    """Return ``(fuse_all_reduce, reduce_results)`` for Step5 MoE.

    Without DeepEP and with tp>1, both the shared expert and the routed
    experts leave TP partials (``reduce_results=False``). dp==1 all-reduces
    the sum in the decoder (``fuse_all_reduce``). dp>1 does the same after
    the fp32 add (``deferred_final_all_reduce``).

    With all2all kernels, keep ``reduce_results=False`` so the shared-expert
    GEMM can overlap dispatch. AG/RS defers the routed all-reduce to the
    decoder; DeepEP already reduced the routed output and only needs the
    shared TP partial reduced afterwards.
    """
    if use_all2all_kernels:
        return False, False
    fuse_all_reduce = tp_size > 1 and dp_size == 1
    return fuse_all_reduce, False


def _can_use_step5_fused_qknorm(use_rope: bool) -> bool:
    """Return whether the CUDA-only fused QKNorm and RoPE path is available."""
    return use_rope and current_platform.is_cuda_alike()


def _use_step5_qknorm_cache_fusion(enabled: bool, num_tokens: int) -> bool:
    """Prefer the native cache-writing fusion for decode-sized batches."""
    return enabled and num_tokens <= _STEP5_QKNORM_CACHE_FUSION_MAX_TOKENS


class Step5Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float | list[float] | None = 10000,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        rope_scaling: dict[str, Any] | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        # Step5 specific args
        sliding_window: int | None = None,
        use_head_wise_attn_gate: bool = False,
        layer_types: list[Any] | None = None,
        use_rope_layers: list[Any] | None = None,
        yarn_only_types: list[Any] | None = None,
        swa_num_attention_heads: int | None = None,
        partial_rotary_factor: float = 1.0,
        zero_centered: bool = True,
        vllm_config: VllmConfig | None = None,
        sparse_config: Step5SparseConfig | None = None,
        model_has_dsa_layers: bool = False,
        norm_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size
        self.layer_idx = extract_layer_index(prefix)
        self.prefix = prefix
        sparse_indexer_base_rope_parameters = (
            dict(rope_scaling) if rope_scaling is not None else {}
        )
        default_layer_type = (
            "sliding_attention" if self.layer_idx % 2 == 0 else "full_attention"
        )
        layer_type = _per_layer_value(
            layer_types,
            self.layer_idx,
            name="layer_types",
            default=default_layer_type,
        )
        enable_sliding_window = layer_type == "sliding_attention"
        if yarn_only_types and layer_type not in yarn_only_types:
            rope_scaling = None

        if sliding_window is not None and enable_sliding_window:
            if swa_num_attention_heads is not None:
                num_heads = swa_num_attention_heads
                self.total_num_heads = swa_num_attention_heads
        else:
            sliding_window = None

        if isinstance(rope_theta, list):
            if not rope_theta:
                raise ValueError("Step5 rope_theta cannot be an empty list.")
            rope_theta = _per_layer_value(
                rope_theta,
                self.layer_idx,
                name="rope_theta",
                default=None,
            )

        self.rank = get_tensor_model_parallel_rank()
        if self.total_num_heads <= 0 or self.total_num_heads % tp_size != 0:
            raise ValueError(
                "Step5 attention heads must be positive and divisible by tensor "
                f"parallel size, got num_heads={self.total_num_heads}, "
                f"tp_size={tp_size}."
            )
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads <= 0:
            raise ValueError(
                "Step5 attention requires a positive number of KV heads, got "
                f"{self.total_num_kv_heads}."
            )
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            if self.total_num_kv_heads % tp_size != 0:
                raise ValueError(
                    "Step5 KV heads must be divisible by tensor parallel size "
                    "when sharded, got "
                    f"num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
                )
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            if tp_size % self.total_num_kv_heads != 0:
                raise ValueError(
                    "Step5 KV heads must divide tensor parallel size when "
                    "replicated, got "
                    f"num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
                )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        if head_dim is None and hidden_size % self.total_num_heads != 0:
            raise ValueError(
                "Step5 hidden_size must be divisible by num_heads when head_dim "
                f"is omitted, got hidden_size={hidden_size}, "
                f"num_heads={self.total_num_heads}."
            )
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        if self.head_dim <= 0:
            raise ValueError(f"Step5 head_dim must be positive, got {self.head_dim}.")
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if (
            self.partial_rotary_factor <= 0.0
            or self.partial_rotary_factor > 1.0
            or self.rotary_dim <= 0
            or self.rotary_dim % 2 != 0
        ):
            raise ValueError(
                "Step5 partial_rotary_factor must produce a positive, even "
                "rotary dimension no larger than head_dim, got "
                f"head_dim={self.head_dim}, "
                f"partial_rotary_factor={self.partial_rotary_factor}, "
                f"rotary_dim={self.rotary_dim}."
            )
        if max_position is None or int(max_position) <= 0:
            raise ValueError(
                f"Step5 max_position must be a positive integer, got {max_position}."
            )
        max_position = int(max_position)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta

        # Q/K/V and the per-head attention gate consume the same normalized
        # hidden states.  When explicitly enabled, pack them into one
        # column-parallel GEMM if KV heads are partitioned (rather than
        # replicated) across TP ranks.  The local output layout is
        # [Q, K, V, gate].
        self.fuse_qkv_gate = (
            step5_envs.VLLM_STEP5_ENABLE_QKVG_PROJ
            and use_head_wise_attn_gate
            and self.total_num_kv_heads >= tp_size
        )
        self.sparse_config = sparse_config
        self.use_dsa_backend = sparse_config is not None and sliding_window is None
        attn_backend: type[AttentionBackend] | None
        self.sparse_summary_cache: Any = None
        if self.use_dsa_backend:
            if vllm_config is None:
                raise ValueError("Step5 DSA requires a complete VllmConfig.")
            _verify_step5_dsa_kv_transfer_compatibility(vllm_config)
            if self.num_heads % self.num_kv_heads != 0:
                raise ValueError(
                    "Step5 DSA query heads must be divisible by local KV heads, "
                    f"got query_heads={self.num_heads}, "
                    f"kv_heads={self.num_kv_heads}."
                )
            queries_per_kv_head = self.num_heads // self.num_kv_heads
            if queries_per_kv_head not in (4, 8, 16):
                raise ValueError(
                    "Step5 DSA supports 4, 8, or 16 local query heads per KV "
                    f"head, got {queries_per_kv_head}."
                )
            if self.head_dim not in (128, 192):
                raise ValueError(
                    "Step5 DSA supports attention head dimensions 128 or 192, "
                    f"got {self.head_dim}."
                )
            if vllm_config.parallel_config.use_ubatching:
                raise ValueError(
                    "Step5 DSA does not support dual-batch overlap or "
                    "microbatching yet. Disable --enable-dbo and set "
                    "--ubatch-size 1."
                )
            sparse_config = typing.cast(Step5SparseConfig, sparse_config)
            _validate_step5_dsa_parallel_geometry(
                total_num_heads=self.total_num_heads,
                total_num_kv_heads=self.total_num_kv_heads,
                indexer_num_heads=int(sparse_config.sparse_indexer_num_heads),
                index_tp_size=int(sparse_config.index_tp_size),
                tp_size=tp_size,
            )
            if qkv_bias:
                raise ValueError(
                    "Step5 DSA layers fuse qkv with the sparse indexer into "
                    "one bias-free GEMM, but attention_bias is enabled."
                )
            proxy_dim = int(sparse_config.proxy_dim)
            # The sparse-indexer architecture comes from model config. Register
            # it before weight loading so the module structure stays immutable.
            self.qkv_indexer_proj = Step5FusedQKVIndexerLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                indexer_q_output_size=(
                    int(sparse_config.sparse_indexer_num_heads) * proxy_dim
                ),
                indexer_kv_output_size=(
                    int(sparse_config.sparse_indexer_num_k_heads) * proxy_dim
                ),
                gate_output_size=(
                    self.total_num_heads if use_head_wise_attn_gate else None
                ),
                proxy_dim=proxy_dim,
                index_tp_size=int(sparse_config.index_tp_size),
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_indexer_proj",
            )
            self.params_dtype = self.qkv_indexer_proj.params_dtype
        elif self.fuse_qkv_gate:
            self.qkvg_proj = MergedColumnParallelLinear(
                hidden_size,
                [
                    self.total_num_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_heads,
                ],
                bias=qkv_bias,
                quant_config=quant_config,
                # Keep the original prefix so quantization configuration that
                # targets qkv_proj continues to apply to the fused module.
                prefix=f"{prefix}.qkv_proj",
            )
            if self.qkvg_proj.bias is not None:
                # g_proj is bias-free.  The fused allocation includes a gate
                # bias only because qkv_bias applies to the first three shards.
                with torch.no_grad():
                    self.qkvg_proj.bias[-self.num_heads :].zero_()
            self.params_dtype = self.qkvg_proj.params_dtype
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=qkv_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.params_dtype = self.qkv_proj.params_dtype
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        rope_parameters: dict[str, Any] = (
            dict(rope_scaling) if rope_scaling is not None else {}
        )
        rope_parameters.setdefault("rope_type", "default")
        if self.rope_theta is not None:
            rope_parameters["rope_theta"] = self.rope_theta
        rope_parameters["partial_rotary_factor"] = partial_rotary_factor

        sparse_indexer_base_rope_parameters.setdefault("rope_type", "default")
        if self.rope_theta is not None:
            sparse_indexer_base_rope_parameters["rope_theta"] = self.rope_theta
        sparse_indexer_base_rope_parameters["partial_rotary_factor"] = (
            partial_rotary_factor
        )

        self._sparse_indexer_base_rope_parameters = dict(
            sparse_indexer_base_rope_parameters
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
            # This path passes the cache directly to the fused kernel instead of calling
            # RotaryEmbedding.forward(), so it must request the activation
            # dtype up front rather than relying on the forward-time cast.
            dtype=self.params_dtype,
        )

        self.zero_centered = zero_centered
        self.q_norm = make_step5_rms_norm(
            self.head_dim,
            eps=rms_norm_eps,
            zero_centered=self.zero_centered,
            dtype=norm_dtype,
        )
        self.k_norm = make_step5_rms_norm(
            self.head_dim,
            eps=rms_norm_eps,
            zero_centered=self.zero_centered,
            dtype=norm_dtype,
        )
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        if (
            use_head_wise_attn_gate
            and not self.use_dsa_backend
            and not self.fuse_qkv_gate
        ):
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )

        self.use_rope = bool(
            _per_layer_value(
                use_rope_layers,
                self.layer_idx,
                name="use_rope_layers",
                default=True,
            )
        )

        # Non-DSA layers use the same KV layout as DSA layers because vLLM
        # shares one raw allocation across KV cache groups.
        attn_layer_cls: type[Attention] = Attention
        if self.use_dsa_backend:
            from .attention import Step5DSAAttention
            from .sparse_attention import Step5DSAAttentionBackend

            attn_backend = Step5DSAAttentionBackend
            attn_layer_cls = Step5DSAAttention
        elif model_has_dsa_layers:
            from .sparse_attention import Step5SplitKVFlashAttentionBackend

            attn_backend = Step5SplitKVFlashAttentionBackend
        else:
            attn_backend = None
        sparse_impl_args: dict[str, Any] = {}
        if self.use_dsa_backend:
            dsa_vllm_config = typing.cast(VllmConfig, vllm_config)
            model_config = dsa_vllm_config.model_config
            scheduler_config = dsa_vllm_config.scheduler_config
            speculative_config = dsa_vllm_config.speculative_config
            sparse_impl_args = {
                "sparse_config": sparse_config,
                "max_model_len": int(model_config.max_model_len),
                "max_num_seqs": int(scheduler_config.max_num_seqs),
                "num_speculative_tokens": (
                    int(speculative_config.num_speculative_tokens)
                    if speculative_config is not None
                    and getattr(speculative_config, "method", None) == "mtp"
                    else 0
                ),
            }
        self.attn = attn_layer_cls(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            # Step5 checkpoints do not quantize the KV cache.
            quant_config=None,
            prefix=f"{prefix}.attn",
            per_layer_sliding_window=sliding_window,
            attn_type=attn_type,
            attn_backend=attn_backend,
            **sparse_impl_args,
        )
        # An FP8 KV cache makes ``Attention.forward`` quantize the query once per
        # layer per step; ``step5_kernel.q_quant_fp8`` does the same bytes at
        # ~1.8x the bandwidth and leaves per-head/dynamic layers on vLLM's path.
        installed_query_quant = install_query_quant_takeover(self.attn)
        # Declare the logical KV partition, not the number of physical TP
        # replicas. NIXL must map head identity when P/D TP sizes differ.
        typing.cast(
            Any, self.attn
        ).kv_cache_transfer_global_kv_heads = self.total_num_kv_heads
        if self.use_dsa_backend:
            from ..sparse_summary_cache import Step5SparseSummaryCacheLayer

            sparse_config = typing.cast(Step5SparseConfig, sparse_config)
            proxy_dim = int(sparse_config.proxy_dim)
            indexer_num_heads = int(sparse_config.sparse_indexer_num_heads)
            self.sparse_indexer_w = Step5SparseIndexerIndexTPLinear(
                self.hidden_size,
                indexer_num_heads,
                params_dtype=self.params_dtype,
                index_tp_size=int(sparse_config.index_tp_size),
            )
            # The sparse indexer uses weighted ReLU instead of scalable softmax,
            # so this checkpoint tensor is intentionally unused. Keep it
            # registered so weight loading accounts for every model parameter.
            self.ssmax_s = Parameter(
                torch.zeros(self.total_num_heads, dtype=torch.float32),
                requires_grad=False,
            )
            self.sparse_indexer_q_norm = make_step5_rms_norm(
                proxy_dim,
                eps=rms_norm_eps,
                zero_centered=self.zero_centered,
            )
            self.sparse_indexer_k_norm = Step5IndexerLayerNorm(
                proxy_dim,
                eps=rms_norm_eps,
            )
            # Indexer K/Z are one shared MQA head. Attention KV groups shard
            # indexer Q and the main KV cache, not this summary.
            typing.cast(Any, self.attn.impl).summary_cache_num_proxy_kv_heads = int(
                sparse_config.sparse_indexer_num_k_heads
            )
            self.sparse_summary_cache = Step5SparseSummaryCacheLayer(
                prefix=f"{prefix}.attn.sparse_summary_cache",
                target_impl=self.attn.impl,
                sparse_config=sparse_config,
                main_layer_name=f"{prefix}.attn",
                static_forward_context=(
                    typing.cast(
                        VllmConfig, vllm_config
                    ).compilation_config.static_forward_context
                ),
            )
        self.max_position_embeddings = max_position
        self.sparse_attn = (
            Step5SparseAttention(self, typing.cast(Step5SparseConfig, sparse_config))
            if self.use_dsa_backend
            else None
        )

        self.rotary_cache = self.rotary_emb.cos_sin_cache
        self.rope_cos, self.rope_sin = self.rotary_cache.chunk(2, dim=-1)
        self.use_step5_fused_qknorm = _can_use_step5_fused_qknorm(self.use_rope)
        self.use_step5_fused_qknorm_fp8_cache = (
            step5_envs.VLLM_METAX_STEP5_FUSE_QKNORM_FP8_CACHE
            and self.use_step5_fused_qknorm
            and installed_query_quant
            and self.attn.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and current_platform.fp8_dtype() == torch.float8_e4m3fn
            and self.params_dtype == torch.bfloat16
            and self.attn.attn_type == AttentionType.DECODER
            and getattr(self.attn.attn_backend, "is_step5_split_kv", False)
            and (self.use_dsa_backend or self.attn.impl.supports_quant_query_input)
            and not self.attn.attn_backend.forward_includes_kv_cache_update
            and self.attn.kv_sharing_target_layer_name is None
            and self.attn.head_size_v == self.head_dim
            and self.attn.impl.dcp_world_size == 1
            and self.head_dim in (128, 192, 256)
        )
        self.use_step5_fused_qknorm_cache = (
            self.use_rope
            and step5_envs.VLLM_STEP_CC_LEVEL >= 1
            and current_platform.is_cuda_alike()
            and self.attn.attn_backend.get_name() == "FLASH_ATTN"
            and not self.attn.attn_backend.forward_includes_kv_cache_update
            and self.attn.kv_sharing_target_layer_name is None
            and self.attn.attn_type == AttentionType.DECODER
            and self.attn.head_size_v == self.head_dim
            and self.attn.kv_cache_torch_dtype == self.attn.dtype
            and self.head_dim in (64, 128, 192, 256)
            and is_supported_step5_qknorm_cache_rotary(
                self.head_dim,
                self.rotary_dim // 2,
            )
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        reduce_scatter_output: bool = False,
    ) -> torch.Tensor:
        # kv_cache_dummy_dep preserves ordering when the fused QKNorm path
        # writes KV before attention executes.
        if self.use_dsa_backend:
            qkv, qkzg = self.qkv_indexer_proj(hidden_states)
            extra_dims = None
        elif self.fuse_qkv_gate:
            qkvg, _ = self.qkvg_proj(hidden_states)
            qkv, extra_dims = qkvg.split(
                [self.q_size + 2 * self.kv_size, self.num_heads], dim=-1
            )
            # The fused projection may have a padded physical row stride.
            # Materialize both views before they cross compilation boundaries:
            # The fused QKNorm path requires contiguous QKV rows, and the gate must
            # not retain a logical stride that differs from the GEMM output.
            qkv = qkv.contiguous()
            extra_dims = extra_dims.contiguous()
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            qkzg = None
            extra_dims = None

        kv_cache_dummy_dep = None
        fp8_fused = _use_step5_qknorm_cache_fusion(
            self.use_step5_fused_qknorm_fp8_cache, qkv.shape[0]
        )
        # The native cache-writing kernel is optimized for decode-sized batches.
        # Large prefills use the backend cache update.
        if fp8_fused:
            q, kv_cache_dummy_dep = fused_qknorm_rope_fp8_cache_forward_impl(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rope_cos,
                self.rope_sin,
                positions,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
                self.rotary_dim // 2,
                self.attn.layer_name,
                self.q_norm.variance_epsilon,
                1.0 if self.zero_centered else 0.0,
            )
            # The attention APIs still take K/V tensors. These views provide
            # their shapes and dtype while the attention consumes paged K/V.
            _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        elif _use_step5_qknorm_cache_fusion(
            self.use_step5_fused_qknorm_cache, qkv.shape[0]
        ):
            eps = self.q_norm.variance_epsilon
            q, k, v, kv_cache_dummy_dep = fused_qknorm_rope_cache_forward_impl(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rope_cos,
                self.rope_sin,
                positions,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
                self.rotary_dim // 2,
                self.attn.layer_name,
                eps,
                norm_weight_bias=1.0 if self.zero_centered else 0.0,
            )
        elif self.use_step5_fused_qknorm:
            eps = self.q_norm.variance_epsilon
            q, k, v = fused_qknorm_rope_forward_impl(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rope_cos,
                self.rope_sin,
                positions,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
                self.rotary_dim // 2,
                eps,
                norm_weight_bias=1.0 if self.zero_centered else 0.0,
            )
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            # Add qk-norm inline similar to Qwen3 MOE attention
            q_by_head = q.view(
                *q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim
            )
            q_by_head = self.q_norm(q_by_head.contiguous())
            q = q_by_head.view(q.shape)

            k_by_head = k.view(
                *k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim
            )
            k_by_head = self.k_norm(k_by_head.contiguous())
            k = k_by_head.view(k.shape)
            if self.use_rope:
                q, k = self.rotary_emb(positions, q, k)

        if self.sparse_attn is not None:
            attn_output, extra_dims = self.sparse_attn.forward(
                positions,
                hidden_states,
                q,
                k,
                v,
                qkzg=qkzg,
                kv_cache_dummy_dep=kv_cache_dummy_dep,
            )
        elif fp8_fused:
            attn_output = self.attn(q, None, None, output_dtype=qkv.dtype)
        else:
            # Skip the second KV write when fused preparation already wrote it.
            if kv_cache_dummy_dep is None:
                attn_output = self.attn(q, k, v)
            else:
                attn_output = self.attn(q, None, None)
        if extra_dims is None and self.use_head_wise_attn_gate:
            extra_dims, _ = self.g_proj(hidden_states)

        if self.use_head_wise_attn_gate:
            # The head-wise gate needs a stable materialized operand pair
            # (Inductor miscompiles the fused gate -> o_proj path); the fused
            # op writes the gated stable buffer in ONE kernel, replacing the
            # two materialization copies and the broadcast multiply.
            assert extra_dims is not None
            attn_output = torch.ops.vllm.step5_fused_gate_materialize(
                attn_output, extra_dims, self.head_dim
            )
        elif extra_dims is not None:
            # Gate off but the sparse path still produced extra dims: keep the
            # materialization boundary for the consumers of attn_output.
            attn_output = torch.ops.vllm.step5_materialize_gate_input(attn_output)
            extra_dims = torch.ops.vllm.step5_materialize_gate_input(extra_dims)
        return self._project_output(attn_output, reduce_scatter_output)

    def _project_output(
        self,
        attn_output: torch.Tensor,
        reduce_scatter_output: bool,
    ) -> torch.Tensor:
        # Keep the quantized projection's TP partials until the layout is chosen.
        output, _ = self.o_proj(attn_output)
        if self.o_proj.tp_size == 1:
            return output
        if reduce_scatter_output:
            return torch.ops.vllm.step5_padded_reduce_scatter(
                output, self.o_proj.tp_size
            )
        return tensor_model_parallel_all_reduce(output)


# /------------------------- Metax Modification --------------------------\
def _sparse_rope_halves(
    rope_module: nn.Module,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous cos/sin halves of the sparse-indexer RoPE cache.

    `get_rope` interns the cache, so every DSA layer shares one
    `sparse_indexer_rotary_emb` and would each copy an identical
    `(max_position, rope_dim // 2)` pair. Keep one pair on the shared rope
    module instead, keyed on the cache object and dtype so a rebuilt cache
    refreshes it.
    """
    cache = rope_module.cos_sin_cache
    cached = getattr(rope_module, "_step5_sparse_rope_halves", None)
    if cached is None or cached[0] is not cache or cached[1] != dtype:
        cos, sin = cache.chunk(2, dim=-1)
        cached = (
            cache,
            dtype,
            cos.to(dtype).contiguous(),
            sin.to(dtype).contiguous(),
        )
        rope_module._step5_sparse_rope_halves = cached
    return cached[2], cached[3]


# \-----------------------------------------------------------------------/


class Step5SparseAttention:
    def __init__(
        self,
        owner: Step5Attention,
        sparse_config: Step5SparseConfig,
    ) -> None:
        self.owner = owner
        self.sparse_config = sparse_config
        self.sparse_rotary_emb = self._build_sparse_rotary_emb()
        owner.add_module("sparse_indexer_rotary_emb", self.sparse_rotary_emb)
        # cos/sin for the fused indexer norm+RoPE kernel are precomputed here
        # (outside forward) so the chunk/contiguous is not re-traced into the
        # compiled decode graph every step — mirroring how main attention builds
        # self.rope_cos/self.rope_sin in __init__.
        self._fused_indexer_ok: bool | None = None
        self._sparse_rope_cos, self._sparse_rope_sin = _sparse_rope_halves(
            self.sparse_rotary_emb, owner.params_dtype
        )

    def _get_dsa_order_token(self, device: torch.device) -> torch.Tensor | None:
        """Return the backend-owned ordering token when available.

        The model wrapper owns the DSA projection path, while the actual
        summary/CSA implementation (``attn.impl``) owns the shared scratch
        workspace.  Keep the lookup at this seam so eager and compiled paths
        use the same per-virtual-engine token without assuming every test
        backend provides Step5 scratch state.
        """
        impl = getattr(self.owner.attn, "impl", None)
        getter = getattr(impl, "_get_dsa_order_token", None)
        if getter is None:
            return None
        return getter(device)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qkzg: torch.Tensor,
        *,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dsa_proxy_query, dsa_proxy_key, dsa_proxy_weights, dsa_proxy_z, extra_dims = (
            self._project_sparse_indexer(positions, hidden_states, qkzg)
        )
        attn_output = self._forward_dsa_attention(
            query,
            key,
            value,
            dsa_proxy_query=dsa_proxy_query,
            dsa_proxy_key=dsa_proxy_key,
            dsa_proxy_weights=dsa_proxy_weights,
            dsa_proxy_z=dsa_proxy_z,
            kv_cache_dummy_dep=kv_cache_dummy_dep,
        )
        return attn_output, extra_dims

    def _forward_dsa_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        dsa_proxy_query: torch.Tensor,
        dsa_proxy_key: torch.Tensor,
        dsa_proxy_weights: torch.Tensor,
        dsa_proxy_z: torch.Tensor,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn = self.owner.attn
        hidden_size = attn.num_heads * attn.head_size_v
        output = torch.empty(
            (query.shape[0], hidden_size),
            dtype=key.dtype if query.dtype == torch.float8_e4m3fn else query.dtype,
            device=query.device,
        )

        query = query.view(-1, attn.num_heads, attn.head_size)
        output = output.view(-1, attn.num_heads, attn.head_size_v)
        key = key.view(-1, attn.num_kv_heads, attn.head_size)
        value = value.view(-1, attn.num_kv_heads, attn.head_size_v)

        (
            dsa_summary_cache_sum,
            dsa_summary_cache_count,
            dsa_summary_cache_mean,
            dsa_csa_active_region_ids,
            dsa_csa_active_slot_by_region,
            dsa_csa_numerator,
            dsa_csa_denominator,
            dsa_csa_max,
            dsa_csa_active_token_k,
            dsa_csa_active_token_z,
            dsa_csa_active_token_valid,
            dsa_order_token,
            dsa_pd_raw_tail,
            dsa_pd_raw_positions,
        ) = self._dsa_summary_cache_side_effect_tensors()
        dsa_side_effect_tensors = (
            dsa_summary_cache_mean,
            dsa_csa_active_token_k,
            dsa_csa_active_token_z,
            dsa_csa_active_token_valid,
            dsa_order_token,
            dsa_pd_raw_tail,
            dsa_pd_raw_positions,
        )
        if attn.use_direct_call:
            if (
                not attn.attn_backend.forward_includes_kv_cache_update
                and attn.kv_sharing_target_layer_name is None
                and kv_cache_dummy_dep is None
            ):
                kv_cache_dummy_dep = unified_kv_cache_update(
                    key, value, attn.layer_name
                )
            step5_dsa_attention_with_output(
                query,
                key,
                value,
                output,
                attn.layer_name,
                dsa_proxy_query,
                dsa_proxy_key,
                dsa_proxy_weights,
                dsa_proxy_z,
                dsa_summary_cache_sum,
                dsa_summary_cache_count,
                dsa_csa_active_region_ids,
                dsa_csa_active_slot_by_region,
                dsa_csa_numerator,
                dsa_csa_denominator,
                dsa_csa_max,
                kv_cache_dummy_dep,
                *dsa_side_effect_tensors,
            )
        else:
            if (
                not attn.attn_backend.forward_includes_kv_cache_update
                and attn.kv_sharing_target_layer_name is None
                and kv_cache_dummy_dep is None
            ):
                kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
                    key, value, _encode_layer_name(attn.layer_name)
                )
            torch.ops.vllm.step5_dsa_attention_with_output(
                query,
                key,
                value,
                output,
                attn.layer_name,
                dsa_proxy_query,
                dsa_proxy_key,
                dsa_proxy_weights,
                dsa_proxy_z,
                dsa_summary_cache_sum,
                dsa_summary_cache_count,
                dsa_csa_active_region_ids,
                dsa_csa_active_slot_by_region,
                dsa_csa_numerator,
                dsa_csa_denominator,
                dsa_csa_max,
                kv_cache_dummy_dep,
                *dsa_side_effect_tensors,
            )
        return output.view(-1, hidden_size)

    def _dsa_summary_cache_side_effect_tensors(
        self,
    ) -> tuple[
        torch.Tensor | None,
        ...,
    ]:
        summary_cache = getattr(self.owner.attn.impl, "_summary_cache", None)
        if summary_cache is None:
            return (None,) * 14
        (
            csa_active_region_ids,
            csa_active_slot_by_region,
            csa_numerator,
            csa_denominator,
            csa_max,
        ) = typing.cast(Any, self.owner.attn.impl)._csa_summary_state(summary_cache)
        csa_layer = getattr(summary_cache, "_step5_csa_paged_layer", None)
        return (
            summary_cache.sum_cache,
            summary_cache.count_cache,
            summary_cache.mean_cache,
            csa_active_region_ids,
            csa_active_slot_by_region,
            csa_numerator,
            csa_denominator,
            csa_max,
            getattr(summary_cache, "_step5_csa_active_token_k", None),
            getattr(summary_cache, "_step5_csa_active_token_z", None),
            getattr(summary_cache, "_step5_csa_active_token_valid", None),
            self._get_dsa_order_token(summary_cache.mean_cache.device),
            getattr(csa_layer, "pd_raw_tail", None),
            getattr(csa_layer, "pd_raw_positions", None),
        )

    def _sparse_indexer_rope_parameters(
        self,
        *,
        proxy_dim: int,
        rope_dim: int,
    ) -> dict[str, Any]:
        rope_parameters = dict(self.owner._sparse_indexer_base_rope_parameters)
        rope_type = str(rope_parameters.get("rope_type", "default")).strip().lower()
        if rope_type == "none":
            rope_parameters["rope_type"] = "default"
        rope_parameters["partial_rotary_factor"] = float(rope_dim) / float(proxy_dim)
        return rope_parameters

    def _build_sparse_rotary_emb(self) -> nn.Module:
        rope_dim = int(self.sparse_config.sparse_indexer_rope_dim)
        proxy_dim = int(self.sparse_config.proxy_dim)
        return get_rope(
            head_size=proxy_dim,
            max_position=self.owner.max_position_embeddings,
            rope_parameters=self._sparse_indexer_rope_parameters(
                proxy_dim=proxy_dim,
                rope_dim=rope_dim,
            ),
            dtype=self.owner.params_dtype,
        )

    def _apply_sparse_indexer_rope(
        self,
        positions: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sparse_rotary_emb = self.sparse_rotary_emb
        proxy_dim = int(index_q.shape[-1])
        positions = positions.reshape(-1).to(device=index_q.device, dtype=torch.long)
        q_shape = tuple(index_q.shape)
        k_shape = tuple(index_k.shape)
        q = index_q.reshape(q_shape[0], -1, proxy_dim)
        k = index_k.reshape(k_shape[0], -1, proxy_dim)
        q, k = sparse_rotary_emb(positions, q, k)
        k = typing.cast(torch.Tensor, k)
        return q.reshape(q_shape), k.reshape(k_shape)

    def _resolve_fused_indexer_support(self, proxy_dim: int) -> bool:
        """Resolve (once) whether the fused indexer norm+RoPE kernel applies.

        The kernel does per-head RMSNorm(q) + LayerNorm(k) + NeoX partial RoPE
        in a single launch, matching the eager sparse_indexer_q_norm (RMSNorm),
        sparse_indexer_k_norm (LayerNorm) and _apply_sparse_indexer_rope path.
        """
        cached = self._fused_indexer_ok
        if cached is not None:
            return cached
        if not step5_envs.VLLM_STEP5_FUSE_INDEXER_NORM:
            # A/B switch: force the eager indexer norm+RoPE path.
            self._fused_indexer_ok = False
            return False
        rope_dim = int(self.sparse_config.sparse_indexer_rope_dim)
        interleaved = getattr(self.sparse_rotary_emb, "is_neox_style", True) is False
        ok = (
            not interleaved
            and rope_dim > 0
            and rope_dim % 8 == 0
            and rope_dim <= proxy_dim
            and proxy_dim % 8 == 0
        )
        self._fused_indexer_ok = ok
        return ok

    def _try_fused_indexer_norm_rope(
        self,
        positions: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_z: torch.Tensor,
        proxy_dim: int,
        num_q_heads: int,
        num_k_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        # z is a pure passthrough (no norm/rope); q/k/z are strided column-slices
        # of the fused qkv+indexer GEMM output.
        if not self._resolve_fused_indexer_support(proxy_dim):
            return None
        q_norm = self.owner.sparse_indexer_q_norm
        k_norm = self.owner.sparse_indexer_k_norm
        rope_dim = int(self.sparse_config.sparse_indexer_rope_dim)
        return fused_indexer_norm_rope_forward_impl(
            index_q,
            index_k,
            index_z,
            q_norm.weight,
            k_norm.weight,
            k_norm.bias,
            self._sparse_rope_cos,
            self._sparse_rope_sin,
            positions.reshape(-1),
            proxy_dim,
            num_q_heads,
            num_k_heads,
            rope_dim // 2,
            float(q_norm.variance_epsilon),
            1.0 if getattr(q_norm, "zero_centered", False) else 0.0,
        )

    def _project_sparse_indexer(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkzg: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        index_q, index_k, index_z, extra_dims = (
            self.owner.qkv_indexer_proj.split_indexer(qkzg)
        )
        weights, _ = self.owner.sparse_indexer_w(hidden_states)

        num_tokens = int(hidden_states.shape[0])
        proxy_dim = int(self.sparse_config.proxy_dim)
        q_width = int(index_q.shape[-1])
        k_width = int(index_k.shape[-1])
        num_q_heads = q_width // proxy_dim
        num_k_heads = k_width // proxy_dim
        num_local_kv_heads = int(self.owner.num_kv_heads)
        q_heads_per_kv = num_q_heads // num_local_kv_heads

        fused = self._try_fused_indexer_norm_rope(
            positions, index_q, index_k, index_z, proxy_dim, num_q_heads, num_k_heads
        )
        if fused is not None:
            # z is a contiguous passthrough emitted by the kernel; q/k are
            # normed+roped. This avoids the eager split/contiguous + rope ops.
            index_q, index_k, index_z = fused
            index_q = index_q.view(
                num_tokens, num_local_kv_heads, q_heads_per_kv, proxy_dim
            )
            index_k = index_k.view(num_tokens, num_k_heads, proxy_dim)
            index_z = index_z.view(num_tokens, num_k_heads, proxy_dim)
        else:
            index_k = self.owner.sparse_indexer_k_norm(index_k.contiguous())
            index_q = index_q.view(
                num_tokens,
                num_local_kv_heads,
                q_heads_per_kv,
                proxy_dim,
            ).contiguous()
            index_q = self.owner.sparse_indexer_q_norm(index_q)
            index_k = index_k.view(num_tokens, num_k_heads, proxy_dim).contiguous()
            index_q, index_k = self._apply_sparse_indexer_rope(
                positions, index_q, index_k
            )
            index_z = index_z.view(num_tokens, num_k_heads, proxy_dim).contiguous()

        weights = weights.view(
            num_tokens,
            num_local_kv_heads,
            q_heads_per_kv,
        )
        weights = weights.to(dtype=torch.float32)

        weights = weights * (float(q_heads_per_kv) ** -0.5)
        if self.owner.use_head_wise_attn_gate and extra_dims is None:
            raise RuntimeError("Sparse indexer gate output is missing.")
        return index_q, index_k, weights, index_z, extra_dims


class Step5MoE(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory

        self.tp_size = get_tensor_model_parallel_world_size()
        self.layer_idx = extract_layer_index(prefix)

        self.ep_size = get_ep_group().device_group.size()
        self.ep_rank = get_ep_group().device_group.rank()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        self.enable_eplb = parallel_config.enable_eplb
        self.n_routed_experts = config.moe_num_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        if self.tp_size > config.moe_num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.moe_num_experts}."
            )

        self.gate = Step5FP32RouterLinear(
            config.hidden_size,
            config.moe_num_experts,
            bias=False,
            quant_config=None,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.use_moe_router_bias = config.use_moe_router_bias
        if not self.use_moe_router_bias:
            raise ValueError("Step5 MoE currently requires use_moe_router_bias=true.")
        self.routed_scaling_factor = config.moe_router_scaling_factor
        self.router_bias = nn.Parameter(
            torch.zeros(config.moe_num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.need_fp32_gate = config.need_fp32_gate
        if not self.need_fp32_gate:
            raise ValueError(
                "Step5 MoE requires need_fp32_gate=true for stable router logits."
            )

        activation = "silu"
        swiglu_limits = config.swiglu_limits or []
        swiglu_limit = (
            swiglu_limits[self.layer_idx]
            if self.layer_idx < len(swiglu_limits)
            else None
        )
        if swiglu_limit not in (None, 0):
            if not isinstance(swiglu_limit, (int, float)):
                raise ValueError(
                    "Step5 swiglu_limits entries must be numeric, got "
                    f"{swiglu_limit!r}."
                )
            swiglu_limit = float(swiglu_limit)
            if swiglu_limit != 7.0:
                raise ValueError(
                    "Step5 fused MoE supports only swiglu_limit=7.0, got "
                    f"{swiglu_limit}."
                )
            activation = "swiglustep"
            logger.debug(
                "step5 layer_idx: %s, activation: %s, limit: %s",
                self.layer_idx,
                activation,
                swiglu_limit,
            )

        dp_size = get_dp_group().world_size
        from ..config import resolve_sequence_parallel

        effective_sequence_parallel = resolve_sequence_parallel(
            vllm_config,
            self.tp_size,
            replicate_shared=bool(step5_envs.VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT),
        )
        use_all2all_kernels = _step5_use_all2all_kernels(
            self.tp_size,
            dp_size,
            get_pcp_group().world_size,
            parallel_config.enable_expert_parallel,
            effective_sequence_parallel,
        )
        self.replicate_shared_expert = (
            step5_envs.VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT
        )
        if self.replicate_shared_expert and not (
            self.tp_size > 1
            and use_all2all_kernels
            and not effective_sequence_parallel
            and parallel_config.all2all_backend
            in ("deepep_low_latency", "deepep_high_throughput")
        ):
            raise ValueError(
                "VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT=1 requires TP>1, "
                "DeepEP HT/LL all2all kernels, and sequence parallelism disabled."
            )
        self.fuse_all_reduce, reduce_results = _step5_moe_reduce_policy(
            self.tp_size,
            dp_size,
            use_all2all_kernels=use_all2all_kernels,
        )
        defer_ag_rs_all_reduce = (
            use_all2all_kernels
            and parallel_config.all2all_backend == "allgather_reducescatter"
            and not effective_sequence_parallel
        )
        # AG/RS reduces across DP ranks, leaving routed and shared TP partials.
        # Sum those partials in the decoder before a single TP all-reduce.
        # DeepEP already reduced routed output, so only shared needs reducing.
        self.deferred_final_all_reduce = (
            not self.fuse_all_reduce
            and self.tp_size > 1
            and (not use_all2all_kernels or defer_ag_rs_all_reduce)
        )
        self.reduce_shared_expert = (
            use_all2all_kernels
            and self.tp_size > 1
            and not effective_sequence_parallel
            and not self.deferred_final_all_reduce
            and not self.replicate_shared_expert
        )

        shared_quant_config = quant_config
        self.share_expert = Step5MLP(
            config=config,
            hidden_size=self.hidden_size,
            intermediate_size=config.share_expert_dim,
            hidden_act="silu",
            reduce_results=reduce_results,
            is_sequence_parallel=effective_sequence_parallel,
            quant_config=shared_quant_config,
            prefix=f"{prefix}.share_expert",
            replicate_weights=self.replicate_shared_expert,
        )
        if self.replicate_shared_expert:
            # DeepEP returns a complete routed output. Both shared projections
            # now load full weights (disable_tp=True), so no shared AR is needed.
            # Do not enable this for AG/RS: its routed output still has TP partials.
            logger.warning_once(
                "Step5 shared experts replicated across TP%d: "
                "full gate/up/down weights per rank; shared-expert TP AR disabled "
                "(gate_up_tp=%d, down_tp=%d).",
                self.tp_size,
                self.share_expert.gate_up_proj.tp_size,
                self.share_expert.down_proj.tp_size,
            )
        # Keep the shared expert outside FusedMoEFactory so Step5 can combine
        # shared and routed outputs in FP32 before the final all-reduce.
        # Step5 selects experts with a correction bias but computes routed
        # weights from the unbiased sigmoid scores.
        custom_routing_function = functools.partial(
            router_bias_func,
            router_bias=self.router_bias,
            routed_scaling_factor=config.moe_router_scaling_factor,
            sequence_parallel_rank=(
                get_tensor_model_parallel_rank() if effective_sequence_parallel else 0
            ),
        )
        self.experts = FusedMoEFactory(
            num_experts=config.moe_num_experts,
            top_k=config.moe_top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=reduce_results,
            renormalize=config.norm_expert_weight,
            quant_config=quant_config,
            activation=activation,
            # Backend selection runs inside the factory. Pass the clamp before
            # it selects/constructs BatchedDeepGemmExperts for DeepEP LL.
            swiglu_limit=swiglu_limit if activation == "swiglustep" else None,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "moe_router_activation", "sigmoid"),
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=config.moe_router_scaling_factor,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=effective_sequence_parallel,
            router_logits_dtype=torch.float32,
            custom_routing_function=custom_routing_function,
        )
        # until after the shared/routed add. DeepEP must keep this flag False.
        if self.deferred_final_all_reduce:
            self.experts.moe_config.skip_final_all_reduce = True
        # Shared/routed dispatch looks the layer up by key; the grouped fusion
        # itself stays disabled, so the state slot is always None.
        self._shared_group_state = None
        self._shared_routed_key = register_moe_layer(self)

    def _forward_serial(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shared_output = self.share_expert(hidden_states)

        if getattr(self.experts, "is_internal_router", False):
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states
            )
        else:
            assert router_logits is not None
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        # Kept separate so _forward_ffn can combine in fp32 and all-reduce after.
        return shared_output, routed_output

    def _forward_shared_dispatch_overlap(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the shared expert concurrently with routed-expert dispatch.

        The shared expert only reads the post-norm hidden states, so it is
        independent of DeepEP dispatch/combine. Dispatch runs on the comm
        stream with low SM occupancy while the routed GEMMs need the full
        SMs; running the shared expert on the aux stream lets its GEMMs
        overlap dispatch instead of serializing before it. The aux stream
        is joined before returning, so numerics match the serial path.
        """
        from vllm.utils.torch_utils import aux_stream, current_stream

        main_stream = current_stream()
        overlap_stream = aux_stream()
        if overlap_stream is None:
            return self._forward_serial(hidden_states, router_logits)
        try:
            overlap_stream.wait_stream(main_stream)
            hidden_states.record_stream(overlap_stream)
        except Exception:
            return self._forward_serial(hidden_states, router_logits)
        with torch.cuda.stream(overlap_stream):
            shared_output = self.share_expert(hidden_states)
        shared_ready = torch.cuda.Event()
        shared_ready.record(overlap_stream)
        if getattr(self.experts, "is_internal_router", False):
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states
            )
        else:
            assert router_logits is not None
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )
        main_stream.wait_event(shared_ready)
        shared_output.record_stream(main_stream)
        return shared_output, routed_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_is_sequence_parallel: bool = False,
        router_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)
        if router_input is not None:
            router_input = router_input.view(-1, hidden_dim)
        # Sequence-parallel state is carried by the runner's FusedMoEConfig.
        if (
            self.experts.moe_config.is_sequence_parallel
            and not input_is_sequence_parallel
        ):
            hidden_states = sequence_parallel_chunk(hidden_states)
            if router_input is not None:
                router_input = sequence_parallel_chunk(router_input)

        if getattr(self.experts, "is_internal_router", False):
            return torch.ops.vllm.step5_shared_routed(
                hidden_states,
                hidden_states,
                self._shared_routed_key,
                0,
            )
        # TODO(bnell): this gate could be moved into the MoERunner?
        router_logits, _ = self.gate(
            hidden_states if router_input is None else router_input
        )
        return torch.ops.vllm.step5_shared_routed(
            hidden_states,
            router_logits,
            self._shared_routed_key,
            1,
        )


class Step5DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.fp32_residual_connection = config.fp32_residual_connection
        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        # Step5 uses layer_types to decide which layers are SWA. Preserve
        # the cache-config window, then clear it only on this layer's copy;
        # otherwise a window supplied via --sliding-window is lost and every
        # layer uses a full attention manager.
        sliding_window = getattr(config, "sliding_window", None)
        if sliding_window is None:
            # Multimodal step5 keeps sliding_window under the nested text config;
            # hf_text_config resolves to it (or to hf_config when not nested).
            sliding_window = getattr(
                vllm_config.model_config.hf_text_config, "sliding_window", None
            )
        if sliding_window is None and cache_config is not None:
            sliding_window = cache_config.sliding_window
        if cache_config is not None:
            cache_config = copy.copy(cache_config)
            cache_config.sliding_window = None
        sparse_config = get_step5_sparse_config(config)
        checkpoint_has_dsa_layers = checkpoint_has_step5_sparse_config(config)
        use_dsa_for_layer = (
            sparse_config is not None
            and _is_step5_full_attention_layer(config, layer_idx, sparse_config)
        )
        if config.att_impl_type == "GQA":
            norm_dtype = get_step5_norm_dtype(config)
            num_attention_heads = None
            num_attention_groups = None
            head_dim = None
            layer_types = _get_step5_layer_types(config)
            if (
                getattr(config, "attention_other_setting", None)
                and layer_idx < len(layer_types)
                and layer_types[layer_idx]
                == config.attention_other_setting["attention_type"]
            ):
                num_attention_heads = config.attention_other_setting[
                    "num_attention_heads"
                ]
                num_attention_groups = config.attention_other_setting[
                    "num_attention_groups"
                ]
                head_dim = config.attention_other_setting["head_dim"]
            partial_rotary_factors = getattr(config, "partial_rotary_factors", [])
            partial_rotary_factor = float(
                _per_layer_value(
                    partial_rotary_factors,
                    layer_idx,
                    name="partial_rotary_factors",
                    default=1.0,
                )
            )
            max_position = getattr(config, "max_position_embeddings", None)
            if max_position is None:
                max_position = vllm_config.model_config.max_model_len
            # RoPE caches are position-indexed LUTs: entry i depends only on
            # theta and dim, never on the table length (default and llama3
            # rope). Scheduled positions are bounded by max_model_len, and the
            # MTP draft can evaluate up to num_speculative_tokens positions
            # past the verified region, so size the tables to that limit rather
            # than the checkpoint's declared max_position_embeddings (1M here,
            # 4x more than this server can reach). min() only lowers the value,
            # so a deployment serving beyond the declared length keeps today's
            # behavior.
            spec_decode_slack = 0
            if vllm_config.speculative_config is not None:
                spec_decode_slack = (
                    int(vllm_config.speculative_config.num_speculative_tokens or 0) + 1
                )
            max_position = min(
                int(max_position),
                int(vllm_config.model_config.max_model_len) + spec_decode_slack,
            )
            self.self_attn = Step5Attention(
                hidden_size=self.hidden_size,
                num_heads=num_attention_heads
                if num_attention_heads
                else config.num_attention_heads,
                max_position=max_position,
                num_kv_heads=num_attention_groups
                if num_attention_groups
                else config.num_attention_groups,
                rope_theta=config.rope_theta,
                rms_norm_eps=config.rms_norm_eps,
                qkv_bias=getattr(config, "attention_bias", False),
                head_dim=head_dim if head_dim else getattr(config, "head_dim", None),
                cache_config=cache_config,
                quant_config=quant_config,
                rope_scaling=getattr(config, "rope_scaling", None),
                sliding_window=sliding_window,
                use_head_wise_attn_gate=getattr(
                    config, "use_head_wise_attn_gate", False
                ),
                layer_types=layer_types,
                use_rope_layers=getattr(config, "use_rope_layers", []),
                yarn_only_types=getattr(config, "yarn_only_types", []),
                swa_num_attention_heads=getattr(
                    config, "swa_num_attention_heads", None
                ),
                partial_rotary_factor=partial_rotary_factor,
                prefix=f"{prefix}.self_attn",
                zero_centered=config.zero_centered,
                vllm_config=vllm_config,
                sparse_config=sparse_config if use_dsa_for_layer else None,
                model_has_dsa_layers=checkpoint_has_dsa_layers,
                norm_dtype=norm_dtype,
            )
        else:
            raise ValueError(
                f"Unsupported attention implementation: {config.att_impl_type}"
            )
        self.use_moe = False
        self.tp_group = get_tp_group()
        self.use_fused_all_reduce = (
            get_tensor_model_parallel_world_size() > 1
            and get_dp_group().world_size == 1
        )
        if self.use_fused_all_reduce:
            logger.warning_once("Step5 fused all-reduce is enabled.")
        else:
            logger.warning_once("Step5 fused all-reduce is disabled.")
        self.moe_ffn_bf16_all_reduce = bool(
            step5_envs.VLLM_METAX_STEP5_MOE_FFN_BF16_ALL_REDUCE
        )
        if self.moe_ffn_bf16_all_reduce:
            logger.warning_once("Step5 MoE FFN all-reduce runs in bfloat16.")

        moe_layers_idx = _get_step5_moe_layer_indices(config)
        if layer_idx in moe_layers_idx:
            self.moe = Step5MoE(
                vllm_config,
                prefix=f"{prefix}.moe",
            )
            self.use_moe = True
        else:
            self.mlp = Step5MLP(
                config=config,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act="silu",
                quant_config=quant_config,
                reduce_results=True,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = make_step5_rms_norm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
            dtype=norm_dtype,
        )
        self.post_attention_layernorm = make_step5_rms_norm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
            dtype=norm_dtype,
        )
        # Both norms are built the same way; only Step5RMSNorm consumes the
        # activation dtype, stock RMSNorm still needs the promoted fp32 stream.
        self.norm_takes_activation_dtype = bool(
            getattr(self.input_layernorm, "takes_activation_dtype", False)
        )
        self.prefix = prefix
        self.use_attention_o_proj_reduce_scatter = (
            self.use_moe
            and self.moe.experts.moe_config.is_sequence_parallel
            and self.tp_group.world_size > 1
        )
        if self.use_attention_o_proj_reduce_scatter:
            logger.info_once(
                "Step5 SP: attention o_proj reduce-scatter, local MoE, "
                "then residual all-gather."
            )

    def add_and_maybe_inplace_all_reduce(
        self, in1: torch.Tensor, in2: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self._cast_for_residual(in1) + self._cast_for_residual(in2)
        if not self.use_fused_all_reduce:
            return hidden_states
        return self.tp_group.all_reduce(hidden_states)

    def _cast_for_param_op(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.fp32_residual_connection:
            return hidden_states
        return hidden_states.to(torch.bfloat16)

    def _cast_for_residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.fp32_residual_connection:
            return hidden_states
        return hidden_states.to(torch.float32)

    def _cast_for_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Dtype a layer output's TP all-reduce runs in.

        ``fp32_residual_connection`` promotes the residual *stream*; an FFN
        output is not part of that stream -- the next fused add+rms-norm reads
        it in the activation dtype -- so a fp32 reduce spends twice the ring
        bytes for one rounding the reduce is about to undo.
        """
        if self.moe_ffn_bf16_all_reduce:
            return tensor.to(torch.bfloat16)
        return self._cast_for_residual(tensor)

    def _all_reduce_ffn(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = self._cast_for_all_reduce(tensor)
        if self.use_fused_all_reduce:
            return self.tp_group.all_reduce(tensor)
        return tensor_model_parallel_all_reduce(tensor)

    def _combine_expert_outputs(
        self, moe_output: torch.Tensor, shared_output: torch.Tensor
    ) -> torch.Tensor:
        """Sum the routed and shared expert outputs.

        With the bf16 reduce the sum is consumed in bf16 anyway, so adding in
        bf16 -- one rounding, bit-identical to an fp32 sum cast to bf16 --
        removes the two fp32 casts instead of adding a rounding the reduce
        applies to its input regardless.
        """
        if self.moe_ffn_bf16_all_reduce:
            return moe_output + shared_output
        return self._cast_for_residual(moe_output) + self._cast_for_residual(
            shared_output
        )

    def _apply_residual_norm(
        self,
        norm: nn.Module,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.norm_takes_activation_dtype
            and self.fp32_residual_connection
            and hidden_states.dtype == torch.float32
        ):
            # The mcoplib op writes the BF16 activation directly while keeping
            # the FP32 input and residual stream at their original precision.
            output = torch.empty(
                hidden_states.shape,
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            return norm(hidden_states, residual, output=output)
        return norm(hidden_states, residual)

    def _sp_add_norm_and_all_gather(
        self,
        moe_output: torch.Tensor,
        shared_output: torch.Tensor,
        residual: torch.Tensor,
        next_input_layernorm: nn.Module,
        orig_num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the sharded FP32 residual, run the next layer's input_layernorm
        locally on the shard, and all-gather only the normalized BF16 activation.
        """
        if (
            isinstance(next_input_layernorm, Step5RMSNorm)
            and residual.dtype == torch.float32
            and next_input_layernorm.weight.dtype == torch.float32
            and moe_output.dtype == shared_output.dtype
            and moe_output.dtype in (torch.bfloat16, torch.float16)
        ):
            normed_shard, residual = next_input_layernorm.forward_dual_add(
                moe_output, shared_output, residual
            )
        else:
            ffn_output = self._cast_for_residual(moe_output) + self._cast_for_residual(
                shared_output
            )
            normed_shard, residual = self._apply_residual_norm(
                next_input_layernorm, ffn_output, residual
            )
            normed_shard = self._cast_for_param_op(normed_shard)
        hidden_states = tensor_model_parallel_all_gather(normed_shard, dim=0)
        if torch.compiler.is_compiling() or hidden_states.shape[0] != orig_num_tokens:
            hidden_states = hidden_states[:orig_num_tokens]
        return hidden_states, residual

    def _forward_ffn(
        self,
        hidden_states: torch.Tensor,
        input_is_sequence_parallel: bool = False,
        residual: torch.Tensor | None = None,
        orig_num_tokens: int | None = None,
        router_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_moe:
            shared_output, moe_output = self.moe(
                hidden_states,
                input_is_sequence_parallel=input_is_sequence_parallel,
                router_input=router_input,
            )
            if self.moe.experts.moe_config.is_sequence_parallel:
                if input_is_sequence_parallel:
                    assert residual is not None
                    assert orig_num_tokens is not None
                    ffn_output = self._cast_for_residual(
                        moe_output
                    ) + self._cast_for_residual(shared_output)
                    hidden_states = tensor_model_parallel_all_gather(
                        ffn_output + residual, dim=0
                    )
                    if (
                        torch.compiler.is_compiling()
                        or hidden_states.shape[0] != orig_num_tokens
                    ):
                        hidden_states = hidden_states[:orig_num_tokens]
                    return hidden_states
                ffn_output = tensor_model_parallel_all_gather(
                    self._cast_for_residual(moe_output)
                    + self._cast_for_residual(shared_output),
                    dim=0,
                )
                return ffn_output[: hidden_states.shape[0]]
            # DeepEP: routed output is already reduced. All-reduce only the
            # shared expert's TP partial. All-reducing the sum would scale
            # the routed output by tp_size.
            if self.moe.reduce_shared_expert:
                shared_output = self._all_reduce_ffn(shared_output)
            # Combine shared and routed expert outputs
            combined = self._combine_expert_outputs(moe_output, shared_output)
            # fuse_all_reduce (tp>1, dp==1): neither path reduced, so
            # all-reduce the sum here. deferred_final_all_reduce (tp>1,
            # dp>1, no DeepEP): same, after the add. DeepEP takes
            # neither branch; the shared partial was reduced above.
            if self.moe.fuse_all_reduce:
                return self._all_reduce_ffn(combined)
            if self.moe.deferred_final_all_reduce:
                # This also completes AG/RS's DP-only combine: routed and
                # shared TP partials are summed before one final all-reduce.
                return self._all_reduce_ffn(combined)
            return combined
        return self.mlp(hidden_states)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        residual_is_owned: bool = False,
        residual_is_sharded: bool = False,
        input_is_normalized: bool = False,
        next_input_layernorm: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        use_attention_o_proj_reduce_scatter = (
            self.use_attention_o_proj_reduce_scatter and hidden_states.dim() == 2
        )
        orig_num_tokens = hidden_states.shape[0]
        # Layer 0 has nothing to add. Later layers fuse the previous FFN
        # residual into this RMSNorm (mcoplib fused_add_rms_norm).
        # When the previous SP layer already ran this layer's input_layernorm
        # on its local shard and all-gathered the normalized BF16 activation,
        # hidden_states is ready for attention and residual is already sharded.
        if not input_is_normalized:
            if residual is None:
                # The residual stream starts here, in fp32 when the model asks for
                # it. A norm that consumes the activation dtype keeps the kernel's
                # mixed-dtype path; stock RMSNorm reads the promoted stream.
                residual = self._cast_for_residual(hidden_states)
                hidden_states = self.input_layernorm(
                    hidden_states if self.norm_takes_activation_dtype else residual
                )
            else:
                hidden_states, residual = self._apply_residual_norm(
                    self.input_layernorm, hidden_states, residual
                )
            hidden_states = self._cast_for_param_op(hidden_states)
        else:
            assert residual is not None

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            reduce_scatter_output=use_attention_o_proj_reduce_scatter,
        )
        if not self.norm_takes_activation_dtype:
            hidden_states = self._cast_for_residual(hidden_states)
        # Keep the BF16 activation for experts and write a separate FP32 result
        # for the router, avoiding the post-norm BF16 -> FP32 copy.
        router_input = None
        if (
            self.use_moe
            and not getattr(self.moe.experts, "is_internal_router", False)
            and isinstance(self.post_attention_layernorm, Step5RMSNorm)
            and hidden_states.dtype == torch.bfloat16
            and residual.dtype == torch.float32
            and self.post_attention_layernorm.weight.dtype == torch.float32
        ):
            hidden_states = hidden_states.contiguous()
            router_input = torch.empty(
                hidden_states.shape,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            tp_size = self.tp_group.world_size
            if (
                use_attention_o_proj_reduce_scatter
                and not residual_is_sharded
                and residual_is_owned
                and not torch.compiler.is_compiling()
                and orig_num_tokens % tp_size == 0
                and residual.is_contiguous()
            ):
                start_row = self.tp_group.rank_in_group * hidden_states.shape[0]
                residual = self.post_attention_layernorm.forward_with_residual_shard(
                    hidden_states, residual, start_row, router_input
                )
            else:
                if use_attention_o_proj_reduce_scatter and not residual_is_sharded:
                    residual = sequence_parallel_chunk(residual)
                _, residual = self.post_attention_layernorm(
                    hidden_states, residual, output=router_input
                )
        else:
            if use_attention_o_proj_reduce_scatter and not residual_is_sharded:
                residual = sequence_parallel_chunk(residual)
            hidden_states, residual = self._apply_residual_norm(
                self.post_attention_layernorm, hidden_states, residual
            )

        hidden_states = self._cast_for_param_op(hidden_states)

        if use_attention_o_proj_reduce_scatter and next_input_layernorm is not None:
            shared_output, moe_output = self.moe(
                hidden_states,
                input_is_sequence_parallel=True,
                router_input=router_input,
            )
            return self._sp_add_norm_and_all_gather(
                moe_output,
                shared_output,
                residual,
                next_input_layernorm,
                orig_num_tokens,
            )

        ffn_output = self._forward_ffn(
            hidden_states,
            input_is_sequence_parallel=use_attention_o_proj_reduce_scatter,
            residual=residual if use_attention_o_proj_reduce_scatter else None,
            orig_num_tokens=(
                orig_num_tokens if use_attention_o_proj_reduce_scatter else None
            ),
            router_input=router_input,
        )
        if use_attention_o_proj_reduce_scatter:
            # Sequence-parallel all-gather already added this residual.
            return ffn_output, None
        if not self.norm_takes_activation_dtype:
            ffn_output = self._cast_for_residual(ffn_output)
        # Leave ffn_output + residual for the next input_layernorm.
        return ffn_output, residual


@support_torch_compile
class Step5Model(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        self.vocab_size = config.vocab_size
        self.config = config
        self.fp32_residual_connection = config.fp32_residual_connection
        logger.info(
            "Step5 fp32_residual_connection: %s",
            self.fp32_residual_connection,
        )

        self.moe_num_experts = config.moe_num_experts
        self.parallel_config = vllm_config.parallel_config

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Step5DecoderLayer(
                vllm_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            norm_dtype = get_step5_norm_dtype(config)
            self.norm = make_step5_rms_norm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                zero_centered=config.zero_centered,
                dtype=norm_dtype,
            )
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _cast_for_residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.fp32_residual_connection:
            return hidden_states
        return hidden_states.to(torch.float32)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
        # The PP receive buffer is allocated in the activation dtype. Keep
        # that dtype across the boundary even when the local residual stream
        # is promoted to FP32 for numerical stability.
        pp_intermediate_dtype = hidden_states.dtype
        # The fp32 residual stream is opened by layer 0 (see
        # Step5DecoderLayer.forward), which lets this rank's first RMSNorm run
        # on the activation dtype instead of a promoted fp32 copy.
        residual = None
        # A dtype conversion on entry creates private residual storage. An
        # SP layer also creates fresh storage when it gathers the next input.
        residual_is_owned = (
            self.fp32_residual_connection and hidden_states.dtype != torch.float32
        )
        residual_is_sharded = False
        input_is_normalized = False
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            next_layer = self.layers[i + 1] if i + 1 < self.end_layer else None
            handoff_next = (
                layer.use_attention_o_proj_reduce_scatter
                and next_layer is not None
                and getattr(next_layer, "use_attention_o_proj_reduce_scatter", False)
                and hidden_states.dim() == 2
            )
            next_input_layernorm = (
                next_layer.input_layernorm
                if handoff_next and next_layer is not None
                else None
            )
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                residual_is_owned=residual_is_owned,
                residual_is_sharded=residual_is_sharded,
                input_is_normalized=input_is_normalized,
                next_input_layernorm=next_input_layernorm,
            )
            if handoff_next:
                residual_is_owned = True
                residual_is_sharded = True
                input_is_normalized = True
            else:
                residual_is_owned = residual_is_owned or residual is None
                residual_is_sharded = False
                input_is_normalized = False
        # No following input_layernorm on this rank (PP boundary or final norm).
        if residual is not None:
            hidden_states = hidden_states + residual

        if not get_pp_group().is_last_rank:
            hidden_states = cast_step5_pp_intermediate(
                hidden_states, pp_intermediate_dtype
            )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                }
            )

        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm.distributed.eplb.eplb_state import EplbState
        from vllm.model_executor.layers.fused_moe import (
            fused_moe_make_expert_params_mapping,
        )
        from vllm.model_executor.model_loader.weight_utils import (
            default_weight_loader,
            maybe_remap_kv_scale_name,
        )

        config = self.config
        if config.num_attention_groups <= 1:
            raise ValueError(
                "Step5 weight loading currently supports only GQA "
                "(num_attention_groups > 1)."
            )
        stacked_params_mapping: list[tuple[str, str, str | int]] = [
            # (param_name, shard_name, shard_id)
            ("qkvg_proj", "q_proj", 0),
            ("qkvg_proj", "k_proj", 1),
            ("qkvg_proj", "v_proj", 2),
            ("qkvg_proj", "g_proj", 3),
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("qkv_indexer_proj", "q_proj", "q"),
            ("qkv_indexer_proj", "k_proj", "k"),
            ("qkv_indexer_proj", "v_proj", "v"),
            ("qkv_indexer_proj", "sparse_indexer_q", "index_q"),
            ("qkv_indexer_proj", "sparse_indexer_k", "index_k"),
            ("qkv_indexer_proj", "sparse_indexer_z", "index_z"),
            ("qkv_indexer_proj", "g_proj", "index_g"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        # Quantized expert wrappers insert base_layer into parameter names.
        base_layer = (
            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
        )
        # Old packed 3D format: .moe.gate_proj.weight [num_experts, out, in]
        expert_params_mapping = [
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight",
                ".moe.gate_proj.weight",
                "w1",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight",
                ".moe.up_proj.weight",
                "w3",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w2_weight",
                ".moe.down_proj.weight",
                "w2",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight_scale_2",
                ".moe.gate_proj.weight_scale_2",
                "w1",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight_scale_2",
                ".moe.up_proj.weight_scale_2",
                "w3",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w2_weight_scale_2",
                ".moe.down_proj.weight_scale_2",
                "w2",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight_scale",
                ".moe.gate_proj.weight_scale",
                "w1",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_weight_scale",
                ".moe.up_proj.weight_scale",
                "w3",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w2_weight_scale",
                ".moe.down_proj.weight_scale",
                "w2",
            ),
            # Required due to the Step3 HF model's packed expert format:
            # input scales are stored as moe.{gate,up,down}_proj.input_scale
            # rather than the standard per-expert format handled generically.
            (
                f".moe.experts.routed_experts.{base_layer}w13_input_scale",
                ".moe.gate_proj.input_scale",
                "w1",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w13_input_scale",
                ".moe.up_proj.input_scale",
                "w3",
            ),
            (
                f".moe.experts.routed_experts.{base_layer}w2_input_scale",
                ".moe.down_proj.input_scale",
                "w2",
            ),
        ]
        num_redundant_experts = self.parallel_config.eplb_config.num_redundant_experts
        physical_to_logical_map = (
            EplbState.build_initial_global_physical_to_logical_map(
                self.moe_num_experts, num_redundant_experts
            )
        )
        # New per-expert format: .moe.experts.E.gate_proj.weight_packed [out, in]
        per_expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.moe_num_experts,
            num_redundant_experts=num_redundant_experts,
        )

        disable_moe_stacked_params = [data[1] for data in expert_params_mapping]

        def _load_weight(name: str, loaded_weight: torch.Tensor) -> set[str]:
            loaded_params: set[str] = set()
            if name.startswith("model."):
                local_name = name[len("model.") :]
                full_name = name
            else:
                local_name = name
                full_name = f"model.{name}" if name else "model"

            # Reject malformed or unsupported layers beyond the main stack.
            if full_name.startswith("model.layers."):
                layer_prefix = ".".join(full_name.split(".", 3)[:3])
                layer_idx = extract_layer_index(layer_prefix)
                if layer_idx >= config.num_hidden_layers:
                    return loaded_params

            remapped_name = maybe_remap_kv_scale_name(local_name, params_dict)
            if remapped_name is None:
                return loaded_params
            local_name = remapped_name

            # Per-expert MoE weights (new format from LLM Compressor):
            # .moe.experts.{E}.{gate,up,down}_proj.{weight_packed,scale,...}
            # Each weight is individual per-expert, not stacked 3D.
            if ".moe.experts." in local_name:
                is_expert_weight = False
                for mapping in per_expert_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in local_name:
                        continue
                    is_expert_weight = True
                    name_mapped = local_name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    if name_mapped not in params_dict:
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(
                        Callable[..., bool], param.weight_loader
                    )
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                if (
                    not is_expert_weight
                    and not is_pp_missing_parameter(local_name, self)
                    and local_name in params_dict
                ):
                    # Not an expert proj — use default loader
                    # (e.g. share_expert weights if they matched)
                    param = params_dict[local_name]
                    fallback_weight_loader = getattr(
                        param,
                        "weight_loader",
                        default_weight_loader,
                    )
                    fallback_weight_loader(param, loaded_weight)
                    loaded_params.add(local_name)
                return loaded_params

            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if weight_name not in local_name:
                    continue
                if any(
                    disable_moe_stacked_param in local_name
                    for disable_moe_stacked_param in disable_moe_stacked_params
                ):
                    continue
                replaced_name = local_name.replace(weight_name, param_name)
                if is_pp_missing_parameter(replaced_name, self):
                    continue
                if replaced_name not in params_dict:
                    continue
                param = params_dict[replaced_name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(replaced_name)
                break
            else:
                for param_name, weight_name, shard_id in expert_params_mapping:
                    if weight_name not in local_name:
                        continue
                    replaced_name = local_name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(replaced_name, self):
                        continue
                    if (
                        replaced_name.endswith(".bias")
                        or replaced_name.endswith("_bias")
                    ) and replaced_name not in params_dict:
                        continue
                    if replaced_name not in params_dict:
                        continue
                    param = params_dict[replaced_name]
                    weight_loader = param.weight_loader
                    moe_expert_num = self.moe_num_experts
                    if (
                        loaded_weight.ndim == 0
                        or loaded_weight.shape[0] != moe_expert_num
                    ):
                        raise ValueError(
                            "Step5 expert tensor has an unexpected leading "
                            f"dimension: expected {moe_expert_num}, got "
                            f"{tuple(loaded_weight.shape)} for {replaced_name}."
                        )
                    for expert_id, logical_id in enumerate(physical_to_logical_map):
                        weight_loader(
                            param,
                            loaded_weight[logical_id],
                            replaced_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    loaded_params.add(replaced_name)
                    break
                else:
                    if is_pp_missing_parameter(local_name, self):
                        return loaded_params
                    if "expert_bias" in local_name:
                        logger.warning_once("Ignoring unsupported expert_bias weight.")
                        return loaded_params
                    if local_name not in params_dict:
                        return loaded_params
                    param = params_dict[local_name]
                    fallback_weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    try:
                        fallback_weight_loader(param, loaded_weight)
                    except Exception:
                        logger.error(
                            "Failed to load %s: checkpoint shape=%s, "
                            "parameter shape=%s",
                            local_name,
                            tuple(loaded_weight.shape),
                            tuple(param.shape),
                        )
                        raise

                    loaded_params.add(local_name)
            return loaded_params

        is_mxfp4 = (
            getattr(self.vllm_config.quant_config, "quant_format", None)
            == "mxfp4-pack-quantized"
        )
        packed_count = scale_count = 0
        for name, loaded_weight in skip_spec_layers(weights, config):
            adapted = False
            if is_mxfp4 and name.rpartition(".")[0].endswith(
                (".gate_proj", ".up_proj", ".down_proj")
            ):
                # llmc writes packed E2M1 as .weight. vLLM registers
                # .weight_packed, and stores E8M0 exponent bytes in U8.
                if loaded_weight.dtype == torch.uint8 and name.endswith(".weight"):
                    name += "_packed"
                    adapted = True
                elif loaded_weight.dtype == torch.float8_e8m0fnu and name.endswith(
                    ".weight_scale"
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                    adapted = True
            loaded = _load_weight(name, loaded_weight)
            if adapted:
                local_name = name.removeprefix("model.")
                if not loaded and local_name.startswith("layers."):
                    idx = int(local_name.split(".", 2)[1])
                    if self.start_layer <= idx < self.end_layer:
                        raise ValueError(
                            f"Unmapped Step5 MXFP4 checkpoint tensor: {name}"
                        )
                if loaded:
                    if name.endswith(".weight_packed"):
                        packed_count += 1
                    else:
                        scale_count += 1
            loaded_params.update(loaded)
        if is_mxfp4:
            logger.info(
                "Step5 llmc MXFP4 loader: %d packed, %d E8M0 tensors",
                packed_count,
                scale_count,
            )
        return loaded_params


STEP5_SHARE_EXPERT_MAPPER = WeightsMapper(
    orig_to_new_regex={
        re.compile(r"(?<!\.moe)\.share_expert\."): ".moe.share_expert.",
    },
)


class Step5ForCausalLM(nn.Module, SupportsPP, MixtureOfExperts):
    # Required so quantization exclude lists match fused module prefixes.
    packed_modules_mapping = STEP5_PACKED_MODULES_MAPPING
    # The custom loader returns the complete loaded-parameter set.
    _enable_weights_track_by_default = True

    hf_to_vllm_mapper = (
        WeightsMapper(
            orig_to_new_regex={re.compile(r"^vit_large_projector\.weight$"): None}
        )
        | STEP5_SHARE_EXPERT_MAPPER
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        if not current_platform.is_cuda_alike():
            raise NotImplementedError(
                "Step5 currently requires the CUDA/Optimus backend; no "
                "Ascend/CPU model adapter is registered for this architecture."
            )
        self.vllm_config = vllm_config
        model_config = vllm_config.model_config
        valid_vocab_size = _require_resolved_valid_vocab_size(model_config)
        config = model_config.hf_config
        self.config = config
        self.fp32_residual_connection = config.fp32_residual_connection
        self.model = Step5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.num_moe_layers: int
        self.num_expert_groups: int
        self.num_shared_experts: int
        self.num_logical_experts: int
        self.num_physical_experts: int
        self.num_local_physical_experts: int
        self.num_routed_experts: int
        self.num_redundant_experts: int
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            # NOTE(metax): vLLM 0.33 dropped the `valid_vocab_size` keyword and
            # trims padded vocabulary through `org_vocab_size`.
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                org_vocab_size=valid_vocab_size,
            )
        else:
            self.lm_head = PPMissingLayer()

        # Set MoE hyperparameters
        self.moe_layers: list[Any] = []
        example_layer: Step5MoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            assert isinstance(layer, Step5DecoderLayer)
            if hasattr(layer, "moe") and isinstance(layer.moe, Step5MoE):
                example_layer = layer.moe
                self.moe_layers.append(layer.moe.experts)

        _set_step5_moe_protocol_metadata(self, example_layer)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(torch.bfloat16)
        hidden_states = self.model.norm(hidden_states)
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if self.num_local_physical_experts != num_local_physical_experts:
            raise ValueError(
                "Step5 EPLB cannot change the number of local physical experts: "
                f"expected={self.num_local_physical_experts}, "
                f"got={num_local_physical_experts}."
            )
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if not isinstance(layer, Step5DecoderLayer):
                continue
            moe = getattr(layer, "moe", None)
            if not isinstance(moe, Step5MoE):
                continue
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm.model_executor.model_loader.reload import weight_update_active

        validate_completeness = not weight_update_active()
        if validate_completeness:
            _reset_fused_qkv_indexer_load_state(self.model)
        skip_prefixes = ["vision_model."]
        if self.config.tie_word_embeddings:
            skip_prefixes.append("lm_head.")
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=skip_prefixes,
        )
        loaded_params = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if validate_completeness:
            _validate_sparse_indexer_w_loaded(self.model)
            loaded_params.update(
                f"model.{name}"
                for name in _validate_fused_qkv_indexer_weights(self.model)
            )
        return loaded_params
