# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from copy import copy, deepcopy

from typing import Any

import torch
import torch.nn as nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.utils import replace
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_spec_layer_idx_from_weight_name,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .layernorm import Step5RMSNorm, get_step5_norm_dtype
from .model import (
    STEP5_PACKED_MODULES_MAPPING,
    STEP5_SHARE_EXPERT_MAPPER,
    Step5DecoderLayer,
    Step5MoE,
    _require_resolved_valid_vocab_size,
    _reset_fused_qkv_indexer_load_state,
    _set_step5_moe_protocol_metadata,
    _validate_fused_qkv_indexer_weights,
    _validate_sparse_indexer_w_loaded,
)

logger = init_logger(__name__)


def _get_mtp_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        return vllm_config
    # The V2 runner constructs the entire drafter on the last target stage.
    # Keep its TP group but validate the draft with its own PP topology.
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        parallel_config = speculative_config.draft_parallel_config
    return replace(
        vllm_config,
        model_config=speculative_config.draft_model_config,
        parallel_config=parallel_config,
    )


def _get_mtp_config(vllm_config: VllmConfig) -> PreTrainedConfig:
    return _get_mtp_vllm_config(vllm_config).model_config.hf_text_config


def _build_mtp_norm(config: PreTrainedConfig) -> nn.Module:
    return Step5RMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        zero_centered=config.zero_centered,
        dtype=get_step5_norm_dtype(config),
    )


class Step5MTPSharedHead(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # Keep MTP normalization and residual precision aligned with the target
        # model configuration.
        self.fp32_residual_connection = config.fp32_residual_connection
        self.norm = _build_mtp_norm(config)
        self.head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.head",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(torch.bfloat16)
        return self.norm(hidden_states)


@support_torch_compile
class Step5MultiTokenPredictorLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        mtp_vllm_config = _get_mtp_vllm_config(vllm_config)
        config = mtp_vllm_config.model_config.hf_text_config
        self.fp32_residual_connection = config.fp32_residual_connection
        quant_config = vllm_config.quant_config
        self.enorm = _build_mtp_norm(config)
        self.hnorm = _build_mtp_norm(config)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.shared_head = Step5MTPSharedHead(
            config=config, quant_config=quant_config, prefix=f"{prefix}.shared_head"
        )
        self.mtp_block = Step5DecoderLayer(
            mtp_vllm_config,
            prefix=f"{prefix}.mtp_block",
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> torch.Tensor:
        assert inputs_embeds is not None
        if self.fp32_residual_connection:
            inputs_embeds = inputs_embeds.to(torch.bfloat16)
            previous_hidden_states = previous_hidden_states.to(torch.bfloat16)
        inputs_embeds = self.enorm(inputs_embeds)
        previous_hidden_states = self.hnorm(previous_hidden_states)

        hidden_states = self.eh_proj(
            torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
        )
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(torch.float32)

        hidden_states, residual = self.mtp_block(
            positions=positions, hidden_states=hidden_states
        )
        if residual is not None:
            hidden_states = hidden_states + residual
        return hidden_states


class Step5MultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _get_mtp_config(vllm_config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        if self.num_mtp_layers <= 0:
            raise ValueError(
                "Step5 MTP requires num_nextn_predict_layers > 0, got "
                f"{self.num_mtp_layers}."
            )
        # to map the exact layer index from weights
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): Step5MultiTokenPredictorLayer(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.layers.{idx}",
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )

        # NOTE(metax): vLLM 0.33 dropped the `valid_vocab_size` keyword and
        # trims padded vocabulary through `org_vocab_size`.
        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            org_vocab_size=_require_resolved_valid_vocab_size(
                _get_mtp_vllm_config(vllm_config).model_config
            ),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self.layers[str(self.mtp_start_layer_idx + current_step_idx)](
            input_ids,
            positions,
            previous_hidden_states,
            inputs_embeds,
            current_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
        logits = self.logits_processor(
            mtp_layer.shared_head.head, mtp_layer.shared_head(hidden_states)
        )
        return logits

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
        return self.logits_processor.get_top_tokens(
            mtp_layer.shared_head.head,
            mtp_layer.shared_head(hidden_states),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.get_input_embeddings(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


def _get_step5_mtp_moe_blocks(
    model: Step5MultiTokenPredictor,
) -> list[Step5MoE]:
    blocks: list[Step5MoE] = []
    for predictor_layer in model.layers.values():
        mtp_block = getattr(predictor_layer, "mtp_block", None)
        moe = getattr(mtp_block, "moe", None)
        if isinstance(moe, Step5MoE):
            blocks.append(moe)
    return blocks


class Step5MTP(nn.Module, MixtureOfExperts, SupportsMultiModalEmbeddings):
    # The checkpoint supplies a different output projection for each MTP layer.
    has_own_lm_head = True
    packed_modules_mapping = STEP5_PACKED_MODULES_MAPPING
    hf_to_vllm_mapper = STEP5_SHARE_EXPERT_MAPPER
    _enable_weights_track_by_default = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        if not current_platform.is_cuda_alike():
            raise NotImplementedError(
                "Step5 MTP currently requires the CUDA/Optimus backend."
            )
        if vllm_config.quant_config is not None:
            quant_config = deepcopy(vllm_config.quant_config)
            quant_config.apply_vllm_mapper(
                WeightsMapper(orig_to_new_prefix={"language_model.": ""})
            )
            vllm_config = copy(vllm_config)
            vllm_config.quant_config = quant_config
        self.config = _get_mtp_config(vllm_config)
        self.vllm_config = vllm_config
        _require_resolved_valid_vocab_size(
            _get_mtp_vllm_config(vllm_config).model_config
        )
        self.model = Step5MultiTokenPredictor(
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
        moe_blocks = _get_step5_mtp_moe_blocks(self.model)
        # Expose the actual draft topology so dense MTP forwards do not
        # inherit the target model's DP collectives.
        self.is_dense_mtp = not moe_blocks
        self.moe_layers = [moe.experts for moe in moe_blocks]
        _set_step5_moe_protocol_metadata(
            self,
            moe_blocks[0] if moe_blocks else None,
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return self.get_input_embeddings(input_ids)
        if is_multimodal is None:
            raise ValueError("Step5 MTP multimodal embeddings require a row mask")
        if is_multimodal.dtype != torch.bool or is_multimodal.shape != input_ids.shape:
            raise ValueError("Step5 MTP requires a boolean mask matching input_ids")
        # Image placeholders need not be valid text vocabulary IDs.
        text_ids = input_ids.masked_fill(is_multimodal, 0)
        inputs_embeds = self.get_input_embeddings(text_ids)
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.model.compute_logits(hidden_states, spec_step_idx)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if num_physical_experts < self.num_logical_experts:
            raise ValueError(
                "Step5 MTP EPLB needs at least one physical expert per logical "
                f"expert: logical={self.num_logical_experts}, "
                f"physical={num_physical_experts}."
            )
        if self.num_local_physical_experts != num_local_physical_experts:
            raise ValueError(
                "Step5 MTP EPLB cannot change the number of local physical "
                f"experts: expected={self.num_local_physical_experts}, "
                f"got={num_local_physical_experts}."
            )
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in _get_step5_mtp_moe_blocks(self.model):
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        from vllm.distributed.eplb.eplb_state import EplbState
        from vllm.model_executor.layers.fused_moe import (
            fused_moe_make_expert_params_mapping,
        )
        from vllm.model_executor.model_loader.reload import weight_update_active
        from vllm.model_executor.model_loader.weight_utils import (
            default_weight_loader,
            maybe_remap_kv_scale_name,
        )

        validate_completeness = not weight_update_active()
        if validate_completeness:
            _reset_fused_qkv_indexer_load_state(self)
        stacked_params_mapping = [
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
        base_layer = (
            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
        )

        routed_experts = (
            "routed_experts."
            if any(".experts.routed_experts." in name for name in params_dict)
            else ""
        )
        expert_prefix = f".moe.experts.{routed_experts}{base_layer}"
        expert_params_mapping = [
            (f"{expert_prefix}w13_weight", ".moe.gate_proj.weight", "w1"),
            (f"{expert_prefix}w13_weight", ".moe.up_proj.weight", "w3"),
            (f"{expert_prefix}w2_weight", ".moe.down_proj.weight", "w2"),
            (
                f"{expert_prefix}w13_weight_scale_2",
                ".moe.gate_proj.weight_scale_2",
                "w1",
            ),
            (
                f"{expert_prefix}w13_weight_scale_2",
                ".moe.up_proj.weight_scale_2",
                "w3",
            ),
            (
                f"{expert_prefix}w2_weight_scale_2",
                ".moe.down_proj.weight_scale_2",
                "w2",
            ),
            (
                f"{expert_prefix}w13_weight_scale",
                ".moe.gate_proj.weight_scale",
                "w1",
            ),
            (
                f"{expert_prefix}w13_weight_scale",
                ".moe.up_proj.weight_scale",
                "w3",
            ),
            (
                f"{expert_prefix}w2_weight_scale",
                ".moe.down_proj.weight_scale",
                "w2",
            ),
            (
                f"{expert_prefix}w13_input_scale",
                ".moe.gate_proj.input_scale",
                "w1",
            ),
            (
                f"{expert_prefix}w13_input_scale",
                ".moe.up_proj.input_scale",
                "w3",
            ),
            (
                f"{expert_prefix}w2_input_scale",
                ".moe.down_proj.input_scale",
                "w2",
            ),
        ]

        physical_to_logical_map = (
            EplbState.build_initial_global_physical_to_logical_map(
                self.config.moe_num_experts, self.num_redundant_experts
            )
            if self.moe_layers
            else ()
        )
        per_expert_mapping = (
            fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.moe_num_experts,
                num_redundant_experts=self.num_redundant_experts,
            )
            if self.moe_layers
            else ()
        )
        loaded_params: set[str] = set()
        loaded_weight_shards: dict[str, set[Any]] = {}
        directly_loaded_weights: set[str] = set()

        def tracks_stacked_shards(param_name: str) -> bool:
            return param_name.endswith(".weight") or (
                ".gate_up_proj." in param_name
                and param_name.endswith(
                    (
                        ".weight_scale",
                        ".weight_scale_inv",
                        ".weight_scale_2",
                        ".input_scale",
                    )
                )
            )

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if name.startswith("layers."):
                name = f"model.{name}"
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if "embed_tokens" not in name and spec_layer is None:
                continue
            name = self._rewrite_spec_layer_name(spec_layer, name)
            if spec_layer is not None and ".transformer." in name:
                name = name.replace(".transformer.", ".")
            if ".share_expert." in name and ".moe.share_expert." not in name:
                name = name.replace(".share_expert.", ".moe.share_expert.")
            remapped_name = maybe_remap_kv_scale_name(name, params_dict)
            if remapped_name is None:
                continue
            name = remapped_name
            if ".moe.experts." in name:
                matched_expert_weight = False
                for param_name, weight_name, expert_id, shard_id in per_expert_mapping:
                    if weight_name not in name:
                        continue
                    matched_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    if name_mapped not in params_dict:
                        continue
                    param = params_dict[name_mapped]
                    if param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    ):
                        loaded_params.add(name_mapped)
                if matched_expert_weight:
                    continue
            is_shared_expert = ".moe.share_expert." in name
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                if ("experts" in name or "moe" in name) and not is_shared_expert:
                    continue
                replaced_name = name.replace(weight_name, param_name)
                if replaced_name not in params_dict:
                    continue
                name = replaced_name
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                if validate_completeness and tracks_stacked_shards(name):
                    loaded_weight_shards.setdefault(name, set()).add(shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, shard_id = mapping
                    if weight_name not in name:
                        continue
                    replaced_name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.
                    if (
                        replaced_name.endswith(".bias")
                        or replaced_name.endswith("_bias")
                    ) and replaced_name not in params_dict:
                        continue
                    if replaced_name not in params_dict:
                        continue
                    name = replaced_name
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    moe_expert_num = self.config.moe_num_experts
                    if (
                        loaded_weight.ndim == 0
                        or loaded_weight.shape[0] != moe_expert_num
                    ):
                        raise ValueError(
                            "Step5 MTP expert tensor has an unexpected leading "
                            f"dimension: expected {moe_expert_num}, got "
                            f"{tuple(loaded_weight.shape)} for {name}."
                        )
                    for expert_id, logical_id in enumerate(physical_to_logical_map):
                        loaded_weight_expert = loaded_weight[logical_id]
                        weight_loader(
                            param,
                            loaded_weight_expert,
                            name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    if validate_completeness and name.endswith(
                        (
                            "w13_weight",
                            "w13_weight_scale_2",
                            "w13_weight_scale",
                            "w13_weight_scale_inv",
                            "w13_input_scale",
                        )
                    ):
                        loaded_weight_shards.setdefault(name, set()).add(shard_id)
                    loaded_params.add(name)
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        or "tok_embeddings" in name
                    ):
                        continue

                    if "shared_head" in name:
                        name = name.replace("shared_head.output", "shared_head.head")
                    if "embed_tokens" in name:
                        assert (
                            hasattr(self.config, "num_nextn_predict_layers")
                            and self.config.num_nextn_predict_layers > 0
                        )
                        name = "model.embed_tokens.weight"
                    if name not in params_dict:
                        logger.warning_once(
                            "Skipping unexpected MTP checkpoint weight: %s", name
                        )
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    if validate_completeness and (
                        tracks_stacked_shards(name)
                        or name.endswith(
                            (
                                "w13_weight",
                                "w13_weight_scale_2",
                                "w13_weight_scale",
                                "w13_weight_scale_inv",
                                "w13_input_scale",
                            )
                        )
                    ):
                        directly_loaded_weights.add(name)
            loaded_params.add(name)
        if validate_completeness:
            _validate_sparse_indexer_w_loaded(self.model)
            expected_weight_shards: dict[str, set[str | int]] = {
                ".qkvg_proj.weight": {0, 1, 2, 3},
                ".qkv_proj.weight": {"q", "k", "v"},
                ".gate_up_proj.weight": {0, 1},
                ".gate_up_proj.weight_scale": {0, 1},
                ".gate_up_proj.weight_scale_inv": {0, 1},
                ".gate_up_proj.weight_scale_2": {0, 1},
                ".gate_up_proj.input_scale": {0, 1},
                "w13_weight": {"w1", "w3"},
                "w13_weight_scale_2": {"w1", "w3"},
                "w13_weight_scale": {"w1", "w3"},
                "w13_weight_scale_inv": {"w1", "w3"},
                "w13_input_scale": {"w1", "w3"},
            }
            for param_name, actual_shards in loaded_weight_shards.items():
                if param_name in directly_loaded_weights:
                    continue
                for suffix, expected_shards in expected_weight_shards.items():
                    if param_name.endswith(suffix):
                        missing_shards = expected_shards - actual_shards
                        if missing_shards:
                            raise RuntimeError(
                                f"Step5 MTP weight {param_name} is missing "
                                f"checkpoint shards {sorted(missing_shards, key=str)}"
                            )
                        break
            loaded_params.update(_validate_fused_qkv_indexer_weights(self))
        missing_params = set(params_dict).difference(loaded_params)
        if missing_params and validate_completeness:
            param_name_example = min(missing_params)
            raise RuntimeError(
                "Some parameters like "
                f"{param_name_example} are not in the checkpoint and will falsely "
                "use random initialization"
            )
        return loaded_params

    def _rewrite_spec_layer_name(self, spec_layer: int | None, name: str) -> str:
        """
        Rewrite the weight name to match the format of the original model.
        Add .mtp_block for modules in transformer layer block for spec layer
        """
        spec_layer_weight_names = [
            "embed_tokens",
            "enorm",
            "hnorm",
            "eh_proj",
            "shared_head",
        ]
        spec_layer_weight = False
        for weight_name in spec_layer_weight_names:
            if weight_name in name:
                spec_layer_weight = True
                break
        if not spec_layer_weight:
            # treat rest weights as weights for transformer layer block
            name = name.replace(
                f"model.layers.{spec_layer}.", f"model.layers.{spec_layer}.mtp_block."
            )
        return name
