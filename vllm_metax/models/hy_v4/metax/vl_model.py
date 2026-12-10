# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY V4 VL entry point (MetaX).

The VL checkpoint wraps the HY V4 text backbone with a 40-layer ViT tower and
an ``rmsnorm_mlp_adapter`` projector. Image placeholders expand to a
``start + N * pad + end`` token block; the vision tower produces one embedding
per pad position (the per-row newline vector is part of the projector output).
"""

from collections.abc import Iterable
from typing import Annotated

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .image_processor import vision_token_grid
from .mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
    HYV4VLProcessingInfo,
)
from .model import HYV4ForCausalLM
from .vision import HYV4VisionTransformer


class HYV4VLImagePixelInputs(TensorSchema):
    """Flattened image patches and per-image ``[T, H, W]`` grids."""

    pixel_values: Annotated[torch.Tensor, TensorShape("np", "cps")]
    image_grid_thw: Annotated[torch.Tensor, TensorShape("ni", 3)]


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=HYV4VLProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class HYV4VLForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsMRoPE
):
    """HY V4 VL composition: HY4 text backbone plus the HY4 vision tower."""

    packed_modules_mapping = HYV4ForCausalLM.packed_modules_mapping

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "vit.vit.": "visual.",
            "vit.": "visual.",
            # The quant config's ``modules_to_not_convert`` uses the
            # checkpoint names; re-root them onto this wrapper so the
            # unquantized layers (attention, iHC, gates, shared experts) are
            # still detected after the extra ``language_model.`` nesting.
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        },
        orig_to_new_substr={
            "self_attn.query_layernorm": "self_attn.q_norm",
            "self_attn.key_layernorm": "self_attn.k_norm",
        },
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        if modality == "image":
            # The processor expands this triple into the full image block.
            return "<image>"
        raise ValueError(f"Unsupported HYV4 VL modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.multimodal_config = vllm_config.model_config.get_multimodal_config()
        enabled = any(
            self.multimodal_config.get_limit_per_prompt(m) for m in ("image", "video")
        )
        with self._mark_tower_model(vllm_config, {"image"}):
            self.visual = None
            if enabled:
                self.visual = HYV4VisionTransformer(
                    self.config.vision_config,
                    quant_config=vllm_config.quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )
        with self._mark_language_model(vllm_config):
            self.language_model = HYV4ForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> HYV4VLImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None
        if isinstance(pixel_values, list):
            pixel_values = torch.cat(
                [item.reshape(-1, item.shape[-1]) for item in pixel_values]
            )
        grid = kwargs.pop("image_grid_thw", None)
        if isinstance(grid, list):
            grid = torch.stack(grid)
        if grid is not None and isinstance(grid, torch.Tensor) and grid.ndim > 0:
            grid = grid.reshape(-1, grid.shape[-1])
        return HYV4VLImagePixelInputs(
            pixel_values=pixel_values,
            image_grid_thw=grid,
            resolve_bindings={
                "cps": self.config.vision_config.num_channels
                * self.config.vision_config.patch_size**2
            },
        )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return ()
        if self.visual is None:
            raise ValueError("HYV4 visual inputs are disabled by limit_mm_per_prompt")
        grids = image_input.image_grid_thw.tolist()
        patches = image_input.pixel_values
        offset = 0
        embeds = []
        for grid in grids:
            count = int(grid[1]) * int(grid[2])
            embeds.append(self.visual(patches[offset : offset + count], [grid])[0])
            offset += count
        return tuple(embeds)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        tokens = torch.tensor(input_tokens, dtype=torch.long)
        positions = torch.arange(len(input_tokens)).repeat(3, 1)
        if not input_tokens or not mm_features:
            return positions, 0
        data = MultiModalFeatureSpec.gather_kwargs(mm_features, {"image_grid_thw"})
        grids = [grid.tolist() for grid in data.get("image_grid_thw", [])]
        config = self.config
        vision = config.vision_config
        extra = int(bool(vision.cat_extra_token))
        starts = torch.where(tokens == config.image_start_token_id)[0].tolist()
        ends = torch.where(tokens == config.image_end_token_id)[0].tolist()
        if len(starts) != len(ends):
            raise ValueError("HYV4 image start and end tokens must be paired")
        start_pos = start_index = image_index = 0
        for begin_marker, end_marker in zip(starts, ends):
            pos = begin_marker + 1 + extra
            if start_pos < pos:
                positions[:, start_pos:pos] = (
                    torch.arange(pos - start_pos) + start_index
                )
                start_index += pos - start_pos
            if image_index >= len(grids):
                raise ValueError("Image placeholders do not match image_grid_thw")
            _, rows, cols = vision_token_grid(grids[image_index], vision, "image")
            count = rows * cols
            begin = begin_marker + 1 + extra
            end = begin + count
            if end + extra != end_marker or not torch.all(
                tokens[begin - extra : end + extra] == config.image_token_id
            ):
                raise ValueError(
                    "HYV4 visual placeholders do not match frame boundaries and grid"
                )
            positions[0, begin:end] = start_index
            positions[1, begin:end] = (
                torch.arange(rows).repeat_interleave(cols) + start_index
            )
            positions[2, begin:end] = torch.arange(cols).repeat(rows) + start_index
            start_index += max(rows, cols)
            start_pos = pos + count
            image_index += 1
        if start_pos < len(input_tokens):
            positions[:, start_pos:] = (
                torch.arange(len(input_tokens) - start_pos) + start_index
            )
        if image_index != len(grids):
            raise ValueError("Unused HYV4 media grids after position construction")
        return positions, int(positions.max()) + 1 - len(input_tokens)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self):
        return self.language_model.get_expert_mapping()

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.perceive",
            tower_model=["visual.embeddings", "visual.layers"],
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The mapper re-roots checkpoint names into this wrapper's namespace;
        # ``AutoWeightsLoader`` then strips each module prefix and delegates to
        # the text backbone / vision tower loaders.
        loader = AutoWeightsLoader(self)
        return loader.load_weights(self.hf_to_vllm_mapper.apply(weights))
