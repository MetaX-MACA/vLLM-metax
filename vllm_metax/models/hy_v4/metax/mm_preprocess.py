# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multimodal preprocessing for the HY4 VL checkpoint (MetaX)."""

import math
from collections.abc import Mapping, Sequence
from typing import cast

import torch

from vllm.config.multimodal import BaseDummyOptions, ImageDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from .image_processor import (
    HYV4ImageProcessor,
    smart_resize,
    vision_token_count,
)


class HYV4VLProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        from ..config import HYV4VLConfig

        return self.ctx.get_hf_config(HYV4VLConfig)

    def get_hf_processor(self, **kwargs: object) -> HYV4ImageProcessor:
        if kwargs:
            raise ValueError(f"Unexpected processor kwargs: {sorted(kwargs)}")
        return HYV4ImageProcessor(self.get_hf_config().vision_config)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        config = self.get_hf_config().vision_config
        side = int(math.sqrt(4194304))
        height, width = smart_resize(
            side, side, config.patch_size * config.spatial_merge_size
        )
        grid = (1, height // config.patch_size, width // config.patch_size)
        return {"image": vision_token_count(grid, config, "image")}

    def get_image_size_with_most_features(self) -> ImageSize:
        side = int(math.sqrt(4194304))
        return ImageSize(width=side, height=side)

    def get_image_placeholder(self) -> str:
        tokenizer = self.get_tokenizer()
        config = self.get_hf_config()
        parts = (
            config.image_start_token_id,
            config.image_token_id,
            config.image_end_token_id,
        )
        tokens = [tokenizer.convert_ids_to_tokens(token_id) for token_id in parts]
        if any(token is None for token in tokens):
            raise ValueError(f"HY4 tokenizer is missing image tokens: {parts}")
        return "".join(tokens)


class HYV4VLDummyInputsBuilder(BaseDummyInputsBuilder[HYV4VLProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.info.get_image_placeholder() * mm_counts.get("image", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        size = self.info.get_image_size_with_most_features()
        return {
            "image": self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=mm_counts.get("image", 0),
                overrides=cast(ImageDummyOptions | None, mm_options.get("image")),
            ),
        }


class HYV4VLMultiModalProcessor(BaseMultiModalProcessor[HYV4VLProcessingInfo]):
    def _get_mm_fields_config(
        self,
        hf_inputs,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        grid = hf_inputs.get("image_grid_thw")
        if grid is None:
            patch_sizes = torch.empty(0, dtype=torch.long)
        else:
            patch_sizes = grid[:, 1] * grid[:, 2]
        return {
            "pixel_values": MultiModalFieldConfig.flat_from_sizes("image", patch_sizes),
            "image_grid_thw": MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.get_hf_config()
        vision_config = config.vision_config
        image_inputs = out_mm_kwargs.get("image", [])

        def get_image_replacement(item_idx: int) -> PromptUpdateDetails:
            grid = image_inputs[item_idx]["image_grid_thw"].data.tolist()
            count = vision_token_count(grid, vision_config, "image")
            return PromptUpdateDetails.select_token_id(
                [config.image_start_token_id]
                + [config.image_token_id] * count
                + [config.image_end_token_id],
                config.image_token_id,
            )

        return [
            PromptReplacement(
                modality="image",
                target=[
                    config.image_start_token_id,
                    config.image_token_id,
                    config.image_end_token_id,
                ],
                replacement=get_image_replacement,
            )
        ]
