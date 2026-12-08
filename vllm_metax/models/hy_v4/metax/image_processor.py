# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
"""HY4 image preprocessing (PIL based, no HF processor dependency).

The transform mirrors the reference ``HYV4VLImageProcessor``: bicubic resize
to a ``patch_size * merge_size`` aligned size with the reference pixel budget,
``(x / 255 - 0.5) / 0.5`` normalization and row-major patchification.
"""

import math

import numpy as np
import torch
from PIL import Image


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 4096,
    max_pixels: int = 4194304,
) -> tuple[int, int]:
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError(
            "Image dimensions and pixel limits must be positive and ordered"
        )
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio must not exceed 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise ValueError("Image aspect ratio and patch rounding exceed max_pixels")
    return h, w


def patchify(frames: torch.Tensor, patch_size: int) -> torch.Tensor:
    t, channels, height, width = frames.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by patch_size")
    return (
        frames.reshape(
            t,
            channels,
            height // patch_size,
            patch_size,
            width // patch_size,
            patch_size,
        )
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(-1, channels * patch_size**2)
    )


def vision_token_grid(grid_thw, config, modality: str = "image"):
    """LLM-token grid ``(frames, rows, cols)``; ``cols`` includes newlines."""
    t, h, w = map(int, grid_thw)
    if min(t, h, w) <= 0:
        raise ValueError("Vision grid dimensions must be positive")
    merge = config.spatial_merge_size
    if modality == "video":
        merge *= config.spatial_patch_size
        if t == 1 and config.spatial_patch_size != 1:
            raise ValueError("Single-frame spatial video compression is unsupported")
    elif t != 1:
        raise ValueError("An image must have exactly one temporal grid entry")
    if h % merge or w % merge:
        raise ValueError("Vision grid must be divisible by its spatial merge factor")
    frames = math.ceil(t / config.temporal_patch_size) if modality == "video" else 1
    rows, cols = h // merge, w // merge + int(config.use_image_newline_token)
    return frames, rows, cols


def vision_token_count(grid_thw, config, modality: str = "image") -> int:
    frames, rows, cols = vision_token_grid(grid_thw, config, modality)
    return frames * (rows * cols + 2 * int(bool(config.cat_extra_token)))


class HYV4ImageProcessor:
    """Resize/normalize/patchify PIL images for the HY4 vision tower."""

    def __init__(self, vision_config) -> None:
        self.config = vision_config
        self.patch_size = vision_config.patch_size
        self.merge_size = vision_config.spatial_merge_size
        self.min_pixels = 4096
        self.max_pixels = 4194304

    def preprocess(self, image: Image.Image) -> tuple[torch.Tensor, list[int]]:
        factor = self.patch_size * self.merge_size
        image = image.convert("RGB")
        height, width = image.height, image.width
        height, width = smart_resize(
            height, width, factor, self.min_pixels, self.max_pixels
        )
        image = image.resize((width, height), resample=Image.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        patches = patchify(tensor, self.patch_size)
        grid = [1, height // self.patch_size, width // self.patch_size]
        return patches, grid

    def __call__(self, images=None, **kwargs):
        pixel_values = []
        grids = []
        for image in images or []:
            patches, grid = self.preprocess(image)
            pixel_values.append(patches)
            grids.append(grid)
        return {
            "pixel_values": torch.cat(pixel_values),
            "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
        }
