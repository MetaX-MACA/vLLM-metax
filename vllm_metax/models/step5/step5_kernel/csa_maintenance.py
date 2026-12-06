# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Small CSA maintenance kernels; no changes to cache layout or ownership rules."""

from . import _common

from vllm.triton_utils import tl, triton


if triton is not None:

    @triton.jit
    def reset_mean_pages_kernel(
        mean,
        ids,
        N_PAGES: tl.constexpr,
        RATIO: tl.constexpr,
        WORDS: tl.constexpr,
        B: tl.constexpr,
    ):
        # Word stores avoid the uint8/vector configuration that trapped on MACA.
        i = tl.program_id(0)
        block = tl.load(ids + i // RATIO)
        page = block.to(tl.int64) * RATIO + i % RATIO
        if (block >= 0) & (page >= 0) & (page < N_PAGES):
            col = tl.program_id(1) * B + tl.arange(0, B)
            tl.store(mean + page * WORDS + col, 0, col < WORDS)
