# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def packed_kv_pages(cache: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Expose packed [blocks, heads, tokens, 2 * dim] pages without copying."""
    blocks, heads, tokens, width = cache.shape
    if cache.stride(0) < heads * tokens * width:
        raise ValueError("Step5 packed KV pages overlap")
    head_major = cache.stride(1) > cache.stride(2)
    if head_major:
        payload = cache[0] if blocks else None
        if payload is not None and payload.is_contiguous():
            return cache.view(blocks, 1, heads, tokens * width), True
    else:
        token_major = cache.transpose(1, 2)
        if blocks and token_major[0].is_contiguous():
            return token_major, False
    raise ValueError(
        "Step5 packed KV requires dense head or token payloads within each page"
    )
