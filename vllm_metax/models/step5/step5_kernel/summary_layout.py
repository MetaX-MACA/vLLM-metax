# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Byte-preserving views for paged FP8 summaries."""

import torch


def summary_write_view(mean: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a zero-copy row-addressable span and its page stride in rows.

    The span includes gaps between pages. Only mapped summary rows may be
    written; gaps can belong to other layers in the same allocation.
    """
    if mean.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("Summary storage must be uint8 or float8_e4m3fn")
    if mean.ndim != 4 or any(int(size) <= 0 for size in mean.shape):
        raise ValueError("Summary shape must be positive [pages, regions, heads, dim]")
    pages, regions, heads, dim = map(int, mean.shape)
    row_bytes = heads * dim
    page_stride = int(mean.stride(0))
    if (
        not mean[0].is_contiguous()
        or page_stride < regions * row_bytes
        or page_stride % row_bytes
        or mean.data_ptr() % 4
    ):
        raise ValueError(
            "Summary pages must be non-overlapping, row-aligned and dense inside "
            f"each page; shape={tuple(mean.shape)}, stride={mean.stride()}"
        )
    rows_per_page = page_stride // row_bytes
    span_rows = (pages - 1) * rows_per_page + regions
    if span_rows - 1 > torch.iinfo(torch.int32).max:
        raise ValueError("Summary output row offsets exceed the native int32 range")
    # Keep the original storage offset, including a nonzero layer offset.
    span = mean.view(torch.float8_e4m3fn).as_strided(
        (span_rows, heads, dim), (row_bytes, dim, 1)
    )
    return span, rows_per_page
