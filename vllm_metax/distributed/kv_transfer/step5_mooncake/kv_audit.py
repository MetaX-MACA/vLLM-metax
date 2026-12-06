# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Env-gated KV data / metadata audit for the Step5 Mooncake connector.

Enable with:
    VLLM_STEP5_KV_AUDIT=1
    VLLM_STEP5_KV_AUDIT_DIR=/home/.../kv_audit

The audit hashes the exact KV bytes addressed by a transfer descriptor on the
producer and hashes the same destination byte range on the consumer.  It also
records the scheduler/worker metadata used when the decoder starts.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import torch

_LOCK = threading.Lock()


def enabled() -> bool:
    return os.environ.get("VLLM_STEP5_KV_AUDIT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def strict() -> bool:
    return os.environ.get("VLLM_STEP5_KV_AUDIT_STRICT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def audit_dir() -> Path:
    path = Path(os.environ.get("VLLM_STEP5_KV_AUDIT_DIR", "/tmp/step5_kv_audit"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def record(kind: str, payload: dict[str, Any]) -> None:
    if not enabled():
        return
    path = audit_dir() / f"{kind}.jsonl"
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with _LOCK, path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def hash_kv_slice(
    cache: Any,
    *,
    block_len: int,
    kv_block_len: int,
    plane: int,
    block_id: int,
    offset: int,
    length: int,
) -> tuple[str, int] | None:
    """Hash an exact byte range of one registered KV cache tensor.

    The Step5 attention cache is blocks-first:
        [num_blocks, 2 (K/V), block_size, heads, dim]
    ``block_len`` is bytes per block (both planes), ``kv_block_len`` is bytes
    per plane per block.  A descriptor may address either the K or V plane and
    an offset inside that plane.
    """
    try:
        if not torch.is_tensor(cache) or cache.ndim < 2:
            return None
        if cache.ndim == 4 and plane == 0:
            from vllm_metax.distributed.kv_transfer.step5_kv_layout import (
                packed_kv_pages,
            )

            pages, _ = packed_kv_pages(cache)
            if (
                not 0 <= block_id < pages.shape[0]
                or not 0 <= offset <= offset + length <= kv_block_len
            ):
                return None
            blob = (
                pages[block_id]
                .view(torch.uint8)
                .flatten()[offset : offset + length]
                .detach()
                .to("cpu", non_blocking=False)
                .numpy()
                .tobytes()
            )
            return hashlib.sha256(blob).hexdigest(), len(blob)
        if not cache.is_contiguous():
            return None
        flat = cache.view(torch.uint8).reshape(-1)
        start = (
            int(block_id) * int(block_len)
            + int(plane) * int(kv_block_len)
            + int(offset)
        )
        end = start + int(length)
        if start < 0 or end > flat.numel():
            return None
        blob = flat[start:end].detach().to("cpu", non_blocking=False).numpy().tobytes()
        return hashlib.sha256(blob).hexdigest(), len(blob)
    except Exception:
        return None
