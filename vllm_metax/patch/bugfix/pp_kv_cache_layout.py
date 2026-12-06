# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Resolve a shared KV cache layout when pipeline stages hold different
#     attention backends.
#
# Affected versions: vLLM 0.33.0 (4ba787ec9959).
#
# Remove at: Upstream includes edad8b03c5, which merges pipeline-stage layouts.
# -----------------------------------------------------------------------------

from collections import Counter
from collections.abc import Iterable
from functools import wraps

from vllm.config import VllmConfig
from vllm.config.cache import _layout_from_name
from vllm.v1.attention.backends.utils import (
    _DEFAULT_LAYOUT_PREFERENCE,
    resolve_kv_cache_layout as _original_resolve_kv_cache_layout,
)
from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheSpec

from vllm_metax.patch.utils import patch


@patch("vllm.v1.attention.backends.utils")
@wraps(_original_resolve_kv_cache_layout)
def resolve_kv_cache_layout(
    vllm_config: VllmConfig,
    supported_layouts: list[list[str]],
    kv_cache_specs: Iterable[KVCacheSpec] | None = None,
) -> KVCacheLayout:
    if (
        vllm_config.cache_config.kv_cache_layout is None
        and supported_layouts
        and all(supported_layouts)
        and any(layouts != supported_layouts[0] for layouts in supported_layouts[1:])
    ):
        reported = [
            tuple(_layout_from_name(name) for name in names)
            for names in supported_layouts
        ]
        # As in upstream #61294, stages without layout constraints do not vote.
        votes = [
            layouts for layouts in reported if layouts != _DEFAULT_LAYOUT_PREFERENCE
        ] or reported
        first = votes[0]
        if all(layouts == first for layouts in votes[1:]):
            candidates = list(first)
        else:
            common = set.intersection(*(set(layouts) for layouts in votes))
            priorities = Counter(layouts[0] for layouts in votes)
            candidates = sorted(
                (layout for layout in KVCacheLayout if layout in common),
                key=priorities.__getitem__,
                reverse=True,
            )
        if not candidates:
            raise ValueError(
                "No KV cache layout satisfies every supported set: "
                f"{supported_layouts}."
            )
        supported_layouts = [[layout.name for layout in candidates]]

    return _original_resolve_kv_cache_layout(
        vllm_config, supported_layouts, kv_cache_specs
    )
