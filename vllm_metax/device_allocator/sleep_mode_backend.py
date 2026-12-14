# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MACA sleep-mode backend registration."""

from __future__ import annotations

from vllm.device_allocator import MemAllocator
from vllm.device_allocator.sleep_mode_backend import (
    CuMemBackend,
    SleepModeBackendFactory,
)


class MacaMemBackend(CuMemBackend):
    """Resolve the target CuMemBackend contract through the MACA allocator."""

    def _get_allocator(self) -> MemAllocator:
        from vllm_metax.device_allocator import get_mem_allocator_instance

        return get_mem_allocator_instance()


SleepModeBackendFactory.register_backend(
    "macamem",
    "vllm_metax.device_allocator.sleep_mode_backend",
    "MacaMemBackend",
)
