# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Keep FULL-graph outputs alive for the Mooncake connector on MetaX.

``CUDAGraphWrapper`` stores a weak reference to the captured output.  A later
``empty_cache()`` can return that block to the driver and the next eager read
traps with ``Memory violation(0x4)``.  FULL graphs have one output per batch
descriptor, so keeping a strong reference is cheap.  This is a functional
lifetime fix, not a diagnostic check.
"""

from __future__ import annotations

from functools import wraps

from vllm.config import CUDAGraphMode

from vllm_metax.models.step5 import is_step5_model

from . import is_step5_mooncake

_INSTALLED = False


def install() -> None:
    """Install the FULL-graph output lifetime fix once."""

    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    import threading

    from vllm.compilation import breakable_cudagraph as breakable_module
    from vllm.compilation import cuda_graph as graph_module

    state = threading.local()

    def _strong_ref_tensors(original):
        def wrapper(tensors):
            if getattr(state, "strong", False):
                return tensors
            return original(tensors)

        return wrapper

    graph_module.weak_ref_tensors = _strong_ref_tensors(graph_module.weak_ref_tensors)
    breakable_module.weak_ref_tensors = _strong_ref_tensors(
        breakable_module.weak_ref_tensors
    )

    wrapper_cls = graph_module.CUDAGraphWrapper
    original_call = wrapper_cls.__call__

    @wraps(original_call)
    def call(self, *args, **kwargs):
        previous = getattr(state, "strong", False)
        state.strong = (
            self.runtime_mode == CUDAGraphMode.FULL
            and is_step5_model(self.vllm_config)
            and is_step5_mooncake(self.vllm_config)
        )
        try:
            return original_call(self, *args, **kwargs)
        finally:
            state.strong = previous

    wrapper_cls.__call__ = call
