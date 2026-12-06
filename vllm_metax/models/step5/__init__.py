# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 model entry point (MetaX)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Step5ForCausalLM
    from .mtp import Step5MTP

__all__ = ["Step5ForCausalLM", "Step5MTP"]


def __getattr__(name: str):
    if name == "Step5ForCausalLM":
        from .model import Step5ForCausalLM

        return Step5ForCausalLM
    if name == "Step5MTP":
        from .mtp import Step5MTP

        return Step5MTP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_step5_model(vllm_config) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    return model_config is not None and any(
        architecture
        in ("Step5ForCausalLM", "Step5ForConditionalGeneration", "Step5MTP")
        for architecture in model_config.architectures or ()
    )
