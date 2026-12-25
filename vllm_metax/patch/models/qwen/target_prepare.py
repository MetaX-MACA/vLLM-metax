# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the JoyTalker project
#
# -----------------------------------------------------------------------------
# Note: Mark the layers of the target model for the Qwen small-batch patches
#     after loading. This module does not patch upstream symbols: it calls the
#     marking helpers and only attaches attributes to the marked layers.
#
# Affected versions: vLLM 0.35.0
#
# Remove at: The Qwen small-batch patches are removed.
# -----------------------------------------------------------------------------

"""Operator hooks for the 1211 vLLM-MetaX image and TP4 W8A8 model."""


def prepare_target(model, dtype):
    import logging
    import torch
    from .proj_pack import prepare_model
    from vllm_metax.model_executor.layers.fused_moe.shared_experts import (
        attach,
        enable,
    )

    prepare_model(model)
    if dtype == torch.bfloat16:
        attach(model)
        enable(model)
    flags = ("_joyk234_joint", "_jt_gate", "_jt_down", "_jt_share_input")
    counts = {k: sum(hasattr(m, k) for m in model.modules()) for k in flags}
    logging.info("[joy_c550] target layers %s", counts)
