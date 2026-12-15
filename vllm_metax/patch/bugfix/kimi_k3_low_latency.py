# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Purpose: disable the CUDA-only Kimi-K3 low-latency GEMM dispatch on MACA.
# Added version: v0.30.0.
#
# Upstream selects its CuTe DSL / KDA skinny-GEMM tables from CUDA compute
# capability aliases. MACA reports a compatible capability family, so the
# generic model reaches the CUDA-only imports and fails with
# ``ModuleNotFoundError: No module named 'cuda.bindings'`` before weight
# loading. Returning no table preserves the standard linear/MoE path.
#
# Remove at: upstream gates the low-latency dispatch on a real CUDA backend
#     rather than device-capability aliases, or MACA provides equivalent
#     low-latency kernels and they are validated here.
# -----------------------------------------------------------------------------
"""Disable CUDA-only Kimi-K3 low-latency GEMMs on MACA."""

from vllm_metax.patch.utils import patch


@patch("vllm.models.kimi_k3.nvidia.low_latency_gemm", "_low_latency_table")
def _low_latency_table():
    # /-------------------- MetaX Modification --------------------\
    # Upstream returns an SM90/SM100/SM103 projection table. Those plans
    # import CUDA bindings and CuTe DSL kernels that do not exist on MACA.
    return None
    # \-------------------- MetaX Modification --------------------/
