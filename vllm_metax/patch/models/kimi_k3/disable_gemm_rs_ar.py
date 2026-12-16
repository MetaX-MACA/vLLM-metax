# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: GEMM-RS/AR is a CUDA-only (SM100 Blackwell + NVLink multicast)
#     kernel that pulls in cutlass/cute_dsl. MACA has no equivalent, so skip it
#     entirely instead of importing gemm_rs_ar.py which would raise
#     ModuleNotFoundError: No module named 'cutlass'.
#
# Affected versions: vLLM 0.32.0, reviewed 2026-11-09.
#     Earlier affected releases have not been established.
#
# Remove at:  MACA provides support for cute-dsl.
# -----------------------------------------------------------------------------
"""Disable CUDA-only Kimi-K3 gemm_rs_ar on MACA."""

from vllm_metax.patch.utils import patch


@patch("vllm.models.kimi_k3.nvidia.model", "maybe_init_gemm_rs_ar")
def _maybe_init_gemm_rs_ar(vllm_config, use_sequence_parallel) -> bool:
    # NOTE(metax): GEMM-RS/AR is a CUDA-only (SM100 Blackwell + NVLink multicast)
    # kernel that pulls in cutlass/cute_dsl. MACA has no equivalent, so skip it
    # entirely instead of importing gemm_rs_ar.py
    return False
