# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Activate the Kimi-K3 CUDA-only GEMM workarounds.
#
# Affected versions: MetaX patch activation with vLLM 0.32.0 (5df63a7203cd),
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#     reviewed 2026-11-04.
#
# Remove at: The child patches are removed or migrates to a native platform hook.
# -----------------------------------------------------------------------------

from . import disable_low_latency  # noqa: F401
from . import disable_gemm_rs_ar  # noqa: F401
