# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Activate the Qwen3.5 MTP weight loading adjustment and the JoyTalker
#     small-batch shared-expert / GDN projection patches.
#
# Affected versions: vLLM 0.32.0 (5df63a7203), reviewed 2026-11-03.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: The child patches migrate to supported upstream hooks or their
#     platform/checkpoint restrictions are resolved.
# -----------------------------------------------------------------------------

from . import proj_pack  # noqa: F401
from . import qwen3_5_moe_loading  # noqa: F401
from . import shared_experts_gdn_projection  # noqa: F401
from . import target_prepare  # noqa: F401
