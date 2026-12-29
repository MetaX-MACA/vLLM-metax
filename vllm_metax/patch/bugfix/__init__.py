# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load bugfix compatibility at plugin initialization. This initializer applies the
#     patches by importing the child modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: All bugfix patches imported here have been removed or migrated to native
#     extension points.
# -----------------------------------------------------------------------------

from . import triton_support  # noqa: F401
from . import parallel_state  # noqa: F401
from . import int8_w8a8  # noqa: F401
from . import tokenizer  # noqa: F401
from . import draft_config_overrides  # noqa: F401
from . import bytes_to_unicode  # noqa: F401
from . import routed_experts_fused_weight_fix  # noqa: F401
from . import fused_moe_lora_expert_bounds  # noqa: F401
from . import topk_softmax_shift  # noqa: F401
