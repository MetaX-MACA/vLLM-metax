# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# -----------------------------------------------------------------------------
# Note: Load Step5-only hooks when resolving a local Step5 model class.
# Affected versions: vLLM 0.35.0 (4cc0dd4cb95e).
# Remove at: all private Step5 hooks have upstream extension points.
# -----------------------------------------------------------------------------

from . import step5_handoff  # noqa: F401
from . import step5_side_storage_profile  # noqa: F401
from . import step5_summary_cache  # noqa: F401
