# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Activate static EPLB hooks once through the normal MetaX patch imports.
#
# Affected versions: Reviewed vLLM v0.33.0 (4ba787ec9959).
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: Static EPLB uses native upstream lifecycle hooks.
# -----------------------------------------------------------------------------
from . import static_eplb  # noqa: F401
