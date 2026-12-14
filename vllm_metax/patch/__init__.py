# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Expose the shared patch decorator for MetaX runtime compatibility modules. This
#     package initializer is infrastructure and does not install patches itself.
#
# Affected versions: MetaX patch infrastructure with vLLM 0.30.0
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#     (ced6857afa0e), reviewed 2026-10-12.
#
# Remove at: No MetaX runtime patch modules import the package-level patch decorator.
# -----------------------------------------------------------------------------

from .utils import patch

__all__ = [
    "patch",
]
