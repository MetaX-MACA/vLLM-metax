# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load MetaX grouped-topk, sampling and pipeline performance patches at plugin
#     initialization. This initializer applies the patches by importing the child
#     modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: All performance patches imported here have been removed or migrated to
#     native extension points.
# -----------------------------------------------------------------------------

from . import grouped_topk_router  # noqa: F401
from . import gumbel_sample  # noqa: F401
from . import pp_batch_balance  # noqa: F401
from . import single_client_inflight_lb  # noqa: F401
from . import w8a8_lm_head  # noqa: F401

from . import mrv2_hwq_balancing  # noqa: F401

from vllm_metax import envs as mx_envs

if mx_envs.VLLM_METAX_MOONCAKE_EARLY_READY:
    from . import mooncake_early_ready_loader  # noqa: F401

if mx_envs.VLLM_METAX_SOURCE_PACKED_MOE:
    from . import packed_moe_adapter  # noqa: F401
