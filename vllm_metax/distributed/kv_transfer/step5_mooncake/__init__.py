# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Step5 split-KV Mooncake connector, selected explicitly via connector config."""

CONNECTOR = "Step5MooncakeConnector"
MODULE = "vllm_metax.distributed.kv_transfer.step5_mooncake.connector"

# This connector owns the paged-tail P/D contract.
OWNS_PAGED_TAIL_CONTRACT = True


def is_step5_mooncake(config) -> bool:
    transfer = getattr(config, "kv_transfer_config", None)
    return bool(
        transfer is not None
        and transfer.kv_connector == CONNECTOR
        and transfer.kv_connector_module_path == MODULE
    )


# Runner-side CSA tracking is only needed when a remote KV pull actually
# restores request state.  A D-only run never enables it, so the per-forward
# provider scan and remap disappear from the decode path.
_CSA_TRACKING_ENABLED = False


def enable_csa_tracking() -> None:
    global _CSA_TRACKING_ENABLED
    _CSA_TRACKING_ENABLED = True


def csa_tracking_enabled() -> bool:
    return _CSA_TRACKING_ENABLED
