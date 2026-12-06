# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Step5 split-KV NIXL READ backend, selected explicitly via connector config."""

CONNECTOR = "Step5NixlConnector"
MODULE = "vllm_metax.distributed.kv_transfer.step5_nixl.connector"

# This connector owns the paged-tail P/D contract.
OWNS_PAGED_TAIL_CONTRACT = True


def is_step5_connector(config) -> bool:
    transfer = config.kv_transfer_config
    return (
        transfer is not None
        and transfer.kv_connector == CONNECTOR
        and transfer.kv_connector_module_path == MODULE
    )
