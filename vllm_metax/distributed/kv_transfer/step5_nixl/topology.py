# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-KV geometry for the Step5 connector only."""

from vllm.distributed.kv_transfer.kv_connector.utils import (
    TransferTopology as UpstreamTransferTopology,
)


class TransferTopology(UpstreamTransferTopology):
    @property
    def cross_layers_blocks(self) -> bool:
        return self.tensor_shape is not None and len(self.tensor_shape) == 5
