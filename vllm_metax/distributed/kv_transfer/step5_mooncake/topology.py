# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Mooncake transfer topology for Step5's packed KV cache layout."""

from __future__ import annotations

from vllm.distributed.kv_transfer.kv_connector.utils import (
    TransferTopology as _TransferTopology,
)

from .layout import is_step5_backends, plan_target_ranks


class Step5TransferTopology(_TransferTopology):
    """Mooncake transfer topology with Step5's packed KV layout accepted."""

    @property
    def cross_layers_blocks(self) -> bool:
        """A shared allocation includes the logical layer dimension."""
        return self.tensor_shape is not None and len(self.tensor_shape) == 5

    @property
    def virtually_split_kv_in_blocks(self) -> bool:
        return self.is_mamba and not self.cross_layers_blocks

    def handshake_target_ranks(
        self, remote_tp_size: int, remote_dcp_size: int = 1
    ) -> list[int]:
        if remote_dcp_size != 1:
            raise NotImplementedError("Step5 Mooncake requires DCP size 1")
        if not is_step5_backends(self.attn_backends):
            return super().handshake_target_ranks(remote_tp_size)

        ranks = plan_target_ranks(
            total_num_kv_heads=self.total_num_kv_heads,
            local_tp_size=self.tp_size,
            local_tp_rank=self.tp_rank,
            remote_tp_size=remote_tp_size,
            # Consumer replicas share the same producer shard; contact one
            # producer per head range.  Every consumer replica still gets its
            # own copy because the producer side keeps all consumer ranks.
            dedup_remote_replicas=bool(getattr(self, "is_consumer", False)),
        )
        if ranks is None:
            return super().handshake_target_ranks(remote_tp_size)
        return ranks
