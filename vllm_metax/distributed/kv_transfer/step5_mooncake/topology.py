# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Mooncake transfer topology for Step5's K/V-first cache layout."""

from __future__ import annotations

from vllm.distributed.kv_transfer.kv_connector.utils import (
    TransferTopology as _TransferTopology,
)

from .layout import is_step5_backends, plan_target_ranks


class Step5TransferTopology(_TransferTopology):
    """Mooncake transfer topology with Step5's K/V-first layout accepted."""

    def __post_init__(self):
        if not is_step5_backends(self.attn_backends):
            return super().__post_init__()

        self.local_physical_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self._engines = {}

        # Prefer the real paged KV backend; the summary NoOp backend also
        # carries the STEP5_ prefix but advertises a different layout.
        attn_backend = next(
            (
                backend
                for backend in self.attn_backends
                if getattr(backend, "is_step5_split_kv", False)
            ),
            None,
        )
        if attn_backend is None:
            attn_backend = next(
                (
                    backend
                    for backend in self.attn_backends
                    if str(backend.get_name()).startswith("STEP5_")
                ),
                self.attn_backends[0],
            )
        kv_cache_shape: tuple[int, ...] | None = None
        if not self.is_mamba:
            _mock_block_size = 16
            # vLLM 0.33 dropped AttentionBackend.get_kv_cache_block_dim(); probe
            # the shape with a distinctive block count and recover the axis.
            _mock_blocks = 7
            kv_cache_shape = attn_backend.get_kv_cache_shape(
                num_blocks=_mock_blocks,
                block_size=_mock_block_size,
                num_kv_heads=1,
                head_size=1,
            )
            block_dim = kv_cache_shape.index(_mock_blocks)
            assert kv_cache_shape[block_dim] == _mock_blocks, (
                "Step5 KV cache mock must expose num_blocks in the block "
                f"dimension; got shape={kv_cache_shape}, block_dim={block_dim}."
            )
            if not self.is_mla:
                assert len(kv_cache_shape) in (4, 5), (
                    "Step5 KV cache must be 4D or K/V-first 5D; "
                    f"got shape={kv_cache_shape}."
                )

        self._cross_layers_blocks = False
        if self.tensor_shape is not None and kv_cache_shape is not None:
            self._cross_layers_blocks = (
                len(self.tensor_shape) == len(kv_cache_shape) + 1
            )

        if self._cross_layers_blocks:
            assert kv_cache_shape is not None
            _mock_num_layers = 80
            kv_cache_shape = (_mock_num_layers,) + kv_cache_shape
            try:
                kv_cache_stride_order = attn_backend.get_kv_cache_stride_order(
                    include_num_layers_dimension=True
                )
            except (AttributeError, NotImplementedError):
                assert self.tensor_shape is not None
                kv_cache_stride_order = tuple(range(len(self.tensor_shape)))
            kv_cache_shape = tuple(
                kv_cache_shape[index] for index in kv_cache_stride_order
            )

    @property
    def virtually_split_kv_in_blocks(self) -> bool:
        # vLLM 0.33 dropped this property from the TransferTopology base class;
        # 0.27 defined it as "Mamba state regions, no cross-layer interleaving".
        return self.is_mamba and not self._cross_layers_blocks

    def handshake_target_ranks(self, remote_tp_size: int) -> list[int]:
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
