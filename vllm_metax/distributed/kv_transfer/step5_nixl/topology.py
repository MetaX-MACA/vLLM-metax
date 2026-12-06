# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-KV geometry for the Step5 connector only."""

from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    EngineTransferInfo,
    TransferTopology as UpstreamTransferTopology,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


class TransferTopology(UpstreamTransferTopology):
    def __post_init__(self):
        self.local_physical_heads = max(1, self.total_num_kv_heads // self.tp_size)

        self._engines: dict[tuple[EngineId, int], EngineTransferInfo] = {}

        # Figure out whether the first dimension of the cache is K/V
        # or num_blocks.
        attn_backend = self.attn_backends[0]
        if not self.is_mamba:
            _MOCK_BLOCK_SIZE = 16
            kv_cache_shape: tuple[int, ...] = attn_backend.get_kv_cache_shape(
                num_blocks=1,
                block_size=_MOCK_BLOCK_SIZE,
                num_kv_heads=1,
                head_size=1,
            )
            logger.debug("Test kv_cache_shape: %s", kv_cache_shape)
            split_kv = (
                getattr(
                    attn_backend,
                    "get_kv_cache_transfer_layout",
                    lambda: "blocks_first",
                )()
                == "split_kv"
            )
            if split_kv:
                if self.is_mla or len(kv_cache_shape) != 5:
                    raise ValueError("Split KV requires a five-dimensional GQA cache")
                if kv_cache_shape[:2] != (2, 1):
                    raise ValueError("Split KV must have shape [2, blocks, ...]")
            assert split_kv or kv_cache_shape[0] == 1, (
                "KV cache layout must be blocks-first; expected mocked "
                f"num_blocks=1 in leading dim, got shape {kv_cache_shape}."
            )
            if not self.is_mla and not split_kv:
                assert len(kv_cache_shape) == 4, (
                    "Attention KV cache layout must be standardized as "
                    "[num_blocks, num_kv_heads, block_size, content_size], "
                    f"got shape {kv_cache_shape}."
                )

        self._cross_layers_blocks = False
        if self.tensor_shape is not None:
            self._cross_layers_blocks = (
                len(self.tensor_shape) == len(kv_cache_shape) + 1
            )

        if self._cross_layers_blocks:
            logger.debug("Using cross-layer KV cache")
            _MOCK_NUM_LAYERS = 80
            kv_cache_shape = (_MOCK_NUM_LAYERS,) + kv_cache_shape
            try:
                kv_cache_stride_order = attn_backend.get_kv_cache_stride_order(
                    include_num_layers_dimension=self._cross_layers_blocks
                )
            except (AttributeError, NotImplementedError):
                assert self.tensor_shape is not None
                kv_cache_stride_order = tuple(range(len(self.tensor_shape)))
            kv_cache_shape = tuple(kv_cache_shape[i] for i in kv_cache_stride_order)
