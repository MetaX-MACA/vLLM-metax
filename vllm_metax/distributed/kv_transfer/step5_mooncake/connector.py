# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5-only Mooncake connector. The upstream connector is otherwise unchanged."""

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from . import is_step5_mooncake
from .graph_hooks import install as install_graph_hooks
from .worker import Step5MooncakeConnector as _Step5MooncakeConnector

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


class Step5MooncakeConnector(_Step5MooncakeConnector):
    """Explicit MetaX Step5 connector; owns the CSA handoff."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        return KVCacheAccess.REGISTERS

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        if not is_step5_mooncake(vllm_config):
            raise ValueError("Step5MooncakeConnector requires its explicit module path")
        model = vllm_config.model_config.hf_config
        text_config = getattr(model, "text_config", model)
        if getattr(text_config, "model_type", None) != "step5":
            raise ValueError("Step5MooncakeConnector only supports Step5")
        if role == KVConnectorRole.WORKER:
            install_graph_hooks()
        super().__init__(vllm_config, role, kv_cache_config)


# This connector implements the paged-tail P/D contract.
OWNS_PAGED_TAIL_CONTRACT = True
