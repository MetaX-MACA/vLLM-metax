# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch

import vllm.envs as envs
from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group
from vllm.forward_context import get_forward_context

from vllm.platforms import current_platform

from vllm.distributed.device_communicators.all2all import (
    AgRsAll2AllManager,
    DeepEPLLAll2AllManager,
    DeepEPHTAll2AllManager,
)


class MacaAgRsAll2AllManager(AgRsAll2AllManager):
    """
    An implementation of all2all communication based on
    all-gather (dispatch) and reduce-scatter (combine).
    """

    def __init__(self, cpu_group, tcp_store_group=None):
        super().__init__(cpu_group, tcp_store_group)

    def _get_comm_group(self, is_sequence_parallel: bool) -> Any:
        if is_sequence_parallel:
            return get_ep_group()
        if self.dp_world_size > 1:
            return get_dp_group()
        return get_pcp_group()

    def _get_sizes(self, num_local_tokens: int, comm_group: Any) -> list[int]:
        if self.dp_world_size == 1:
            return [num_local_tokens] * comm_group.world_size

        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        return sizes

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.
        """
        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(hidden_states.shape[0], dist_group)
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        tensors_to_gather = [hidden_states, router_logits]
        if extra_tensors is not None:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        if extra_tensors is not None:
            return (gathered_tensors[0], gathered_tensors[1], gathered_tensors[2:])
        return gathered_tensors[0], gathered_tensors[1]

    @torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
    def _pack(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        topk_id_float = topk_ids.to(torch.float32)

        if extra_tensors is not None and len(extra_tensors) == 1:
            combined = torch.cat([topk_weights, topk_id_float, extra_tensors[0]], dim=1)
        else:
            combined = torch.cat([topk_weights, topk_id_float], dim=1)
        return combined

    def _unpack(
        self,
        topk: int,
        gathered_tensors: list[torch.Tensor],
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        hidden_states = gathered_tensors[0]
        packed = gathered_tensors[1]
        n = packed.shape[1] - 2 * topk
        m = packed.shape[0]
        topk_weights = torch.empty(
            m, topk, device=hidden_states.device, dtype=torch.float32
        )
        topk_ids = torch.empty(m, topk, device=hidden_states.device, dtype=torch.int32)
        scale = torch.empty(m, n, device=hidden_states.device, dtype=torch.float32)
        torch.ops._C.fused_unpack(packed, topk, n, topk_weights, topk_ids, scale)

        if extra_tensors is None:
            return hidden_states, topk_weights, topk_ids

        if len(extra_tensors) == 1:
            return hidden_states, topk_weights, topk_ids, [scale]

        return hidden_states, topk_weights, topk_ids, gathered_tensors[2:]

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Gather hidden_states and router_logits from all dp ranks.

        combined:
        ┌─────────────┬──────────┬─────────┐
        │ weights: K  │ ids: K   │ scale:S │
        └─────────────┴──────────┴─────────┘

        shape = [M_local, 2K + S]
        """
        # NOTE(MetaX): fused_unpack writes FP32 weights/scales and INT32 IDs.
        # Upstream also dispatches packed integer scales and arbitrary extra
        # tensors; preserve their dtype/shape through the generic collective.
        # Keep packing only for the layout supported by the installed kernel.
        if (
            topk_weights.dtype != torch.float32
            or topk_ids.dtype != torch.int32
            or (
                extra_tensors is not None
                and len(extra_tensors) == 1
                and (
                    extra_tensors[0].ndim != 2
                    or extra_tensors[0].dtype != torch.float32
                )
            )
        ):
            return super().dispatch(
                hidden_states,
                topk_weights,
                topk_ids,
                is_sequence_parallel,
                extra_tensors,
            )

        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(hidden_states.shape[0], dist_group)
        assert sizes[dist_group.rank_in_group] == hidden_states.shape[0]

        topk = topk_weights.shape[1]

        combined = self._pack(topk_weights, topk_ids, extra_tensors)

        tensors_to_gather = [hidden_states, combined]

        if extra_tensors is not None and len(extra_tensors) != 1:
            tensors_to_gather.extend(extra_tensors)

        gathered_tensors = dist_group.all_gatherv(
            tensors_to_gather,
            dim=0,
            sizes=sizes,
        )

        return self._unpack(topk, gathered_tensors, extra_tensors)

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Reduce-scatter hidden_states across all dp ranks.
        """
        dist_group = self._get_comm_group(is_sequence_parallel)
        sizes = self._get_sizes(
            hidden_states.shape[0] // dist_group.world_size,
            dist_group,
        )
        hidden_states = dist_group.reduce_scatterv(hidden_states, dim=0, sizes=sizes)
        return hidden_states

    def destroy(self):
        pass


class MacaDeepEPHTAll2AllManager(DeepEPHTAll2AllManager):
    def _make_all2all_kwargs(self) -> dict[Any, Any]:
        import os

        assert os.getenv("MXSHMEM_LIB_PATH", None) is not None, (
            "please setting MXSHMEM_LIB_PATH and add ${MXSHMEM_LIB_PATH} into LD_LIBRARY_PATH"
        )

        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_rdma_bytes = None
        num_qps_per_rank = None

        if self.internode and not envs.VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE:
            num_rdma_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
            num_qps_per_rank = self.num_sms // 2
        else:
            num_rdma_bytes = 0
            num_qps_per_rank = 1

        assert num_rdma_bytes is not None
        assert num_qps_per_rank is not None
        # TODO: remove platform-specific logic
        # once ROCm DeepEP is updated with the latest APIs.
        kwargs = dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            num_qps_per_rank=num_qps_per_rank,
            # /------------------- Metax Modification -----------------------\
            # explicitly_destroy=True,
            # /------------------- Metax Modification -----------------------\
        )
        return kwargs

    def destroy(self):
        with self.handle_cache._lock:
            # /------------------- Metax Modification -----------------------\
            # /---Do not call Buffer.destroy because explicitly_destroy=True is not supported---\

            # for _, handle in self.handle_cache._cache.items():
            #     handle.destroy()
            # \------------------- Metax Modification -----------------------/
            self.handle_cache._cache.clear()


class MacaDeepEPLLAll2AllManager(DeepEPLLAll2AllManager):
    # The installed native runtime supports one CPU RDMA team per process.
    # Target/draft manager wrappers may differ, but identical ordered EP ranks
    # and geometry can safely share a buffer under sequential model execution.
    _shared_ll_handle = None
    _shared_ll_geometry = None

    def get_handle(self, kwargs):
        import os
        import torch.distributed as dist

        capacity = int(os.getenv("VLLM_METAX_DEEPEP_LL_BUFFER_MAX_TOKENS", "0"))
        if capacity == 0:
            return super().get_handle(kwargs)
        expert_capacity = int(
            os.getenv(
                "VLLM_METAX_DEEPEP_LL_BUFFER_MAX_EXPERTS",
                str(kwargs["num_global_experts"]),
            )
        )
        ranks = kwargs["num_ep_ranks"]
        if capacity < kwargs["max_num_tokens_per_dp_rank"]:
            raise ValueError(
                "DeepEP shared LL capacity is smaller than requested token capacity"
            )
        if (
            expert_capacity < kwargs["num_global_experts"]
            or expert_capacity % ranks
            or kwargs["num_global_experts"] != ranks * kwargs["num_local_experts"]
        ):
            raise ValueError(
                "DeepEP shared LL expert allocation cannot accommodate requested expert geometry"
            )
        geometry = (
            tuple(dist.get_process_group_ranks(self.cpu_group)),
            torch.cuda.current_device(),
            kwargs["token_hidden_size"],
            ranks,
            expert_capacity,
            expert_capacity // ranks,
            capacity,
            envs.VLLM_DEEPEP_BUFFER_SIZE_MB,
        )
        cls = MacaDeepEPLLAll2AllManager
        from vllm.logger import init_logger

        init_logger(__name__).warning_once(
            "MetaX DeepEP LL shared buffer: capacity=%s requested_tokens=%d requested_experts=%d reused=%s",
            geometry,
            kwargs["max_num_tokens_per_dp_rank"],
            kwargs["num_global_experts"],
            cls._shared_ll_handle is not None,
        )
        if cls._shared_ll_handle is not None:
            if cls._shared_ll_geometry != geometry:
                raise ValueError(
                    f"Native DeepEP LL buffer rank/hidden geometry mismatch: existing={cls._shared_ll_geometry}, requested={geometry}"
                )
            DeepEPLLAll2AllManager._buffer = cls._shared_ll_handle
            return cls._shared_ll_handle
        # Only reserve upper bounds. Dispatch/combine still receive the actual
        # model expert count (target384, DSpark128) and token count on each call.
        normalized = dict(
            kwargs,
            max_num_tokens_per_dp_rank=capacity,
            num_global_experts=expert_capacity,
            num_local_experts=expert_capacity // ranks,
        )
        handle = super().get_handle(normalized)
        cls._shared_ll_handle = handle
        cls._shared_ll_geometry = geometry
        return handle

    def _make_all2all_kwargs(
        self,
        max_num_tokens_per_dp_rank: int,
        token_hidden_size: int,
        num_ep_ranks: int,
        num_global_experts: int,
        num_local_experts: int,
    ) -> dict[Any, Any]:
        """
        max_num_tokens_per_dp_rank : the maximum number of tokens a DP rank
          can dispatch all the ranks must hold the same value.
        token_hidden_size: the hidden dimension of each token.
        num_ep_ranks: the number of EP group ranks.
        num_global_experts: Number of experts in the model.
        num_local_experts: Number of experts in an EP rank.
        """
        import os

        assert os.getenv("MXSHMEM_LIB_PATH", None) is not None, (
            "please setting MXSHMEM_LIB_PATH and add ${MXSHMEM_LIB_PATH} into LD_LIBRARY_PATH"
        )

        import deep_ep  # type: ignore[import-not-found]

        # Target and DSpark draft models can request different token capacities.
        # Round both allocations up to the configured capacity so the existing
        # handle cache reuses the same native RDMA team. Per-call token bounds
        # remain unchanged. Cache keys still include group/geometry/QP count.
        allocation_capacity = int(
            os.getenv("VLLM_METAX_DEEPEP_LL_BUFFER_MAX_TOKENS", "0")
        )
        if allocation_capacity < 0:
            raise ValueError("DeepEP LL buffer capacity must be nonnegative")
        requested_capacity = max_num_tokens_per_dp_rank
        max_num_tokens_per_dp_rank = max(requested_capacity, allocation_capacity)
        if allocation_capacity:
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "DeepEP LL buffer capacity: requested=%d allocated=%d hidden=%d EP=%d experts=%d",
                requested_capacity,
                max_num_tokens_per_dp_rank,
                token_hidden_size,
                num_ep_ranks,
                num_global_experts,
            )

        # Defaults for internode and intranode are taken from DeepEP tests.
        num_nvl_bytes = envs.VLLM_DEEPEP_BUFFER_SIZE_MB * 1024 * 1024
        num_qps_per_rank = num_local_experts
        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=max_num_tokens_per_dp_rank,
            hidden=token_hidden_size,
            num_ranks=num_ep_ranks,
            num_experts=num_global_experts,
        )

        assert num_rdma_bytes is not None

        return dict(
            group=self.cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_qps_per_rank,
            # /------------------- Metax Modification -----------------------\
            # allow_nvlink_for_low_latency_mode=True,
            # allow_mnnvl=envs.VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL,
            # \------------------- Metax Modification -----------------------/
        )

    def destroy(self):
        with self.handle_cache._lock:
            # /------------------- Metax Modification -----------------------\
            # /---Do not call Buffer.destroy because explicitly_destroy=True is not supported---\

            # for _, handle in self.handle_cache._cache.items():
            #     handle.destroy()
            # \------------------- Metax Modification -----------------------/
            self.handle_cache._cache.clear()
