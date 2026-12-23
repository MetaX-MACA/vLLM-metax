# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import logging
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import httpx
import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio

from vllm import envs
from vllm_metax.models.step5 import envs as step5_envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    get_current_attn_backends,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
)
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_path, make_zmq_socket
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec, MLAAttentionSpec
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import select_common_block_size

from vllm_metax.distributed.kv_transfer.step5_kv_layout import packed_kv_pages
from vllm_metax.distributed.kv_transfer.step5_mooncake import (
    enable_csa_tracking,
)
from vllm_metax.distributed.kv_transfer.step5_mooncake.layout import (
    SUMMARY_LAYER_SUFFIX,
    align_regions_by_key,
    is_step5_backends,
    kv_head_range,
    pair_prefix_blocks,
    plan_region_transfer,
    split_cache_segments,
    validate_region_lengths_step5,
)
from vllm_metax.distributed.kv_transfer.step5_mooncake.topology import (
    Step5TransferTopology,
)
from . import kv_audit
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
    raw_tail_rows,
    raw_tail_slots,
    step5_aligned_replay_boundary,
    step5_local_mtp_enabled,
    step5_mtp_contract,
    step5_region_replay_enabled,
    step5_replay_boundary,
)

logger = init_logger(__name__)


_PACKED_HEAD_SUFFIX = "/packed_head"
_PACKED_TOKEN_SUFFIX = "/packed_token"


def _unpack_wire_layer_name(name: str) -> str:
    return name.removesuffix(_PACKED_HEAD_SUFFIX).removesuffix(_PACKED_TOKEN_SUFFIX)


def _step5_protocol_version(config) -> int:
    """Wire protocol advertised by a Step5 PD peer."""
    if step5_local_mtp_enabled(config):
        return 8
    if step5_region_replay_enabled(config):
        return 7
    return 6 if step5_mtp_contract(config)[0] else 5


def _expected_blocks_for_spec(spec: Any, num_external_tokens: int) -> int:
    """Blocks a request should own in one KV-cache group.

    Sliding-window groups are clipped by ``get_sw_clipped_blocks()``, so they
    own a bounded window instead of one block per external token.  The extra
    block covers the unaligned window edge.
    """
    block_size = int(spec.block_size)
    if isinstance(spec.manager_config.params, SlidingWindowManager.Params):
        window = spec.manager_config.params.sliding_window
        if window > 0:
            return min(
                cdiv(num_external_tokens, block_size),
                cdiv(window, block_size) + 1,
            )
    return cdiv(num_external_tokens, block_size)


try:
    from mooncake.engine import TransferEngine
except ImportError:
    logger.warning(
        "Please install mooncake by following the instructions at "
        "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
        "to run VLLM with MooncakeTransferEngine."
    )
    TransferEngine = None

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)


@dataclass(frozen=True)
class TransferRegion:
    layer_name: str
    layer_index: int
    base_addr: int
    block_len: int
    kv_block_len: int
    group_index: int = 0
    # 0 = K plane, 1 = V plane when the cache is blocks-first [B,2,...].
    plane: int = 0


def _get_tp_ratio(local_tp_size: int, remote_tp_size: int) -> int:
    """Return the TP ratio used by heterogeneous TP transfer planning.

    Positive values mean one local rank maps into a larger remote KV region.
    Negative values mean one local rank must gather from multiple remote KV
    regions.
    """
    if local_tp_size >= remote_tp_size:
        assert local_tp_size % remote_tp_size == 0, (
            f"Local tensor parallel size {local_tp_size} is not divisible "
            f"by remote tensor parallel size {remote_tp_size}."
        )
        return local_tp_size // remote_tp_size

    assert remote_tp_size % local_tp_size == 0, (
        f"Remote tensor parallel size {remote_tp_size} is not divisible "
        f"by local tensor parallel size {local_tp_size}."
    )
    return -(remote_tp_size // local_tp_size)


def _expand_transfer_regions(
    base_addrs: list[int],
    block_lens: list[int],
    kv_block_lens: list[int],
    layer_names: list[str],
    layer_indices: list[int],
    is_kv_layout_blocks_first: bool,
    group_indices: list[int] | None = None,
    split_kv_regions: list[bool] | None = None,
) -> list[TransferRegion]:
    """Expand registered KV tensors into the regions transferred by Mooncake."""
    assert (
        len(base_addrs)
        == len(block_lens)
        == len(kv_block_lens)
        == len(layer_names)
        == len(layer_indices)
    ), (
        "Mooncake transfer regions require matching metadata lengths, got "
        f"base_addrs={len(base_addrs)}, block_lens={len(block_lens)}, "
        f"kv_block_lens={len(kv_block_lens)}, "
        f"layer_names={len(layer_names)}, "
        f"layer_indices={len(layer_indices)}."
    )
    if group_indices is None:
        group_indices = [0] * len(layer_names)
    assert len(group_indices) == len(layer_names), (
        "Mooncake transfer regions require matching group metadata lengths, "
        f"got group_indices={len(group_indices)}, layer_names={len(layer_names)}."
    )
    if split_kv_regions is None:
        split_kv_regions = [is_kv_layout_blocks_first] * len(layer_names)
    assert len(split_kv_regions) == len(layer_names), (
        "Mooncake transfer regions require matching split metadata, "
        f"got split_kv_regions={len(split_kv_regions)}, "
        f"layer_names={len(layer_names)}."
    )
    regions: list[TransferRegion] = []
    for (
        base_addr,
        block_len,
        kv_block_len,
        layer_name,
        layer_index,
        group_index,
        split_kv_region,
    ) in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        split_kv_regions,
        strict=False,
    ):
        regions.append(
            TransferRegion(
                layer_name=layer_name,
                layer_index=layer_index,
                base_addr=base_addr,
                block_len=block_len,
                kv_block_len=kv_block_len,
                group_index=group_index,
                plane=0,
            )
        )
        if split_kv_region:
            regions.append(
                TransferRegion(
                    layer_name=layer_name,
                    layer_index=layer_index,
                    base_addr=base_addr + kv_block_len,
                    block_len=block_len,
                    kv_block_len=kv_block_len,
                    group_index=group_index,
                    plane=1,
                )
            )
    return regions


def _compute_sender_transfer_plan(
    local_tp_rank: int,
    local_tp_size: int,
    remote_tp_rank: int,
    remote_tp_size: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    producer_cache_replicated: bool,
) -> tuple[bool, int, int, int]:
    """Plan one producer-rank to one consumer-rank copy for heterogeneous TP."""
    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)

    if tp_ratio == 1:
        return True, 0, 0, local_kv_block_len

    if tp_ratio > 0:
        if producer_cache_replicated:
            return local_tp_rank % tp_ratio == 0, 0, 0, local_kv_block_len
        return (
            True,
            0,
            (local_tp_rank % tp_ratio) * local_kv_block_len,
            local_kv_block_len,
        )

    if producer_cache_replicated:
        return True, 0, 0, local_kv_block_len

    ratio_abs = -tp_ratio
    return (
        True,
        (remote_tp_rank % ratio_abs) * remote_kv_block_len,
        0,
        remote_kv_block_len,
    )


def _can_coalesce_block_transfers(
    local_region_block_len: int,
    remote_region_block_len: int,
    src_region_offset: int,
    dst_region_offset: int,
    transfer_len: int,
) -> bool:
    """Whether a contiguous block group can be emitted as one larger copy."""
    return (
        src_region_offset == 0
        and dst_region_offset == 0
        and transfer_len == local_region_block_len
        and transfer_len == remote_region_block_len
    )


def _validate_asymmetric_region_lengths(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    local_tp_size: int,
    remote_tp_size: int,
    producer_cache_replicated: bool,
) -> str | None:
    """Validate transfer-region metadata for a fixed producer/consumer pair.

    This checks registered KV regions, not per-request block counts. A region
    corresponds to one registered KV tensor, or one K/V half after expansion
    for layouts that store K and V together.
    """
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake asymmetric TP requires matching KV region counts between "
            "producer and consumer."
        )

    if producer_cache_replicated:
        return None

    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)
    for idx, (local_region, remote_region) in enumerate(
        zip(local_regions, remote_regions, strict=False)
    ):
        if tp_ratio == 1:
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake KV region length mismatch for homogeneous TP at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        elif tp_ratio > 0:
            if remote_region.kv_block_len != local_region.kv_block_len * tp_ratio:
                return (
                    "Mooncake destination KV region length does not match the "
                    "producer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )
        else:
            ratio_abs = -tp_ratio
            if local_region.kv_block_len != remote_region.kv_block_len * ratio_abs:
                return (
                    "Mooncake source KV region length does not match the "
                    "consumer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )

    return None


def _align_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
    """Align KV transfer regions by registered layer-name occurrence.

    PP shards own different layer subsets. Positional matching is therefore
    wrong once producer and consumer have different PP layouts. Multiple
    registered transfer buffers for the same layer are represented by repeated
    layer names and matched by occurrence order.
    """

    def keyed_regions(
        regions: list[TransferRegion],
    ) -> list[tuple[tuple[str, int], TransferRegion]]:
        counts: dict[str, int] = defaultdict(int)
        keyed: list[tuple[tuple[str, int], TransferRegion]] = []
        for region in regions:
            occurrence = counts[region.layer_name]
            counts[region.layer_name] += 1
            keyed.append(((region.layer_name, occurrence), region))
        return keyed

    local_keyed = keyed_regions(local_regions)
    remote_keyed = keyed_regions(remote_regions)
    remote_by_key = dict(remote_keyed)
    aligned_local: list[TransferRegion] = []
    aligned_remote: list[TransferRegion] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            return (
                [],
                [],
                (
                    "Mooncake producer registered layer has no matching "
                    f"consumer occurrence: {key[0]} occurrence {key[1]}."
                ),
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                (
                    "Mooncake registered layer index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.layer_index}, consumer="
                    f"{remote_region.layer_index}."
                ),
            )
        if local_region.group_index != remote_region.group_index:
            return (
                [],
                [],
                (
                    "Mooncake registered group index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.group_index}, consumer="
                    f"{remote_region.group_index}."
                ),
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)

    return aligned_local, aligned_remote, None


def _get_tensor_dense_flag(tensor: torch.Tensor) -> bool | None:
    is_dense = getattr(tensor, "is_non_overlapping_and_dense", None)
    if callable(is_dense):
        return bool(is_dense())
    return None


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    req_resume_tokens: dict[ReqId, int] = msgspec.field(default_factory=dict)
    step5_block_size: int = 0
    # Consumer's request-slot raw-tail slabs: (owner layer, base address,
    # slots, bytes per slot). Slots are request-scoped, not page-scoped.
    raw_tail_slot_regions: tuple[tuple[str, int, int, int], ...] = ()
    # Request -> (consumer destination slot, producer source slot), both -1
    # when the consumer falls back to replaying the open CSA region.
    req_raw_tail_slots: dict[ReqId, tuple[int, int]] = msgspec.field(
        default_factory=dict
    )


class MooncakeXferResponseStatus(IntEnum):
    # Transfer finished
    FINISH = 0
    # Continue to receive
    CONTINUE = 1
    # Something wrong, see err_msg
    ERROR = 2


class MooncakeXferResponse(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    status: MooncakeXferResponseStatus
    ok_reqs: list[ReqId] | None = None
    err_reqs: list[ReqId] | None = None
    # Requests whose transfer was explicitly cancelled by the consumer.
    # The producer must retire its send state without treating this as a
    # data-path failure.
    cancelled_reqs: list[ReqId] | None = None
    err_msg: str | None = None
    # Env-gated byte-level KV audit records.  Producer fills src_sha256; the
    # consumer recomputes dst_sha256 from the destination tensor range.
    audit: list[dict[str, Any]] | None = None


@dataclass
class PullReqMeta:
    d_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    remote_engine_id: EngineId
    remote_bootstrap_addr: str
    # Set expire time to avoid infinitely sending requests.
    expire_time: float = float("inf")
    # Designed for one D pairing to multiple P
    pull_tasks_count: int = 0
    pull_failed: bool = False
    # Step5 PD state: first query position after the imported prefix, and the
    # request's full logical block table indexed by scheduler block id. The
    # state restore runs at this boundary, before the consumer's local replay.
    step5_resume_tokens: int | None = None
    step5_transfer_tokens: int | None = None
    step5_block_ids: tuple[tuple[int, ...], ...] | None = None
    # Producer's raw-tail slot for this request and this worker's destination
    # slot, both -1 when the request replays the open CSA region locally.
    raw_tail_slot: int | None = None
    raw_tail_local_slot: int = -1
    # True when the scheduler aborted this receive.  An empty block list alone
    # is also used for a full local prefix hit, which must not be reported as
    # finished_recving; the explicit flag disambiguates the two cases.
    cancel: bool = False

    # Transport-neutral names consumed by the shared PagedTailHandoff.
    @property
    def state_resume_tokens(self) -> int | None:
        return self.step5_resume_tokens

    @property
    def state_transfer_tokens(self) -> int | None:
        return self.step5_transfer_tokens


@dataclass
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    expire_time: float = float("inf")
    need_send: int = 0
    sent: int = 0
    sending: int = 0
    # Stream-ordered fence recorded after the producer's prefill step.  The
    # sender waits for this before reading KV, because Mooncake reads outside
    # the compute stream.  Kept separate from ``ready`` so the scheduler can
    # publish the block table immediately after request_finished().
    fence_event: torch.cuda.Event | None = None


# Side-channel control message from the bootstrap server to every producer
# worker.  The leading NUL keeps it disjoint from msgspec-encoded
# MooncakeXferMetadata, whose first byte is always a msgpack map/array header.
_PUBLISH_CONTROL_PREFIX = b"\x00P0PUB"


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_not_processed: set[TransferId] = set()
        # Producer: request -> leased raw-tail slot for this step. The worker
        # publishes the map before the forward so the capture kernel can write.
        self.reqs_raw_tail_slot: dict[ReqId, int] = {}

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: list[list[int]],
        kv_transfer_params: dict[str, Any],
        load_remote_cache: bool = True,
        step5_resume_tokens: int | None = None,
        step5_transfer_tokens: int | None = None,
        step5_block_ids: tuple[tuple[int, ...], ...] | None = None,
        raw_tail_slot: int | None = None,
        cancel: bool = False,
    ):
        transfer_id = kv_transfer_params["transfer_id"]
        if load_remote_cache:
            remote_engine_id = kv_transfer_params["remote_engine_id"]
            self.reqs_to_recv[remote_engine_id][request_id] = PullReqMeta(
                d_req_id=request_id,
                local_block_ids=local_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=kv_transfer_params["remote_bootstrap_addr"],
                transfer_id=transfer_id,
                step5_resume_tokens=step5_resume_tokens,
                step5_transfer_tokens=step5_transfer_tokens,
                step5_block_ids=step5_block_ids,
                raw_tail_slot=raw_tail_slot,
                cancel=cancel,
            )
        else:
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)


class Step5MooncakeBootstrapServer(MooncakeBootstrapServer):
    """Bootstrap server with a scheduler -> worker send-publish control path.

    A producer request can finish when the engine has no further scheduling
    step, so the normal ``build_connector_meta`` flush may never reach the
    worker.  The scheduler posts the finished request's block table here and
    the worker marks the send ready immediately, without waiting for a next
    scheduler step.
    """

    def __init__(
        self,
        host: str,
        port: int,
        publish_cb: Any,
    ):
        # The parent constructor calls ``self._register_routes()``, which
        # dispatches to the override below; the callback must exist first.
        self._publish_cb = publish_cb
        # The server only lives on TP0/PP0, but the scheduler's finished-send
        # publish must reach every TP/PP worker.  Fan it out over the workers'
        # existing side-channel ZMQ sockets.
        self._publish_ctx = zmq.Context()
        self._publish_sockets: dict[str, zmq.Socket] = {}
        self._publish_lock = threading.Lock()
        super().__init__(host, port)

    def shutdown(self):
        super().shutdown()
        ctx = getattr(self, "_publish_ctx", None)
        if ctx is None:
            return
        with self._publish_lock:
            for sock in self._publish_sockets.values():
                sock.close()
            self._publish_sockets.clear()
        ctx.term()
        self._publish_ctx = None

    def _register_routes(self) -> None:
        super()._register_routes()
        self.app.post("/publish_send")(self.publish_send)
        self.app.post("/cancel_send")(self.cancel_send)

    def _send_publish(self, addr: str, payload: dict[str, Any]) -> None:
        sock = self._publish_sockets.get(addr)
        if sock is None:
            sock = self._publish_ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(addr)
            self._publish_sockets[addr] = sock
        sock.send(_PUBLISH_CONTROL_PREFIX + msgspec.msgpack.encode(payload))

    def _broadcast_publish(self, payload: dict[str, Any]) -> None:
        # The local worker is PP0/TP0 and is already handled by
        # ``_publish_cb``; forward to every other registered worker.
        try:
            local_addr = self.workers[0].worker_addr[0][0]
        except (KeyError, AttributeError):
            local_addr = None
        with self._publish_lock:
            for dp_entry in list(self.workers.values()):
                for tp_entry in list(dp_entry.worker_addr.values()):
                    for addr in list(tp_entry.values()):
                        if addr == local_addr:
                            continue
                        try:
                            self._send_publish(addr, payload)
                        except Exception:
                            logger.exception(
                                "Failed to forward publish for %s to %s",
                                payload.get("transfer_id"),
                                addr,
                            )

    async def publish_send(self, payload: dict[str, Any]) -> dict[str, str]:
        transfer_id = payload.get("transfer_id")
        p_req_id = payload.get("p_req_id")
        block_ids = payload.get("block_ids")
        if not transfer_id or not p_req_id or not isinstance(block_ids, list):
            return {"status": "error", "detail": "invalid publish payload"}
        self._publish_cb(str(transfer_id), str(p_req_id), block_ids)
        self._broadcast_publish(payload)
        return {"status": "ok"}

    async def cancel_send(self, payload: dict[str, Any]) -> dict[str, str]:
        """Abort a producer send from the decoder side.

        The decoder can abort while its receive is in flight, when the
        producer has no further scheduling step to flush ``reqs_not_processed``.
        This loopback control message wakes the producer waiter immediately.
        """
        transfer_id = payload.get("transfer_id")
        if not transfer_id:
            return {"status": "error", "detail": "invalid cancel payload"}
        cancel_payload = {
            "transfer_id": str(transfer_id),
            "p_req_id": str(payload.get("p_req_id") or ""),
            "block_ids": [],
            "cancel": True,
        }
        self._publish_cb(
            cancel_payload["transfer_id"],
            cancel_payload["p_req_id"],
            [],
            cancel=True,
        )
        self._broadcast_publish(cancel_payload)
        return {"status": "ok"}


class Step5MooncakeConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id
        self._metax_vllm_config = vllm_config
        self._metax_kv_cache_config = kv_cache_config
        # Step5 PD: restores CSA/draft state on the worker before the first
        # resumed forward. Built in register_kv_caches, consumer side only.
        self._state_handoff = None

        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None, (
                "kv_cache_config is required for SCHEDULER role"
            )
            self.connector_scheduler: MooncakeConnectorScheduler | None = (
                MooncakeConnectorScheduler(vllm_config, self.engine_id, kv_cache_config)
            )
            self.connector_worker: Step5MooncakeConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = Step5MooncakeConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        # Preserve the layout negotiated by the Step5 attention backends.
        return None

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def update_connector_output(self, connector_output) -> None:
        # Release producer raw-tail slots once the decoder has read and
        # released the request's KV blocks.
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

        from vllm_metax.models.step5.pd_paged_tail import (
            create_handoff,
            enabled as step5_pd_state_enabled,
        )

        config = self._metax_vllm_config
        if step5_pd_state_enabled(config):
            from .handoff import MooncakePagedTailHandoff

            self._state_handoff = create_handoff(
                config,
                self._metax_kv_cache_config,
                MooncakePagedTailHandoff,
            )

    def before_model_forward(
        self,
        requests,
        batch_indices,
        computed_tokens,
        *,
        all_batch_indices=None,
    ) -> None:
        handoff = self._state_handoff
        if handoff is not None:
            # V2 can defer asynchronous loads until after this forward.
            if handoff.producer:
                assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
                handoff.update_producer_slots(self._connector_metadata)
            handoff.before_forward(
                requests,
                batch_indices,
                computed_tokens,
                all_batch_indices=all_batch_indices,
            )
        audit_fn = getattr(self.connector_worker, "audit_before_model_forward", None)
        if audit_fn is not None:
            audit_fn(requests, batch_indices, computed_tokens)

    def reset_model_request_state(self, req_ids) -> None:
        handoff = self._state_handoff
        if handoff is not None:
            handoff.requests_reset(req_ids)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results(finished_req_ids)
        return results.finished_sending, results.finished_recving

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        results = self.connector_worker.get_transfer_results()
        handoff = self._state_handoff
        if handoff is not None:
            handoff.finished(
                results.finished_recving - results.failed_recving,
                finished_req_ids | results.failed_recving,
            )
        return results

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        handoff = self._state_handoff
        if handoff is not None:
            handoff.start_load(self._connector_metadata)
        worker = self.connector_worker
        if (
            worker.is_kv_producer
            and worker.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                "step5_dsa_paged_tail", False
            )
            and any(
                blocks for _, blocks in self._connector_metadata.reqs_to_send.values()
            )
        ):
            # The sender can publish immediately after it receives this metadata.
            torch.cuda.current_stream().synchronize()
        worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """MooncakeConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        worker = self.connector_worker
        if worker is None or not worker.is_kv_producer:
            return
        # Record a stream-ordered fence for every producer step, including the
        # last step of an idle engine. The direct publish path (/publish_send)
        # can wake the sender before the next scheduler step exists; the sender
        # waits on this event before Mooncake reads the producer's KV. The
        # paged-tail path additionally synchronises in start_load_kv() right
        # before the metadata is published, so no full sync is needed here.
        fence_event = torch.cuda.Event()
        fence_event.record(torch.cuda.current_stream())
        worker._last_step_event = fence_event

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return worker-local transfer stats since the last call.

        Note the P/D asymmetry: because Mooncake is P-push (P calls
        batch_transfer_sync_write), P records successful transfer latency,
        bytes, and descriptor counts, while D only records failures
        (recv/ZMQ errors). Aggregated NIXL-style dashboards will find
        successful-transfer metrics on the P worker, not D.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return MooncakeKVConnectorStats(data=data or {})


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods"""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.kv_cache_config = kv_cache_config

        assert vllm_config.kv_transfer_config
        self.is_kv_producer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        # PD with a consumer-side Step5 drafter: keep only the target prefix
        # on the wire and replay the MTP history tail locally on D.  The same
        # flags must be present on the producer so the paged-tail layout and
        # the replay window match on both sides.
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._step5_paged_tail = bool(extra.get("step5_dsa_paged_tail", False))
        self._step5_region_replay = step5_region_replay_enabled(vllm_config)
        self._step5_local_mtp = step5_local_mtp_enabled(vllm_config)
        self._step5_wire_mtp = step5_mtp_contract(vllm_config)
        self._step5_protocol = _step5_protocol_version(vllm_config)
        logger.info("Initializing Mooncake Transfer Engine Scheduler %s", engine_id)

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.kv_cache_groups
            )
        )
        # GDN is represented as a MambaSpec in vLLM. This Mooncake MambaSpec
        # path is currently tested with GDN; Mamba2 is not validated yet.
        self._has_mamba = kv_cache_config.has_mamba_layers

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        # request -> (request, allocated block ids, cancel flag).  The cancel
        # flag distinguishes an aborted in-flight receive from a full local
        # prefix hit; both use an empty residual block list.
        self._reqs_need_recv: dict[ReqId, tuple[Request, list[list[int]], bool]] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()
        # Direct publish: one failed local POST disables the path for this
        # process, so an unreachable bootstrap server cannot stall every
        # request on a timeout.
        self._direct_publish_failed = False
        # Step5 PD: the request's full logical block table, kept only until the
        # connector metadata is built. The state restore indexes it by logical
        # page, so it must not be sliding-window clipped.
        self._step5_handoff_blocks: dict[ReqId, tuple[tuple[int, ...], ...]] = {}
        # Producer-side raw-tail slots. A slot is leased from admission until
        # the decoder releases the request's blocks, so the pool covers unread
        # prefills rather than one batch. Empty on a consumer.
        producer_tail = (
            raw_tail_rows(vllm_config) > 0
            and vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self._raw_tail_lease: dict[ReqId, int] = {}
        self._raw_tail_free: list[int] = (
            list(range(raw_tail_slots(vllm_config))) if producer_tail else []
        )
        self._raw_tail_producer = producer_tail
        self._raw_tail_warned = False
        # A cached prefix served locally is never re-captured, so such a
        # request must not advertise a raw tail.
        self._raw_tail_prefix_hit: dict[str, int] = {}

        # Compute sliding window block counts per KV cache group.
        sw_sizes_tokens: list[tuple[int, int]] = [
            (params.sliding_window, g.block_size)
            if isinstance(
                params := g.manager_config.params, SlidingWindowManager.Params
            )
            else (0, self.block_size)
            for g in kv_cache_config.kv_cache_groups
        ]
        # cdiv(n_tokens, block_size) gives blocks/window; add 1 to
        # conservatively account for boundary overlap.
        self.blocks_per_sw = [
            cdiv(n_tokens, block_size) + 1 if n_tokens else 0
            for n_tokens, block_size in sw_sizes_tokens
        ]

    def get_sw_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip per-group block IDs to sliding window size."""
        if len(block_ids) == 0 or not self._is_hma_required:
            return list(block_ids)
        return [
            blocks[-self.blocks_per_sw[i] :] if self.blocks_per_sw[i] > 0 else blocks
            for i, blocks in enumerate(block_ids)
        ]

    def _publish_send_direct(
        self,
        transfer_id: str,
        p_req_id: str,
        block_ids: list[list[int]],
    ) -> None:
        """Publish a finished producer send to the local worker immediately.

        The normal path (``build_connector_meta`` -> ``record_send_reqs``)
        only runs on a later scheduling step.  A request that finishes as the
        last work item of an idle engine has no such step, so its send would
        stay pending until the 480s abort timeout while the decoder waits.
        This posts the block table over loopback to the worker's bootstrap
        server, which marks the send ready in the sender loop.
        """
        if not block_ids or self._direct_publish_failed:
            return
        if not step5_envs.VLLM_MOONCAKE_DIRECT_PUBLISH:
            return
        host, port = get_mooncake_bootstrap_addr(self.vllm_config)
        if host not in ("127.0.0.1", "0.0.0.0", ""):
            # The bootstrap server binds 0.0.0.0 on this engine's node; the
            # scheduler is co-located with it, so loopback is the shortest
            # path.  A cross-node bootstrap falls back to the normal flush.
            host = "127.0.0.1"
        try:
            response = httpx.post(
                f"http://{host}:{port}/publish_send",
                json={
                    "transfer_id": transfer_id,
                    "p_req_id": p_req_id,
                    "block_ids": block_ids,
                },
                timeout=0.5,
            )
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - fall back to the normal path
            self._direct_publish_failed = True
            logger.warning(
                "Direct send publish to %s:%s failed for %s; falling back to "
                "the next-step flush: %s",
                host,
                port,
                transfer_id,
                exc,
            )
            return
        if step5_envs.VLLM_MOONCAKE_DIRECT_PUBLISH_DEBUG:
            logger.info(
                "Direct send publish: transfer_id=%s p_req_id=%s blocks=%d",
                transfer_id,
                p_req_id,
                sum(len(group) for group in block_ids),
            )

    def _cancel_recv_direct(
        self,
        transfer_id: str,
        d_req_id: str,
        remote_bootstrap_addr: str | None,
    ) -> None:
        """Tell the producer to retire a send even if this engine goes idle.

        ``request_finished()`` only reaches the worker on a later connector
        metadata flush.  When an aborted decoder is the last work item, there
        is no such step and the producer would wait for the ready fence until
        its long abort timeout.  This loopback control message closes that
        window.
        """
        if not remote_bootstrap_addr:
            return
        try:
            response = httpx.post(
                f"{remote_bootstrap_addr}/cancel_send",
                json={
                    "transfer_id": transfer_id,
                    "p_req_id": "",
                    "block_ids": [],
                },
                timeout=0.5,
            )
            response.raise_for_status()
            logger.info(
                "Direct recv cancel: transfer_id=%s d_req_id=%s",
                transfer_id,
                d_req_id,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort wake-up
            logger.warning(
                "Direct recv cancel failed for %s (%s); "
                "falling back to the next-step flush: %s",
                transfer_id,
                d_req_id,
                exc,
            )

    def _lease_raw_tail_slot(self, req_id: str) -> None:
        """Lease the producer slot that carries this request's open region."""
        if req_id in self._raw_tail_lease:
            return
        if self._raw_tail_prefix_hit.get(req_id, 0) > 0:
            # The producer served this prompt's prefix from its own prefix
            # cache and will not recompute those rows, so the open region's
            # tags would be stale. Advertise no tail: the decoder falls back to
            # the region-aligned replay.
            self._raw_tail_lease[req_id] = -1
            return
        if not self._raw_tail_free:
            if not self._raw_tail_warned:
                logger.warning(
                    "Step5 raw-tail slot pool is exhausted; requests fall back "
                    "to the region-aligned replay."
                )
                self._raw_tail_warned = True
            self._raw_tail_lease[req_id] = -1
            return
        self._raw_tail_lease[req_id] = self._raw_tail_free.pop()

    def _release_raw_tail_slot(self, req_id: str) -> None:
        slot = self._raw_tail_lease.pop(req_id, None)
        self._raw_tail_prefix_hit.pop(req_id, None)
        if slot is not None and slot >= 0:
            self._raw_tail_free.append(slot)

    def update_connector_output(self, connector_output) -> None:
        """Return producer slots once the decoder has released its blocks."""
        for req_id in connector_output.finished_sending or ():
            self._release_raw_tail_slot(req_id)

    def _get_remote_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1)."""
        if self._has_mamba and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            params["_p_side_truncated"] = True

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if self._raw_tail_producer and (
            request.request_id not in self._raw_tail_prefix_hit
        ):
            # First offer: whatever prefix the producer's cache already holds
            # will not be recomputed, so its open region cannot be captured.
            self._raw_tail_prefix_hit[request.request_id] = int(num_computed_tokens)

        if params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            assert not self.is_kv_producer
            token_ids = request.prompt_token_ids or []
            count = self._get_remote_prefill_token_count(len(token_ids)) - (
                num_computed_tokens
            )
            if self._step5_paged_tail:
                if not token_ids:
                    raise ValueError(
                        "Step5 PD requires the same tokenized prompt on P/D"
                    )
                if num_computed_tokens != 0:
                    raise ValueError(
                        "Step5 PD requires a full committed producer prefix: "
                        f"num_computed_tokens={num_computed_tokens}"
                    )
                remote_num_tokens = params.get("remote_num_tokens")
                if remote_num_tokens is not None and remote_num_tokens != len(
                    token_ids
                ):
                    raise ValueError(
                        "Step5 PD producer prefix length mismatch: "
                        f"remote={remote_num_tokens} local={len(token_ids)}"
                    )
                wire_mtp = self._step5_wire_mtp
                remote_mtp = params.get("step5_mtp")
                if remote_mtp is not None and tuple(remote_mtp) != wire_mtp:
                    raise ValueError(
                        "Step5 PD MTP contract mismatch: "
                        f"remote={tuple(remote_mtp)} local={wire_mtp}"
                    )
                protocol = params.get("step5_state_protocol")
                if protocol is not None and protocol != self._step5_protocol:
                    raise ValueError(
                        "Step5 PD state protocol mismatch: "
                        f"remote={protocol} local={self._step5_protocol}"
                    )
                mtp_tokens, replay = wire_mtp
                if (
                    self._step5_local_mtp
                    and self.vllm_config.speculative_config is not None
                ):
                    mtp_tokens = (
                        self.vllm_config.speculative_config.num_speculative_tokens
                    )
                if mtp_tokens or self._step5_region_replay:
                    if self._step5_region_replay:
                        # A leased raw-tail slot carries the open CSA region,
                        # so only the local-MTP backoff needs replay (NIXL's
                        # K-1 contract). Without one, reproduce the region cut.
                        remote_slot = params.get("_step5_raw_tail_slot")
                        local_k = mtp_tokens if self._step5_local_mtp else 0
                        if remote_slot is not None and int(remote_slot) >= 0:
                            boundary = step5_replay_boundary(len(token_ids), local_k)
                        else:
                            replay = 8 if self._step5_local_mtp else 1
                            boundary = step5_aligned_replay_boundary(
                                len(token_ids), replay
                            )
                            logger.warning(
                                "Step5 Mooncake region replay has no raw-tail "
                                "slot for request %s; falling back to the "
                                "8-aligned cut (prompt=%d, replay=%d, resume=%d)",
                                request.request_id,
                                len(token_ids),
                                replay,
                                boundary,
                            )
                    else:
                        boundary = max(0, len(token_ids) - replay)
                    count = min(count, boundary - num_computed_tokens)
                    if boundary > count:
                        raise ValueError(
                            "Step5 PD replay boundary exceeds the imported prefix: "
                            f"boundary={boundary} prefix={count}"
                        )
                    if boundary > 0:
                        # The consumer restores its CSA/draft state at this
                        # boundary, after the READ completes and before the
                        # local replay forward.
                        params["_step5_state_resume_tokens"] = boundary
                        params["_step5_state_transfer_tokens"] = boundary
                    if count > 0:
                        return count, True
                    return 0, False
                remote_slot = params.get("_step5_raw_tail_slot")
                if remote_slot is not None and int(remote_slot) >= 0:
                    boundary = len(token_ids) - 1
                else:
                    boundary = step5_aligned_replay_boundary(len(token_ids), 8)
                    logger.warning(
                        "Step5 Mooncake replay has no raw-tail slot for request "
                        "%s; falling back to the 8-aligned cut "
                        "(prompt=%d, replay=8, resume=%d)",
                        request.request_id,
                        len(token_ids),
                        boundary,
                    )
                count = min(count, boundary - num_computed_tokens)
                if boundary > count:
                    raise ValueError(
                        "Step5 PD replay boundary exceeds the imported prefix: "
                        f"boundary={boundary} prefix={count}"
                    )
                if boundary > 0:
                    params["_step5_state_resume_tokens"] = boundary
                    params["_step5_state_transfer_tokens"] = boundary
            if count > 0:
                return count, True

        if params.get("do_remote_decode") and self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            if all(
                p in params
                for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            ):
                # If remote_blocks and num_external_tokens = 0, we have
                # a full prefix cache hit on the D worker. We need to call
                # send_notif in _read_blocks to free the memory on the P.
                unhashed_block_ids = (
                    blocks.get_unhashed_block_ids_all_groups()
                    if num_external_tokens > 0
                    else ()
                )
                local_block_ids = self.get_sw_clipped_blocks(unhashed_block_ids)
                if num_external_tokens and params.get("_step5_state_resume_tokens"):
                    # Preserve logical positions for both the transfer and restore.
                    logical_blocks = blocks.get_block_ids()
                    local_block_ids = [list(group) for group in logical_blocks]
                    self._step5_handoff_blocks[request.request_id] = tuple(
                        tuple(group) for group in logical_blocks
                    )
                if kv_audit.enabled():
                    kv_audit.record(
                        "meta_alloc",
                        {
                            "req_id": request.request_id,
                            "num_external_tokens": int(num_external_tokens),
                            "num_computed_tokens": int(
                                getattr(request, "num_computed_tokens", -1)
                            ),
                            "num_prompt_tokens": int(
                                getattr(request, "num_prompt_tokens", -1)
                            ),
                            "local_block_ids": [
                                [int(b) for b in group] for group in local_block_ids
                            ],
                            "block_counts": [len(group) for group in local_block_ids],
                            "group_specs": [
                                self.kv_cache_config.kv_cache_groups[
                                    i
                                ].manager_cls.__name__
                                for i in range(len(local_block_ids))
                                if i < len(self.kv_cache_config.kv_cache_groups)
                            ],
                            "expected_blocks": [
                                _expected_blocks_for_spec(
                                    self.kv_cache_config.kv_cache_groups[i],
                                    int(num_external_tokens),
                                )
                                for i in range(len(local_block_ids))
                                if i < len(self.kv_cache_config.kv_cache_groups)
                            ],
                            "step5_resume_tokens": params.get(
                                "_step5_state_resume_tokens"
                            ),
                            "step5_transfer_tokens": params.get(
                                "_step5_state_transfer_tokens"
                            ),
                            "step5_block_ids": self._step5_handoff_blocks.get(
                                request.request_id
                            ),
                            "remote_engine_id": params.get("remote_engine_id"),
                            "transfer_id": params.get("transfer_id"),
                            "block_size": int(self.block_size),
                        },
                    )
                # Get unhashed blocks to pull from remote.
                self._reqs_need_recv[request.request_id] = (
                    request,
                    local_block_ids,
                    False,
                )
            else:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            else:
                # Lease before the forward: the capture kernel writes this slot
                # in the step that produces the request's KV, and the decoder
                # may read it as soon as the response is published. Released
                # with the request's blocks.
                self._lease_raw_tail_slot(request.request_id)
                # Add an empty list to worker to create event.
                self._reqs_need_send[request.request_id] = (request, [])

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, (req, block_ids, cancel) in self._reqs_need_recv.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    step5_resume_tokens=req.kv_transfer_params.get(
                        "_step5_state_resume_tokens"
                    ),
                    step5_transfer_tokens=req.kv_transfer_params.get(
                        "_step5_state_transfer_tokens"
                    ),
                    step5_block_ids=self._step5_handoff_blocks.pop(req_id, None),
                    raw_tail_slot=req.kv_transfer_params.get("_step5_raw_tail_slot"),
                    cancel=cancel,
                )
            self._reqs_need_recv.clear()

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()
            # Published before the forward so the capture kernel can write each
            # live request's open CSA region into its leased slot.
            meta.reqs_raw_tail_slot = dict(self._raw_tail_lease)

        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """

        params = request.kv_transfer_params
        self._step5_handoff_blocks.pop(request.request_id, None)
        logger.debug(
            "MooncakeConnector request_finished, req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params or not params.get("transfer_id"):
            return False, None

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            self._cancel_recv_direct(
                params["transfer_id"],
                request.request_id,
                params.get("remote_bootstrap_addr"),
            )
            self._reqs_need_recv[request.request_id] = (request, [], False)
            params["do_remote_prefill"] = False
            return False, None

        if self.is_kv_consumer and request.status in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
            RequestStatus.FINISHED_IGNORED,
        ):
            # The decoder may abort while the request is in
            # WAITING_FOR_REMOTE_KVS.  The scheduler has already delayed the
            # block free, so the worker must emit finished_recving after the
            # cancelled receive is retired; otherwise the blocks (and the
            # engine step waiting on them) are stranded forever.
            # Preserve the allocated table if the metadata has not been
            # flushed yet: it tells the worker this request really owned
            # remote blocks before the abort.
            self._cancel_recv_direct(
                params["transfer_id"],
                request.request_id,
                params.get("remote_bootstrap_addr"),
            )
            previous = self._reqs_need_recv.get(request.request_id)
            if previous is not None:
                self._reqs_need_recv[request.request_id] = (
                    previous[0],
                    previous[1],
                    True,
                )
            else:
                self._reqs_need_recv[request.request_id] = (request, [], True)
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        assert not self.is_kv_consumer

        if request.status in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
            RequestStatus.FINISHED_IGNORED,
        ):
            # The producer request was abandoned before it produced usable KV
            # (abort/error/ignored).  Do not publish it; tell D it will not
            # arrive so the consumer does not wait for the abort timeout.
            self._reqs_not_processed.add(params["transfer_id"])
            # Nothing will read the raw tail: give its slot back now.
            self._release_raw_tail_slot(request.request_id)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        if not delay_free_blocks:
            self._release_raw_tail_slot(request.request_id)

        if delay_free_blocks:
            clipped_blocks = self.get_sw_clipped_blocks(block_ids)
            send_blocks = (
                [list(group) for group in block_ids]
                if self._step5_paged_tail
                else clipped_blocks
            )
            self._reqs_need_send[request.request_id] = (request, send_blocks)
            # Do not rely on a next scheduler step to flush this send: the
            # engine may go idle right after this request and the decoder
            # would wait for the full abort timeout.
            self._publish_send_direct(
                params["transfer_id"],
                request.request_id,
                send_blocks,
            )

        if self._step5_paged_tail:
            transfer_params = dict(params)
            transfer_params.update(
                remote_num_tokens=request.num_prompt_tokens,
                step5_state_protocol=self._step5_protocol,
                step5_mtp=self._step5_wire_mtp,
                _step5_raw_tail_slot=self._raw_tail_lease.get(request.request_id, -1),
            )
            return delay_free_blocks, transfer_params

        return delay_free_blocks, None


class Step5MooncakeConnectorWorker:
    """Implementation of Worker side methods"""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if TransferEngine is None:
            logger.error("Mooncake is not available")
            raise RuntimeError("Mooncake is not available")
        logger.info("Initializing Mooncake Transfer Engine worker %s", engine_id)

        self.vllm_config = vllm_config
        # Capture device BEFORE TransferEngine init — MNNVL's NVLink allocator
        # may change the current CUDA device during engine.initialize().
        self.device_id = torch.accelerator.current_device_index()
        current_platform.set_device(self.device_id)

        self.engine = TransferEngine()
        self.hostname = get_ip()

        assert (kv_transfer_config := vllm_config.kv_transfer_config)
        self.is_kv_producer: bool = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer: bool = kv_transfer_config.kv_role == "kv_consumer"
        self.num_sender_workers = kv_transfer_config.kv_connector_extra_config.get(
            "num_workers", 10
        )
        # Create more tasks than workers to keep the thread pool saturated.
        # Tasks can await async events, so a surplus (2x is a robust heuristic)
        # prevents workers from idling.
        self.num_sender_tasks = self.num_sender_workers * 2
        protocol = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "mooncake_protocol", "rdma"
        )
        device_name = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "device_name", ""
        )
        logger.info(
            "The Mooncake Transfer Engine is using %s as its protocol.", protocol
        )
        ret_value = self.engine.initialize(
            self.hostname, "P2PHANDSHAKE", protocol, device_name
        )
        if ret_value != 0:
            raise RuntimeError("Mooncake Transfer Engine initialization failed.")

        self.rpc_port = self.engine.get_rpc_port()

        logger.debug(
            "Mooncake Transfer Engine initialized at %s:%d",
            self.hostname,
            self.rpc_port,
        )

        self._remote_agents: dict[EngineId, dict[int, dict[int, str]]] = {}
        self._pending_bootstrap_queries: dict[str, asyncio.Event] = {}
        self.side_channel_port: int = 0  # we will bind it in register_kv_caches()
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.block_len_per_layer: list[int] = []
        self.kv_block_len_per_layer: list[int] = []
        self.registered_layer_names: list[str] = []
        self.registered_layer_indices: list[int] = []
        self.registered_group_indices: list[int] = []
        self.seen_base_addresses: list[int] = []

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group

        self.kv_caches_base_addr: list[int] = []
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}
        self._raw_tail_slabs: list[torch.Tensor] = []
        self._raw_tail_pools: list[tuple[str, int, int, int]] = []
        self._raw_tail_slot_regions: tuple[tuple[str, int, int, int], ...] = ()
        # Transfer ids the producer has already abandoned.  A late consumer
        # metadata request must not resurrect them and wait for a ready fence.
        self._cancelled_transfers: set[TransferId] = set()
        # Env-gated metadata audit: expected imported prefix / block table,
        # keyed by the decoder request id and consumed once in before_forward.
        self._audit_expected: dict[str, dict[str, Any]] = {}
        self._audit_seen: set[tuple[Any, ...]] = set()
        # Last producer-step CUDA event.  ``wait_for_save()`` records it on the
        # compute stream after every prefill step; direct publishes and the
        # normal metadata path attach it to SendBlockMeta so the sender can
        # wait for KV visibility before Mooncake reads GPU memory.
        self._last_step_event: torch.cuda.Event | None = None

        # For kv_both, we will act both prefiller and decoder.
        if not self.is_kv_consumer:
            # Background threads for sending kvcaches to D.
            # Each pool thread must be bound to the correct CUDA device
            # because CUDA device selection is thread-local.
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self.num_sender_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                self.num_sender_workers,
            )
            # An asyncio queue to buffer incoming requests for the sender
            self.sender_worker_queue = asyncio.Queue[tuple[bytes, bytes]]()
            self.sender_loop = asyncio.new_event_loop()
            # Background thread for processing new sending requests.
            self._sender_listener_t = threading.Thread(
                target=_async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

            # Start bootstrap server on global rank 0.
            if should_launch_bootstrap_server(vllm_config):
                _, port = get_mooncake_bootstrap_addr(vllm_config)
                self.bootstrap_server = Step5MooncakeBootstrapServer(
                    "0.0.0.0", port, self._on_scheduler_publish
                )
                self.bootstrap_server.start()

        if not self.is_kv_producer:
            self.receiver_loop = asyncio.new_event_loop()
            self._mooncake_receiver_t = threading.Thread(
                target=_async_loop, args=(self.receiver_loop,), daemon=True
            )
            self._mooncake_receiver_t.start()
            logger.debug("Mooncake Decoder: start receiver thread")

        self.finished_sending_reqs: set[ReqId] = set()
        self.finished_recving_reqs: set[ReqId] = set()
        self._failed_recving_reqs: set[ReqId] = set()
        # Consumer receives that actually own a remote block table.  Only
        # these may emit finished_recving; a full local prefix hit must not.
        self._active_recv_reqs: set[ReqId] = set()
        # Requests the scheduler explicitly aborted while a receive was in
        # flight.  Their completion is cleanup, never a promotable KV load.
        self._cancelled_recv_reqs: set[ReqId] = set()
        # The receiver coroutines add to `finished_recving_reqs` from the
        # asyncio thread.  get_finished() used to read it through a
        # run_coroutine_threadsafe(...).result() round-trip, which blocks the
        # runner for a scheduler step.  A plain lock-protected swap is enough
        # and, importantly, never blocks the CUDA stream window between a
        # graph replay and the eager postprocess.
        self._finished_recv_lock = threading.Lock()
        # Consumer-side split-head merge state.  When D owns more KV heads per
        # rank than P (D_TP < P_TP), every producer page is written as one
        # contiguous piece of the consumer page; these pieces are restored to
        # token-major order after all producer ranks finish.
        self._split_pending_merges: dict[ReqId, tuple[list[list[int]], int]] = {}
        self._split_merge_events: dict[ReqId, torch.cuda.Event] = {}
        self._split_merge_failed: set[ReqId] = set()
        self._split_merge_launched: set[ReqId] = set()
        # Consumer blocks whose remote data failed to arrive.  The scheduler
        # polls get_block_ids_with_load_errors() every step and, with
        # kv_load_failure_policy=fail, turns the affected requests into
        # FINISHED_ERROR instead of decoding from a truncated KV prefix.
        self._invalid_block_ids: set[int] = set()
        self._invalid_block_ids_lock = threading.Lock()

        self.xfer_stats = MooncakeKVConnectorStats()

        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.kv_cache_config = kv_cache_config
        self.use_mla = self.model_config.use_mla
        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        self.attn_backends = get_current_attn_backends(vllm_config)
        self.kv_cache_layout = (
            vllm_config.cache_config.get_resolved_kv_cache_layout().name
        )
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.debug("Detected kv cache layout %s", self.kv_cache_layout)

        self._tp_size: dict[EngineId, int] = {self.engine_id: self.tp_size}
        self._layer_specs: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.kv_cache_groups:
            self._layer_specs.update(group.kv_cache_specs)
        self._layer_group_indices: dict[str, int] = {
            layer: group_index
            for group_index, group in enumerate(kv_cache_config.kv_cache_groups)
            for layer in group.layer_names
        }
        self.transfer_topo = Step5TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            is_mamba=kv_cache_config.has_mamba_layers,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
        )

        self.async_zmq_ctx = zmq.asyncio.Context()
        self._encoder = msgspec.msgpack.Encoder()
        self._xfer_meta_decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)

        self._step5_active = is_step5_backends(self.attn_backends)
        self.transfer_topo.is_consumer = bool(self.is_kv_consumer)

    def _sync_block_size_with_kernel_base(self) -> None:
        # When speculative decoding (e.g. Eagle) is enabled, the main model
        # and draft model may use different attention backends with different
        # physical block sizes. Pick the common (smallest) block size so that
        # KV-cache registration and transfer work correctly for both models.
        backends = get_current_attn_backends(self.vllm_config)
        kernel_block_size = select_common_block_size(self.block_size, backends)
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size

    def __del__(self):
        self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        self.async_zmq_ctx.term()
        if not self.is_kv_consumer:
            self._sender_executor.shutdown(wait=False)
            if self.sender_loop.is_running():
                self.sender_loop.call_soon_threadsafe(self.sender_loop.stop)
                self._sender_listener_t.join()
            if should_launch_bootstrap_server(self.vllm_config) and hasattr(
                self, "bootstrap_server"
            ):
                self.bootstrap_server.shutdown()
        if not self.is_kv_producer and self.receiver_loop.is_running():
            self.receiver_loop.call_soon_threadsafe(self.receiver_loop.stop)
            self._mooncake_receiver_t.join()

    async def register_worker_with_bootstrap(self):
        host, port = get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
        )
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                logger.debug("Successfully registered with bootstrap server at %s", url)
                break
            except httpx.ConnectError:
                # Bootstrap server not ready, wait for a while and retry.
                await asyncio.sleep(1)
            except Exception as e:
                err_msg = (
                    e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
                )
                logger.error(
                    "Error registering %s with bootstrap server: %s", payload, err_msg
                )
                raise e

    async def _mooncake_sender_listener(self, ready_event: threading.Event):
        """
        Background thread that listens for Mooncake requests, dispatches them
        to a thread pool, and sends acknowledgments upon completion.
        """

        sock = self.async_zmq_ctx.socket(zmq.ROUTER)
        self.side_channel_port = sock.bind_to_random_port(f"tcp://{self.hostname}")
        logger.debug(
            "Mooncake sender starting listening on path: tcp://%s:%d",
            self.hostname,
            self.side_channel_port,
        )

        await self.register_worker_with_bootstrap()

        # Create async worker tasks that process items from the queue
        sender_tasks = [
            asyncio.create_task(self._sender_worker(sock))
            for _ in range(self.num_sender_tasks)
        ]

        ready_event.set()

        try:
            while True:
                identity, metadata_bytes = await sock.recv_multipart()
                await self.sender_worker_queue.put((identity, metadata_bytes))
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
        except Exception as e:
            logger.error("Error in Mooncake sender thread: %s. Exiting thread.", str(e))
        finally:
            # Clean up worker tasks
            for task in sender_tasks:
                task.cancel()
            await asyncio.gather(*sender_tasks, return_exceptions=True)
            sock.close()

    async def _sender_worker(self, sock: zmq.asyncio.Socket):
        while True:
            try:
                identity, metadata_bytes = await self.sender_worker_queue.get()
                if metadata_bytes.startswith(_PUBLISH_CONTROL_PREFIX):
                    try:
                        payload = msgspec.msgpack.decode(
                            metadata_bytes[len(_PUBLISH_CONTROL_PREFIX) :]
                        )
                        await self._mark_send_ready(
                            str(payload["transfer_id"]),
                            str(payload.get("p_req_id") or ""),
                            payload.get("block_ids") or [],
                            cancel=bool(payload.get("cancel", False)),
                        )
                    except Exception as e:
                        logger.error("Error processing publish control: %s", e)
                    finally:
                        self.sender_worker_queue.task_done()
                    continue
                try:
                    metadata = self._xfer_meta_decoder.decode(metadata_bytes)
                    await self.send_kv_to_decode(identity, sock, metadata)
                except Exception as e:
                    logger.error("Error processing Mooncake xfer request: %s", e)
                    error_response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR, err_msg=str(e)
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(error_response))
                    )
                finally:
                    self.sender_worker_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in _sender_worker: %s", e)

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ):
        pending_reqs: dict[ReqId, SendBlockMeta] = {}
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in remote_tp_ranks:
            # This D worker does not pair with the P worker.
            msg = (
                "This D tp_rank "
                f"{meta.remote_tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
            self.registered_layer_names,
            self.registered_layer_indices,
            self.registered_group_indices,
        )
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
        )
        local_regions, remote_regions, align_err = align_regions_by_key(
            local_regions, remote_regions
        )
        if align_err is not None:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=align_err,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        validation_err = validate_region_lengths_step5(
            local_regions=local_regions,
            remote_regions=remote_regions,
            local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
        )
        if validation_err is not None:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=validation_err,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        cancelled_reqs: list[ReqId] = []
        for d_req_id, (transfer_id, block_ids) in meta.req_blocks.items():
            if transfer_id in self._cancelled_transfers or not any(block_ids):
                # Consumer aborted or had a full local prefix hit: release the
                # producer state immediately.  Do not wait for a ready fence;
                # in particular, an empty block list is a release notification,
                # not a KV page address.
                self._cancelled_transfers.add(transfer_id)
                if len(self._cancelled_transfers) > 4096:
                    self._cancelled_transfers.clear()
                    self._cancelled_transfers.add(transfer_id)
                send_meta = self.reqs_need_send.pop(transfer_id, None)
                if send_meta is not None:
                    # Do not emit finished_sending here.  An aborted producer
                    # request has already been freed by the scheduler, and a
                    # late finished_sending for a removed request trips the
                    # scheduler's ``assert req_id in self.requests``.
                    send_meta.cancelled.set()
                cancelled_reqs.append(d_req_id)
                logger.info(
                    "Mooncake release/cancel transfer %s for %s "
                    "(empty_blocks=%s cancelled=%s)",
                    transfer_id,
                    d_req_id,
                    not any(block_ids),
                    transfer_id in self._cancelled_transfers,
                )
                continue
            if transfer_id not in self.reqs_need_send:
                # This req is not enqueued in P side yet, create it here.
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            send_meta = self.reqs_need_send[transfer_id]
            pending_reqs[d_req_id] = send_meta

        if not pending_reqs and cancelled_reqs:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                cancelled_reqs=cancelled_reqs,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return

        async def wait_and_ret(
            d_req_id: ReqId, send_meta: SendBlockMeta
        ) -> tuple[ReqId, SendBlockMeta, bool]:
            ready_task = asyncio.create_task(send_meta.ready.wait())
            cancel_task = asyncio.create_task(send_meta.cancelled.wait())
            await asyncio.wait(
                [ready_task, cancel_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in (ready_task, cancel_task):
                if not task.done():
                    task.cancel()
            return d_req_id, send_meta, send_meta.cancelled.is_set()

        wait_tasks = [
            asyncio.create_task(wait_and_ret(d_req_id, send_meta))
            for d_req_id, send_meta in pending_reqs.items()
        ]

        while wait_tasks:
            done, pending = await asyncio.wait(
                wait_tasks,
                timeout=max(
                    30,
                    step5_envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
                ),
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not done:
                # Timeout, abort all pending requests and release their block
                # tables.  Waiting for the 2-hour abort timeout here leaves
                # the producer and decoder mutually stuck after a disconnect.
                for task in wait_tasks:
                    task.cancel()
                for d_req_id, send_meta in pending_reqs.items():
                    self.reqs_need_send.pop(send_meta.transfer_id, None)
                    send_meta.cancelled.set()
                logger.warning(
                    "Timeout waiting for P side ready: %s", list(pending_reqs)
                )
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH,
                    err_reqs=list(pending_reqs),
                    cancelled_reqs=cancelled_reqs or None,
                    err_msg="Timeout waiting for P side ready.",
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                break

            wait_tasks = list(pending)
            response_status = (
                MooncakeXferResponseStatus.CONTINUE
                if wait_tasks
                else MooncakeXferResponseStatus.FINISH
            )
            ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
            for task in done:
                d_req_id, send_meta, was_cancelled = task.result()
                del pending_reqs[d_req_id]
                if was_cancelled:
                    self.reqs_need_send.pop(send_meta.transfer_id, None)
                    cancelled_reqs.append(d_req_id)
                    logger.info(
                        "Mooncake send cancelled transfer=%s req=%s",
                        send_meta.transfer_id,
                        d_req_id,
                    )
                    continue
                # Do we still in reqs_need_send (not expired)?
                if send_meta.transfer_id in self.reqs_need_send:
                    # Mark it sending to avoid expiration.
                    send_meta.sending += 1
                    if not send_meta.need_send:
                        self.resolve_need_send(send_meta, remote_tp_ranks)
                    ready_reqs.append((d_req_id, send_meta))
                else:
                    # Otherwise (expired, very unlikely), just forget it.
                    logger.warning(
                        "Request %s expired before sending on P side.", d_req_id
                    )

            (
                src_ptrs,
                dst_ptrs,
                lengths,
                audit_entries,
                err_reqs,
                err_msg,
            ) = await self._build_transfer_params(
                ready_reqs,
                meta,
                local_regions,
                remote_regions,
            )
            err_req_set = set(err_reqs)
            ok_ready_reqs = [
                (d_req_id, send_meta)
                for d_req_id, send_meta in ready_reqs
                if d_req_id not in err_req_set
            ]

            if src_ptrs:
                remote_session = f"{meta.remote_hostname}:{meta.remote_port}"
                ret_value = await self.sender_loop.run_in_executor(
                    self._sender_executor,
                    self._send_blocks,
                    remote_session,
                    src_ptrs,
                    dst_ptrs,
                    lengths,
                    audit_entries,
                )

                if ret_value != 0:
                    transfer_err_msg = f"Mooncake transfer engine returned {ret_value}"
                    err_msg = (
                        transfer_err_msg
                        if err_msg is None
                        else f"{err_msg}; {transfer_err_msg}"
                    )
                    err_reqs = list(err_reqs)
                    for d_req_id, _ in ok_ready_reqs:
                        err_reqs.append(d_req_id)
                        err_req_set.add(d_req_id)
                    ok_ready_reqs = []

            for d_req_id, send_meta in ready_reqs:
                send_meta.sending -= 1

                if d_req_id in err_req_set:
                    # Retire the send entry, but do not emit finished_sending:
                    # the producer request may already be gone (client abort),
                    # and a late notification would trip the scheduler assert.
                    self.reqs_need_send.pop(send_meta.transfer_id, None)
                    send_meta.cancelled.set()
                    continue

                send_meta.sent += 1
                if (
                    send_meta.sent == send_meta.need_send
                    and self.reqs_need_send.pop(send_meta.transfer_id, None) is not None
                ):
                    self.finished_sending_reqs.add(send_meta.p_req_id)

            response = MooncakeXferResponse(
                status=response_status,
                ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
                err_reqs=err_reqs or None,
                cancelled_reqs=cancelled_reqs or None,
                err_msg=err_msg,
                audit=audit_entries or None,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))

    def resolve_need_send(
        self,
        send_meta: SendBlockMeta,
        remote_tp_ranks: list[int],
    ):
        # Prepare for heterogeneous TP (one P pairs to multiple D)
        send_meta.need_send = len(remote_tp_ranks)
        logger.debug(
            "Mooncake request %s will be served by %d consumer TP workers: TP ranks=%s",
            send_meta.transfer_id,
            send_meta.need_send,
            remote_tp_ranks,
        )

    def _logical_to_kernel_block_ids(
        self, block_ids: list[list[int]]
    ) -> list[list[int]]:
        # For example, if a 544-token logical block is served by 32-token
        # FA kernel blocks, FA block id k expands to [17k, ..., 17k + 16],
        # while the matching Mamba/GDN state block remains k. Only attention
        # groups need logical block ids expanded to kernel block ids; Mamba/GDN
        # state block ids stay in the logical/page-id space.
        if self._physical_blocks_per_logical_kv_block == 1:
            return block_ids

        block_arange = np.arange(self._physical_blocks_per_logical_kv_block).reshape(
            1, -1
        )
        group_specs = self.kv_cache_config.kv_cache_groups
        return [
            (
                np.asarray(group)[:, None] * self._physical_blocks_per_logical_kv_block
                + block_arange
            )
            .reshape(-1)
            .tolist()
            if not issubclass(group_specs[i].manager_cls, MambaManager)
            else group
            for i, group in enumerate(block_ids)
        ]

    async def _build_transfer_params_base(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        list[ReqId],
        str | None,
    ]:
        src_ptrs = []
        dst_ptrs = []
        lengths = []
        err_reqs: list[ReqId] = []
        err_msg: str | None = None
        remote_session = f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"

        for d_req_id, send_meta in ready_reqs:
            _, remote_block_ids_per_group = agent_meta.req_blocks[d_req_id]

            if not remote_block_ids_per_group or all(
                len(g) == 0 for g in remote_block_ids_per_group
            ):
                continue

            if len(send_meta.local_block_ids) != len(remote_block_ids_per_group):
                logger.error(
                    "req %s: KV group count mismatch: local=%d, remote=%d",
                    d_req_id,
                    len(send_meta.local_block_ids),
                    len(remote_block_ids_per_group),
                )
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "KV group count mismatch"
                continue

            # Keep KV-cache group identity. Hybrid/HMA groups can carry
            # different semantics (e.g. full-attention KV pages vs GDN/Mamba
            # inner-state slots), so their block IDs must not be flattened and
            # reused for every registered region.
            local_block_ids_by_group: list[list[int]] = []
            remote_block_ids_by_group: list[list[int]] = []
            has_block_error = False
            group_specs = self.kv_cache_config.kv_cache_groups
            for group_index, (local_group, remote_group) in enumerate(
                zip(send_meta.local_block_ids, remote_block_ids_per_group, strict=False)
            ):
                is_mamba_group = issubclass(
                    group_specs[group_index].manager_cls,
                    MambaManager,
                )
                if is_mamba_group:
                    # Mamba/GDN prefix caching can use null blocks only as
                    # align-mode placeholders. They do not carry transferable
                    # state, so skip them on both producer and consumer sides.
                    local_group = [
                        block_id
                        for block_id in local_group
                        if block_id != NULL_BLOCK_ID
                    ]
                    remote_group = [
                        block_id
                        for block_id in remote_group
                        if block_id != NULL_BLOCK_ID
                    ]

                n_local = len(local_group)
                n_remote = len(remote_group)
                if n_local < n_remote:
                    logger.error(
                        "req %s: local blocks(%d) < remote blocks(%d) "
                        "in a KV cache group (is_mamba_group=%s)",
                        d_req_id,
                        n_local,
                        n_remote,
                        is_mamba_group,
                    )
                    has_block_error = True
                    break
                elif n_local > n_remote:
                    # Partial prefix cache hit: just read uncomputed blocks.
                    local_group = local_group[-n_remote:] if n_remote > 0 else []
                local_block_ids_by_group.append(local_group)
                remote_block_ids_by_group.append(remote_group)

            if has_block_error:
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "P num blocks less than D"
                continue

            if not any(local_block_ids_by_group):
                continue

            local_block_ids_by_group = self._logical_to_kernel_block_ids(
                local_block_ids_by_group
            )
            remote_block_ids_by_group = self._logical_to_kernel_block_ids(
                remote_block_ids_by_group
            )

            for local_region, remote_region in zip(
                local_regions, remote_regions, strict=False
            ):
                assert local_region.group_index == remote_region.group_index, (
                    "Aligned Mooncake transfer regions must belong to the same "
                    "KV group."
                )
                group_index = local_region.group_index
                assert group_index < len(local_block_ids_by_group), (
                    "Transfer region references a missing KV group."
                )
                local_block_ids = local_block_ids_by_group[group_index]
                remote_block_ids = remote_block_ids_by_group[group_index]
                if not local_block_ids:
                    continue

                # Group by indices within this region's KV-cache group only.
                group_local_block_ids, group_remote_block_ids = (
                    group_concurrent_contiguous(local_block_ids, remote_block_ids)
                )
                (
                    should_transfer,
                    src_region_offset,
                    dst_region_offset,
                    transfer_len,
                ) = self._get_sender_transfer_plan(
                    local_kv_block_len=local_region.kv_block_len,
                    remote_kv_block_len=remote_region.kv_block_len,
                    remote_tp_rank=agent_meta.remote_tp_rank,
                    remote_tp_size=agent_meta.remote_tp_size,
                )
                if not should_transfer:
                    # Replicated KV cache: only one producer rank in the TP group
                    # needs to send the actual bytes for this paired decoder rank.
                    # TODO: Account for replicated producer KV in
                    # get_target_remote_ranks() so we can avoid sending
                    # unnecessary ZMQ requests and remove this branch.
                    continue

                assert src_region_offset + transfer_len <= local_region.kv_block_len, (
                    "Computed source transfer region exceeds local KV block size."
                )
                assert dst_region_offset + transfer_len <= remote_region.kv_block_len, (
                    "Destination transfer region exceeds remote KV block size."
                )
                # Collapse one contiguous block group into a single larger
                # transfer descriptor when the per-block copy is identical.
                # In audit mode keep one descriptor per block so producer and
                # consumer can address the exact same byte range.
                can_coalesce = not kv_audit.enabled() and _can_coalesce_block_transfers(
                    local_region_block_len=local_region.block_len,
                    remote_region_block_len=remote_region.block_len,
                    src_region_offset=src_region_offset,
                    dst_region_offset=dst_region_offset,
                    transfer_len=transfer_len,
                )

                for group_local_block_id, group_remote_block_id in zip(
                    group_local_block_ids, group_remote_block_ids, strict=False
                ):
                    if can_coalesce:
                        src_ptrs.append(
                            local_region.base_addr
                            + group_local_block_id[0] * local_region.block_len
                            + src_region_offset
                        )
                        dst_ptrs.append(
                            remote_region.base_addr
                            + group_remote_block_id[0] * remote_region.block_len
                            + dst_region_offset
                        )
                        lengths.append(transfer_len * len(group_local_block_id))
                    else:
                        for local_block_id, remote_block_id in zip(
                            group_local_block_id, group_remote_block_id, strict=False
                        ):
                            src_ptrs.append(
                                local_region.base_addr
                                + local_block_id * local_region.block_len
                                + src_region_offset
                            )
                            dst_ptrs.append(
                                remote_region.base_addr
                                + remote_block_id * remote_region.block_len
                                + dst_region_offset
                            )
                            lengths.append(transfer_len)

            logger.debug(
                "Sending kv_caches for request %s (%d blocks) to %s",
                d_req_id,
                sum(len(group) for group in local_block_ids_by_group),
                remote_session,
            )

        return src_ptrs, dst_ptrs, lengths, err_reqs, err_msg

    def _bind_sender_thread_device(self) -> None:
        """ThreadPoolExecutor initializer — binds each pool thread to the
        correct CUDA device.  CUDA device selection is thread-local, so
        without this, NVLink transfers fail for TP ranks > 0."""
        current_platform.set_device(self.device_id)

    def _audit_hash_entry(self, entry: dict[str, Any], side: str):
        if not kv_audit.enabled():
            return None
        layer_name = entry.get("layer_name")
        if not isinstance(layer_name, str):
            return None
        cache = self.device_kv_caches.get(_unpack_wire_layer_name(layer_name))
        try:
            layer_idx = self.registered_layer_names.index(layer_name)
        except ValueError:
            return None
        with suppress(Exception):
            current_platform.set_device(self.device_id)
        return kv_audit.hash_kv_slice(
            cache,
            block_len=self.block_len_per_layer[layer_idx],
            kv_block_len=self.kv_block_len_per_layer[layer_idx],
            plane=int(entry["plane"]),
            block_id=int(entry[f"{side}_block_id"]),
            offset=int(entry[f"{side}_offset"]),
            length=int(entry["length"]),
        )

    def audit_before_model_forward(
        self, requests, batch_indices, computed_tokens
    ) -> None:
        """Log the decoder's imported-prefix metadata before the first forward.

        ``requests`` is the model runner's ``req_id -> Request`` mapping and
        ``batch_indices`` is ``req_id -> batch row``; ``computed_tokens`` is
        indexed by that row.  Do not index either mapping positionally.
        """
        if not kv_audit.enabled() or not self.is_kv_consumer:
            return
        try:
            items = list(batch_indices.items())
        except Exception as exc:
            kv_audit.record(
                "meta_forward_error",
                {
                    "stage": "batch_indices",
                    "error": repr(exc)[:300],
                    "requests_type": type(requests).__name__,
                    "batch_indices_type": type(batch_indices).__name__,
                },
            )
            return
        kv_audit.record(
            "meta_forward_call",
            {
                "request_count": len(items),
                "requests_type": type(requests).__name__,
                "batch_indices_type": type(batch_indices).__name__,
                "expected_count": len(self._audit_expected),
                "expected_keys": [str(k) for k in self._audit_expected][:10],
            },
        )
        for req_id, rank in items:
            try:
                req = (
                    requests.get(req_id)
                    if isinstance(requests, dict)
                    else requests[req_id]
                )
                value = computed_tokens[rank]
                actual = int(value.item()) if hasattr(value, "item") else int(value)
                expected = self._audit_expected.pop(req_id, None)
                if expected is None:
                    expected = self._audit_expected.pop(str(req_id), None)
                rec: dict[str, Any] = {
                    "req_id": str(req_id),
                    "rank": int(rank),
                    "computed_tokens": actual,
                    "req_type": type(req).__name__,
                }
                if expected is None:
                    # Later decode steps reuse the same request after the
                    # import metadata was already consumed.  Only report an
                    # unmatched request while some import is still pending.
                    if self._audit_expected:
                        rec["expected_keys"] = [str(k) for k in self._audit_expected][
                            :10
                        ]
                        kv_audit.record("meta_forward_unmatched", rec)
                    continue
                resume = expected.get("resume_tokens")
                resume_int = int(resume) if resume is not None else None
                rec.update(
                    {
                        "resume_tokens": resume_int,
                        "resume_match": (
                            resume_int is not None and actual == resume_int
                        ),
                        "local_block_ids": expected.get("local_block_ids"),
                        "step5_block_ids": expected.get("step5_block_ids"),
                        "transfer_id": expected.get("transfer_id"),
                        "remote_engine_id": expected.get("remote_engine_id"),
                        "remote_tp_size": expected.get("remote_tp_size"),
                        "local_tp_size": expected.get("local_tp_size"),
                        "split_pieces": expected.get("split_pieces"),
                    }
                )
                try:
                    current = getattr(req, "block_ids", None)
                    wanted = expected.get("local_block_ids") or []
                    rec["audit_role"] = "consumer"
                    rec["expected_block_lengths"] = [len(g) for g in wanted]
                    if current is not None:
                        rec["current_block_lengths"] = [len(g) for g in current]
                    table_ok = current is not None and len(current) >= len(wanted)
                    match_kinds: list[str] = []
                    if current is not None and table_ok:
                        for group_index, expected_group in enumerate(wanted):
                            exp = tuple(int(x) for x in expected_group)
                            got = tuple(int(x) for x in current[group_index])
                            size = len(exp)
                            if got[:size] == exp:
                                match_kinds.append("prefix")
                            elif got[-size:] == exp:
                                # Sliding-window groups are stored as the last
                                # blocks_per_sw entries of the request table.
                                match_kinds.append("suffix")
                            else:
                                match_kinds.append("mismatch")
                                table_ok = False
                    rec["block_match_kinds"] = match_kinds
                    rec["block_table_ok"] = bool(table_ok)
                    # Backward-compatible alias for older audit readers.
                    rec["block_prefix_ok"] = bool(table_ok)
                except Exception as exc:
                    rec["block_prefix_error"] = repr(exc)[:300]
                kv_audit.record("meta_forward", rec)
            except Exception as exc:
                kv_audit.record(
                    "meta_forward_error",
                    {
                        "stage": "request",
                        "req_id": str(req_id),
                        "error": repr(exc)[:300],
                    },
                )

    def _send_blocks(
        self,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
        audit_entries: list[dict[str, Any]] | None = None,
    ) -> int:
        if audit_entries:
            for entry in audit_entries:
                cache = self.device_kv_caches.get(
                    _unpack_wire_layer_name(str(entry.get("layer_name")))
                )
                if isinstance(cache, torch.Tensor):
                    entry.update(
                        {
                            "src_cache_shape": list(cache.shape),
                            "src_cache_stride": list(cache.stride()),
                            "src_cache_dtype": str(cache.dtype),
                            "src_cache_contiguous": bool(cache.is_contiguous()),
                        }
                    )
                else:
                    entry["src_cache_kind"] = type(cache).__name__
                hashed = self._audit_hash_entry(entry, "src")
                if hashed is not None:
                    entry["src_sha256"], entry["audit_bytes"] = hashed
                else:
                    entry["src_skip_reason"] = "unsupported_or_invalid_layout"
        start_time = time.perf_counter()
        ret_value = self.engine.batch_transfer_sync_write(
            remote_session, src_ptrs, dst_ptrs, lengths
        )
        duration = time.perf_counter() - start_time
        if ret_value == 0:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=sum(lengths),
                num_descs=len(src_ptrs),
            )
            logger.debug("Sending to %s done, took %s", remote_session, duration)
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                "Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)",
                remote_session,
                ret_value,
                duration,
                len(src_ptrs),
                sum(lengths),
            )
        return ret_value

    def _register_kv_caches_base(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in mooncake."""

        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)

        kv_data_ptrs: list[int] = []
        kv_data_lens: list[int] = []
        region_base_addresses: list[int] = []
        seen_storage_ptrs: set[int] = set()
        self.block_len_per_layer = []
        self.kv_block_len_per_layer = []
        self.registered_layer_names = []
        self.registered_layer_indices = []
        self.registered_group_indices = []

        for layer_name, cache_or_caches in kv_caches.items():
            layer_index = extract_layer_index(layer_name)
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            if isinstance(layer_spec, MambaSpec):
                conv, _ = cache_or_caches
                cache_list = [conv]
            else:
                # K and V are packed into one blocks-first tensor per layer,
                # so each layer registers as a single region.
                cache_list = [cache_or_caches]

            logger.debug(
                "registering layer %s with %d cache tensor(s)",
                layer_name,
                len(cache_list),
            )

            for cache in cache_list:
                self._log_debug_cache_registration(layer_name, cache)
                base_addr = cache.data_ptr()
                block_len = cache.stride(0) * cache.element_size()
                region_base_addresses.append(base_addr)

                if isinstance(layer_spec, MLAAttentionSpec):
                    kv_block_len = layer_spec.page_size_bytes
                elif self.transfer_topo.virtually_split_kv_in_blocks and not isinstance(
                    layer_spec, MambaSpec
                ):
                    kv_block_len = block_len // 2
                else:
                    kv_block_len = block_len
                self.block_len_per_layer.append(block_len)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(
                    self._layer_group_indices[layer_name]
                )
                storage = cache.untyped_storage()
                storage_addr = storage.data_ptr()
                if storage_addr not in seen_storage_ptrs:
                    seen_storage_ptrs.add(storage_addr)
                    kv_data_ptrs.append(storage_addr)
                    kv_data_lens.append(storage.nbytes())

        self.kv_caches_base_addr = region_base_addresses
        self.seen_base_addresses = kv_data_ptrs

        if not kv_data_ptrs:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")

        self.device_kv_caches = kv_caches
        logger.debug(
            "registered block_lens=%s kv_block_lens=%s",
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        )

        # No need to launch server for D node.
        if self.is_kv_consumer:
            return

        ready_event = threading.Event()
        asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event), self.sender_loop
        )
        ready_event.wait()  # Wait for listener ZMQ socket to be ready.

    def _mark_recv_done(self, pull_meta: PullReqMeta, reason: str) -> None:
        """Retire one consumer pull, including cancelled/failed receives."""
        if getattr(pull_meta, "cancel", False):
            # Cancel notifications are control messages.  The original
            # in-flight PullReqMeta (if any) owns the finished_recving edge.
            return
        if pull_meta.pull_tasks_count > 0:
            pull_meta.pull_tasks_count -= 1
        if pull_meta.pull_tasks_count > 0:
            return
        req_id = pull_meta.d_req_id
        if req_id not in self._active_recv_reqs:
            # Full local prefix hit: the request never entered
            # WAITING_FOR_REMOTE_KVS, so emitting finished_recving here would
            # trip the scheduler assertion.
            return
        if (
            reason == "ok"
            and req_id not in self._cancelled_recv_reqs
            and any(pull_meta.local_block_ids)
        ):
            pieces = self._split_head_pieces(
                self._tp_size.get(pull_meta.remote_engine_id)
            )
            if pieces > 1:
                with self._finished_recv_lock:
                    self._split_pending_merges[req_id] = (
                        [list(group) for group in pull_meta.local_block_ids],
                        pieces,
                    )
                return
        with self._finished_recv_lock:
            self.finished_recving_reqs.add(req_id)
        self._active_recv_reqs.discard(req_id)
        self._cancelled_recv_reqs.discard(req_id)
        logger.info(
            "Mooncake recv retired req=%s reason=%s active=%d",
            req_id,
            reason,
            len(self._active_recv_reqs),
        )

    def _record_recv_failure(self, pull_meta: PullReqMeta) -> None:
        """Record the consumer blocks of a failed pull for the scheduler."""
        block_ids: set[int] = set()
        for group in pull_meta.local_block_ids or []:
            for block_id in group or []:
                try:
                    block_ids.add(int(block_id))
                except (TypeError, ValueError):
                    continue
        if not block_ids:
            return
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)
        logger.error(
            "Marking %d consumer KV block(s) invalid after receive failure for req %s",
            len(block_ids),
            pull_meta.d_req_id,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear consumer blocks that failed to load.

        vLLM's worker mixin copies this set into
        ``KVConnectorOutput.invalid_block_ids`` after every step.  With
        ``kv_load_failure_policy=fail`` the scheduler then fails the affected
        requests instead of decoding from partially transferred KV.
        """
        with self._invalid_block_ids_lock:
            block_ids = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return block_ids

    async def fetch_finished_recving_reqs(self) -> set[ReqId]:
        with self._finished_recv_lock:
            finished_recving_reqs = self.finished_recving_reqs
            self.finished_recving_reqs = set()
        return finished_recving_reqs

    async def fetch_finished_sending_reqs(self) -> set[ReqId]:
        finished_sending_reqs = self.finished_sending_reqs
        self.finished_sending_reqs = set()

        # Handle timeout to avoid stranding blocks on remote.
        now = time.perf_counter()

        expired_transfer_id = []
        for transfer_id, send_meta in self.reqs_need_send.items():
            if (
                send_meta.p_req_id
                and send_meta.expire_time < now
                and send_meta.sending == 0
            ):
                logger.warning(
                    "Request %s timed out after %d seconds without "
                    "being sent. Freeing its blocks on the producer side.",
                    send_meta.p_req_id,
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                )
                self.xfer_stats.record_kv_expired_req()
                finished_sending_reqs.add(send_meta.p_req_id)
                expired_transfer_id.append(transfer_id)

        for transfer_id in expired_transfer_id:
            del self.reqs_need_send[transfer_id]

        return finished_sending_reqs

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """
        Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        send_fut = None
        if not self.is_kv_producer:
            # Restore split-head pages before exposing the request as
            # received.  This runs on the runner thread, not the asyncio
            # receiver, so CUDA stream ordering is valid.
            self._finish_split_merges()
            # Read the completed set directly instead of hopping through the
            # receiver loop.  On a decode engine this call lands between a
            # CUDA-graph replay and the eager `hidden_states[logits_indices]`
            # gather; the old `.result()` blocked the runner there and turned
            # a pending graph into Memory violation(0x4).
            with self._finished_recv_lock:
                finished_recving_reqs = self.finished_recving_reqs
                self.finished_recving_reqs = set()
                failed_recving_reqs = self._failed_recving_reqs
                self._failed_recving_reqs = set()
        else:
            finished_recving_reqs = set()
            failed_recving_reqs = set()

        if not self.is_kv_consumer:
            send_fut = asyncio.run_coroutine_threadsafe(
                self.fetch_finished_sending_reqs(), self.sender_loop
            )

        finished_sending_reqs = send_fut.result() if send_fut else set()

        if finished_sending_reqs or finished_recving_reqs:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving",
                self.tp_rank,
                len(finished_sending_reqs),
                len(finished_recving_reqs),
            )

        return KVConnectorTransferResults(
            finished_sending=finished_sending_reqs,
            finished_recving=finished_recving_reqs | failed_recving_reqs,
            failed_recving=failed_recving_reqs,
        )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return transfer stats collected since the last call, or None
        if nothing has been recorded in this interval."""
        if self.xfer_stats.is_empty():
            return None
        return self.xfer_stats.clone_and_reset()

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        req_ids = set(pull_metas)
        pending = dict(pull_metas)
        metadata = MooncakeXferMetadata(
            remote_hostname=self.hostname,
            remote_port=self.rpc_port,
            remote_tp_size=self.tp_size,
            remote_tp_rank=self.tp_rank,
            req_blocks={
                req_id: (
                    pull_meta.transfer_id,
                    [] if pull_meta.cancel else pull_meta.local_block_ids,
                )
                for req_id, pull_meta in pull_metas.items()
            },
            kv_caches_base_addr=self.kv_caches_base_addr,
            block_lens=self.block_len_per_layer,
            kv_block_lens=self.kv_block_len_per_layer,
            registered_layer_names=self.registered_layer_names,
            registered_layer_indices=self.registered_layer_indices,
            registered_group_indices=self.registered_group_indices,
            req_resume_tokens={
                req_id: req.step5_resume_tokens
                for req_id, req in pull_metas.items()
                if req.step5_resume_tokens is not None and req.local_block_ids
            },
            step5_block_size=self.block_size,
            raw_tail_slot_regions=self._raw_tail_slot_regions,
            req_raw_tail_slots={
                req_id: (
                    pull_meta.raw_tail_local_slot,
                    -1
                    if pull_meta.raw_tail_slot is None
                    else int(pull_meta.raw_tail_slot),
                )
                for req_id, pull_meta in pull_metas.items()
                if not pull_meta.cancel
            },
        )

        encoded_data = self._encoder.encode(metadata)
        logger.debug(
            "Size of encoded MooncakeXferMetadata: %d bytes", len(encoded_data)
        )
        logger.debug(
            "Sending kv transfer request for %s on path: %s", req_ids, worker_addr
        )

        # Send query for the request.
        try:
            with make_zmq_socket(
                self.async_zmq_ctx, worker_addr, zmq.DEALER, bind=False, linger=0
            ) as sock:
                # A disconnected decoder must not hold a receive task for the
                # multi-hour abort window.  Normal prefills are covered by the
                # connector timeout; the cancel path retires the request well
                # before this.
                sock.setsockopt(
                    zmq.RCVTIMEO,
                    max(
                        60,
                        step5_envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
                    )
                    * 1000,
                )
                await sock.send(encoded_data)
                while True:
                    ret_msg = await sock.recv()
                    response = self._xfer_resp_decoder.decode(ret_msg)
                    if response.status == MooncakeXferResponseStatus.ERROR:
                        logger.error(
                            "Error happens during transferring kvcache for %s: %s",
                            req_ids,
                            response.err_msg,
                        )
                        break
                    self.process_pulling_result(response, pending)
                    if response.status == MooncakeXferResponseStatus.FINISH:
                        break
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
            return
        except Exception as e:
            logger.error("MooncakeXferMetadata transfer failed for %s: %s", req_ids, e)

        if pending:
            self.xfer_stats.record_failed_recv()
            for pull_meta in pending.values():
                self._complete_pull_task(pull_meta, failed=True)

    def process_pulling_result(self, response, pending):
        self._audit_verify_response(response)
        for req_id in response.err_reqs or ():
            if (pull_meta := pending.pop(req_id, None)) is not None:
                self.xfer_stats.record_failed_recv()
                self._complete_pull_task(pull_meta, failed=True)
        for req_id in getattr(response, "cancelled_reqs", None) or ():
            if (pull_meta := pending.pop(req_id, None)) is not None:
                self._complete_pull_task(pull_meta, cancelled=True)
        for req_id in response.ok_reqs or ():
            if (pull_meta := pending.pop(req_id, None)) is not None:
                self._complete_pull_task(pull_meta, failed=False)
        if response.err_reqs:
            logger.error(
                "pulling kv_caches for %s failed: %s",
                response.err_reqs,
                response.err_msg,
            )

    def _audit_verify_response(self, response) -> None:
        """Compare the producer's src hashes with the consumer's dst bytes."""
        entries = getattr(response, "audit", None)
        if not entries or not kv_audit.enabled() or not self.is_kv_consumer:
            return
        mismatches = 0
        for entry in entries:
            src = entry.get("src_sha256")
            if not src:
                continue
            key = (
                entry.get("transfer_id"),
                entry.get("layer_name"),
                int(entry.get("dst_block_id", -1)),
                int(entry.get("dst_offset", 0)),
                int(entry.get("length", 0)),
                int(entry.get("plane", 0)),
                int(self.tp_rank),
                int(self.dp_rank),
                int(self.pp_rank),
            )
            hashed = self._audit_hash_entry(entry, "dst")
            if hashed is None:
                continue
            dst, _ = hashed
            if dst != src:
                mismatches += 1
                kv_audit.record(
                    "kv_mismatch",
                    {
                        "key": list(key),
                        "src_sha256": src,
                        "dst_sha256": dst,
                        "strict": kv_audit.strict(),
                    },
                )
        if mismatches:
            logger.error(
                "KV audit: %d/%d received slices do not match the producer",
                mismatches,
                len(entries),
            )

    def _complete_pull_task(
        self, pull_meta: PullReqMeta, *, failed: bool = False, cancelled: bool = False
    ) -> None:
        # All fan-out tasks must drain before scheduling can release these pages.
        pull_meta.pull_failed |= failed
        pull_meta.pull_tasks_count -= 1
        if pull_meta.pull_tasks_count or not any(pull_meta.local_block_ids):
            return
        with self._finished_recv_lock:
            if cancelled:
                # The scheduler already aborted this request: retire it so it
                # stops waiting, but never treat the data as promotable KV.
                self._cancelled_recv_reqs.add(pull_meta.d_req_id)
                self._active_recv_reqs.discard(pull_meta.d_req_id)
                self.finished_recving_reqs.add(pull_meta.d_req_id)
            elif pull_meta.pull_failed:
                self._failed_recving_reqs.add(pull_meta.d_req_id)
            else:
                self._complete_successful_pull(pull_meta)

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        url = remote_bootstrap_addr + "/query"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                response.raise_for_status()
                data: dict = response.json()
                for _, dp_entry in data.items():
                    remote_engine_id = dp_entry["engine_id"]
                    self._remote_agents[remote_engine_id] = {
                        int(tp_rank): {
                            int(pp_rank): worker_addr
                            for pp_rank, worker_addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    self._tp_size[remote_engine_id] = len(dp_entry["worker_addr"])
        except Exception as e:
            logger.error(
                "Failed to connect to bootstrap server %s: %s",
                remote_bootstrap_addr,
                e,
            )

        # Always notify others regardless of connection success or failure.
        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def receive_kv(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
            self._tp_size[remote_engine_id]
        )
        worker_addrs: list[str] = []
        selected_remote_pp: dict[int, list[int]] = {}
        for remote_tp_rank in remote_tp_ranks:
            pp_to_addr = self._remote_agents[remote_engine_id][remote_tp_rank]
            if self.pp_size == len(pp_to_addr) and self.pp_rank in pp_to_addr:
                pp_ranks = [self.pp_rank]
            else:
                pp_ranks = sorted(pp_to_addr)
            selected_remote_pp[remote_tp_rank] = pp_ranks
            worker_addrs.extend(pp_to_addr[pp_rank] for pp_rank in pp_ranks)

        count = len(worker_addrs)
        logger.debug(
            "Receiving Mooncake KV for engine %s from producer TP ranks %s "
            "and PP ranks %s",
            remote_engine_id,
            remote_tp_ranks,
            selected_remote_pp,
        )
        for pull_meta in pull_metas.values():
            pull_meta.pull_tasks_count = count or 1
            if not count:
                self._complete_pull_task(pull_meta, failed=True)
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas)
            )

    async def handle_new_engine_id(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        if remote_bootstrap_addr not in self._pending_bootstrap_queries:
            self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
            await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
        else:
            await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()

        if remote_engine_id not in self._remote_agents:
            logger.error(
                "Failed to find remote engine_id %s from bootstrap server %s",
                remote_engine_id,
                remote_bootstrap_addr,
            )
            for pull_meta in pull_metas.values():
                pull_meta.pull_tasks_count = 1
                self._complete_pull_task(pull_meta, failed=True)
            return

        self.receive_kv(remote_engine_id, pull_metas)

    async def _start_load_kv(
        self, reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]]
    ):
        for remote_engine_id, pull_metas in reqs_to_recv.items():
            if remote_engine_id not in self._remote_agents:
                asyncio.create_task(
                    self.handle_new_engine_id(remote_engine_id, pull_metas)
                )
            else:
                self.receive_kv(remote_engine_id, pull_metas)

    def _on_scheduler_publish(
        self,
        transfer_id: str,
        p_req_id: str,
        block_ids: list[list[int]],
        *,
        cancel: bool = False,
    ) -> None:
        """Handle a scheduler publish from the local bootstrap server.

        Runs in the bootstrap server's thread; hop onto the sender loop so the
        ``reqs_need_send`` state stays owned by one thread.
        """
        sender_loop = getattr(self, "sender_loop", None)
        if sender_loop is None:
            return
        asyncio.run_coroutine_threadsafe(
            self._mark_send_ready(transfer_id, p_req_id, block_ids, cancel=cancel),
            sender_loop,
        )

    async def _set_send_ready(self, send_meta: SendBlockMeta) -> None:
        """Mark a send ready only after its producer fence is complete."""
        if send_meta.ready.is_set():
            return
        fence_event = send_meta.fence_event
        if fence_event is not None:
            # Event.synchronize() is device-bound; use the sender pool, whose
            # threads are initialized with the worker's CUDA device.  The
            # sender loop keeps running while this executor thread waits.
            try:
                await self.sender_loop.run_in_executor(
                    self._sender_executor, fence_event.synchronize
                )
            except Exception:
                logger.exception(
                    "Failed to wait for the producer fence of transfer %s",
                    send_meta.transfer_id,
                )
                return
        if not send_meta.ready.is_set():
            send_meta.ready.set()

    async def _mark_send_ready(
        self,
        transfer_id: str,
        p_req_id: str,
        block_ids: list[list[int]],
        *,
        cancel: bool = False,
    ) -> None:
        if cancel or transfer_id in self._cancelled_transfers:
            self._cancelled_transfers.add(transfer_id)
            send_meta = self.reqs_need_send.pop(transfer_id, None)
            if send_meta is not None:
                send_meta.cancelled.set()
            logger.info(
                "Cancelled transfer %s from publish (req %s)",
                transfer_id,
                send_meta.p_req_id if send_meta is not None else p_req_id,
            )
            return
        fence_event = self._last_step_event
        send_meta = self.reqs_need_send.get(transfer_id)
        if send_meta is None:
            send_meta = SendBlockMeta(
                p_req_id=p_req_id,
                transfer_id=transfer_id,
                local_block_ids=block_ids,
                ready=asyncio.Event(),
                fence_event=fence_event,
            )
            self.reqs_need_send[transfer_id] = send_meta
        else:
            send_meta.p_req_id = p_req_id
            send_meta.local_block_ids = block_ids
            if send_meta.fence_event is None:
                send_meta.fence_event = fence_event
        send_meta.expire_time = (
            time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        )
        # The block table is now known.  Do not wake the sender until the
        # producer stream has reached the fence recorded at the end of the
        # prefill step; otherwise Mooncake could read KV that is not visible.
        await self._set_send_ready(send_meta)
        logger.debug(
            "Direct send publish applied: transfer_id=%s p_req_id=%s blocks=%d",
            transfer_id,
            p_req_id,
            sum(len(group) for group in block_ids),
        )

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata):
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if block_ids:
                # Already gone through request_finished()
                send_meta = self.reqs_need_send.get(transfer_id)
                if send_meta is None:
                    # The direct publish path may already have sent and
                    # retired this transfer before the metadata arrived.
                    continue
                send_meta.p_req_id = p_req_id
                send_meta.local_block_ids = block_ids
                send_meta.expire_time = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                if send_meta.fence_event is None:
                    send_meta.fence_event = self._last_step_event
                # Do not set ready inline: the producer stream may still be
                # writing KV.  Each send wakes independently once its fence
                # event completes.
                asyncio.create_task(self._set_send_ready(send_meta))
            else:
                # From update_state_after_alloc(),
                # but not reach request_finished() yet
                # This may be already created by send_kv_to_decode()
                # when D is sending MooncakeXferMetadata.
                if transfer_id not in self.reqs_need_send:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
        for transfer_id in metadata.reqs_not_processed:
            self._cancelled_transfers.add(transfer_id)
            if len(self._cancelled_transfers) > 4096:
                # Transfer ids are unique; this only guards an unbounded set
                # in a long-lived server.
                self._cancelled_transfers.clear()
                self._cancelled_transfers.add(transfer_id)
            send_meta = self.reqs_need_send.pop(transfer_id, None)
            if send_meta is not None:
                # Wake any send_kv_to_decode() waiting on this transfer.
                # The producer request is already being finished here, so do
                # not emit finished_sending for a potentially freed req id.
                send_meta.cancelled.set()
                logger.info(
                    "Mooncake producer cancelled transfer %s (req %s)",
                    transfer_id,
                    send_meta.p_req_id,
                )

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        if not self.is_kv_producer and metadata.reqs_to_recv:
            enable_csa_tracking()
            asyncio.run_coroutine_threadsafe(
                self._start_load_kv(metadata.reqs_to_recv), self.receiver_loop
            )

        if not self.is_kv_consumer and (
            metadata.reqs_to_send or metadata.reqs_not_processed
        ):
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def _producer_cache_is_replicated(self) -> bool:
        return self.transfer_topo.local_replicates_kv_cache

    def _get_transfer_regions(
        self,
        base_addrs: list[int],
        block_lens: list[int],
        kv_block_lens: list[int],
        layer_names: list[str],
        layer_indices: list[int],
        group_indices: list[int] | None = None,
    ) -> list[TransferRegion]:
        if not group_indices:
            group_indices = [
                self._layer_group_indices.get(layer_name, 0)
                for layer_name in layer_names
            ]
        split_kv_regions = None
        if self.transfer_topo.virtually_split_kv_in_blocks:
            split_kv_regions = [
                not isinstance(
                    self._layer_specs[layer_name],
                    (MambaSpec, MLAAttentionSpec),
                )
                for layer_name in layer_names
            ]
        return _expand_transfer_regions(
            base_addrs=base_addrs,
            block_lens=block_lens,
            kv_block_lens=kv_block_lens,
            layer_names=layer_names,
            layer_indices=layer_indices,
            is_kv_layout_blocks_first=self.transfer_topo.virtually_split_kv_in_blocks,
            group_indices=group_indices,
            split_kv_regions=split_kv_regions,
        )

    def _get_sender_transfer_plan(
        self,
        local_kv_block_len: int,
        remote_kv_block_len: int,
        remote_tp_rank: int,
        remote_tp_size: int,
    ) -> tuple[bool, int, int, int]:
        return _compute_sender_transfer_plan(
            local_tp_rank=self.tp_rank,
            local_tp_size=self.tp_size,
            remote_tp_rank=remote_tp_rank,
            remote_tp_size=remote_tp_size,
            local_kv_block_len=local_kv_block_len,
            remote_kv_block_len=remote_kv_block_len,
            producer_cache_replicated=self._producer_cache_is_replicated(),
        )

    def _log_debug_cache_registration(
        self, layer_name: str, cache: torch.Tensor
    ) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "Mooncake register view layer=%s shape=%s stride=%s "
            "storage_offset=%d contiguous=%s dense=%s data_ptr=%d",
            layer_name,
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.storage_offset(),
            cache.is_contiguous(),
            _get_tensor_dense_flag(cache),
            cache.data_ptr(),
        )

    def _sync_block_size_with_kernel(self) -> None:
        # The summary sidecar advertises MultipleOf(256) even though it is not
        # a real paged attention backend.  Including it in the common-kernel
        # block-size search makes Mooncake reject Step5's 64-token blocks.
        backends = get_current_attn_backends(self.vllm_config)
        if not is_step5_backends(backends):
            return self._sync_block_size_with_kernel_base()

        backends = [
            backend
            for backend in backends
            if not str(backend.get_name()).startswith("STEP5_SPARSE_SUMMARY")
        ]
        kernel_block_size = select_common_block_size(self.block_size, backends)
        if self.block_size != kernel_block_size:
            # The summary sidecar is indexed by scheduler block ids.  Letting
            # Mooncake switch to smaller kernel blocks would make those ids
            # address a fraction of a summary page.
            raise NotImplementedError(
                "Step5 summary sidecar requires the logical KV block size to "
                "match the kernel block size; got logical="
                f"{self.block_size}, kernel={kernel_block_size}."
            )

    def _split_head_pieces(self, remote_tp_size: int | None) -> int:
        """How many producer pages make one consumer page (D_TP < P_TP)."""
        if not remote_tp_size:
            return 1
        total = int(self.model_config.get_total_num_kv_heads())
        local_range = kv_head_range(total, self.tp_size, self.tp_rank)
        remote_range = kv_head_range(total, int(remote_tp_size), 0)
        if local_range is None or remote_range is None:
            return 1
        local_heads = local_range[1] - local_range[0]
        remote_heads = remote_range[1] - remote_range[0]
        if remote_heads <= 0 or local_heads <= remote_heads:
            return 1
        if local_heads % remote_heads:
            return 1
        return local_heads // remote_heads

    def _finish_split_merges(self) -> None:
        """Restore token-major KV pages before exposing them to attention."""
        from .split_kv_merge import merge_split_kv_pages

        with self._finished_recv_lock:
            done = [
                req_id
                for req_id, event in self._split_merge_events.items()
                if event.query()
            ]
            for req_id in done:
                del self._split_merge_events[req_id]
                self._split_merge_launched.discard(req_id)
                self._split_pending_merges.pop(req_id, None)
                self._active_recv_reqs.discard(req_id)
                self._cancelled_recv_reqs.discard(req_id)
                if req_id in self._split_merge_failed:
                    self._split_merge_failed.remove(req_id)
                    self._failed_recving_reqs.add(req_id)
                else:
                    self.finished_recving_reqs.add(req_id)
            pending = [
                (req_id, blocks, pieces)
                for req_id, (blocks, pieces) in self._split_pending_merges.items()
                if req_id not in self._split_merge_launched
                and req_id not in self._split_merge_events
            ]

        for req_id, blocks, pieces in pending:
            try:
                converted = self._logical_to_kernel_block_ids(
                    [list(group) for group in blocks]
                )
                for layer_name, cache in self.device_kv_caches.items():
                    if ".mtp_block." in layer_name and step5_local_mtp_enabled(
                        self.vllm_config
                    ):
                        continue
                    if not isinstance(cache, torch.Tensor):
                        continue
                    if cache.ndim == 4:
                        page_view, head_major = packed_kv_pages(cache)
                        if head_major:
                            # The sender writes straight into the destination head span.
                            continue
                        planes = (page_view,)
                    elif cache.ndim == 5 and cache.shape[0] == 2:
                        planes = cache.unbind(0)
                    else:
                        continue
                    group = self._layer_group_indices.get(layer_name)
                    if group is None or group >= len(converted):
                        continue
                    ids = sorted(
                        {int(block) for block in converted[group] if int(block) > 0}
                    )
                    if not ids:
                        continue
                    block_ids = torch.tensor(
                        ids, dtype=torch.int64, device=cache.device
                    )
                    for view in planes:
                        merge_split_kv_pages(view, block_ids, pieces)
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
                with self._finished_recv_lock:
                    self._split_merge_events[req_id] = event
                    self._split_merge_launched.add(req_id)
            except Exception as exc:
                logger.error("Mooncake split-head merge failed for %s: %s", req_id, exc)
                # Previous layers may still be writing these pages.
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
                with self._finished_recv_lock:
                    self._split_merge_events[req_id] = event
                    self._split_merge_failed.add(req_id)

    def _complete_successful_pull(self, pull_meta: PullReqMeta) -> None:
        pieces = self._split_head_pieces(self._tp_size.get(pull_meta.remote_engine_id))
        if pieces <= 1:
            self.finished_recving_reqs.add(pull_meta.d_req_id)
            return
        blocks = pull_meta.local_block_ids
        if pull_meta.step5_resume_tokens is not None:
            prefix = cdiv(pull_meta.step5_resume_tokens, self.block_size)
            blocks = [group[:prefix] for group in blocks]
        self._split_pending_merges[pull_meta.d_req_id] = (
            [list(group) for group in blocks],
            pieces,
        )

    def _get_region_transfer_plan(
        self,
        local_region,
        remote_region,
        remote_tp_rank: int,
        remote_tp_size: int,
    ):
        """Return (should_transfer, src_offset, dst_offset, length).

        The upstream plan assumes ``local_region_len == remote_len * tp_ratio``.
        That is only true when both sides shard the same KV heads.  Step5 uses
        GQA with a small number of KV heads, so a side with more TP ranks
        replicates the KV heads instead.  Compute the intersection of the two
        head ranges and transfer only that slice.
        """
        plan = plan_region_transfer(
            total_num_kv_heads=getattr(
                self.transfer_topo,
                "total_num_kv_heads",
                0,
            ),
            local_tp_size=self.tp_size,
            local_tp_rank=self.tp_rank,
            remote_tp_size=remote_tp_size,
            remote_tp_rank=remote_tp_rank,
            local_kv_block_len=local_region.kv_block_len,
            remote_kv_block_len=remote_region.kv_block_len,
            summary=str(local_region.layer_name).endswith(SUMMARY_LAYER_SUFFIX),
            head_major=str(local_region.layer_name).endswith(_PACKED_HEAD_SUFFIX),
        )
        if plan is None:
            return self._get_sender_transfer_plan(
                local_kv_block_len=local_region.kv_block_len,
                remote_kv_block_len=remote_region.kv_block_len,
                remote_tp_rank=remote_tp_rank,
                remote_tp_size=remote_tp_size,
            )
        return plan

    async def _build_transfer_params(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        list[dict[str, Any]],
        list[ReqId],
        str | None,
    ]:
        if not is_step5_backends(self.attn_backends):
            (
                src,
                dst,
                base_lengths,
                errors,
                message,
            ) = await self._build_transfer_params_base(
                ready_reqs, agent_meta, local_regions, remote_regions
            )
            return src, dst, base_lengths, [], errors, message

        src_ptrs: list[int] = []
        dst_ptrs: list[int] = []
        lengths: list[int] = []
        audit_entries: list[dict[str, Any]] = []
        err_reqs: list[str] = []
        err_msg: str | None = None
        remote_session = f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"

        for d_req_id, send_meta in ready_reqs:
            _, remote_block_ids_per_group = agent_meta.req_blocks[d_req_id]
            if not remote_block_ids_per_group or all(
                len(group) == 0 for group in remote_block_ids_per_group
            ):
                continue

            transfer = self.vllm_config.kv_transfer_config
            paged_tail = transfer.kv_connector_extra_config.get(
                "step5_dsa_paged_tail", False
            )
            resume = agent_meta.req_resume_tokens.get(d_req_id)
            if paged_tail and (
                not resume
                or agent_meta.step5_block_size != self.block_size
                or self._physical_blocks_per_logical_kv_block != 1
            ):
                err_reqs.append(d_req_id)
                err_msg = (
                    "Step5 handoff requires a committed prefix and equal logical blocks"
                )
                continue
            local_block_ids_by_group = self._logical_to_kernel_block_ids(
                list(send_meta.local_block_ids)
            )
            remote_block_ids_by_group = self._logical_to_kernel_block_ids(
                list(remote_block_ids_per_group)
            )

            start = len(src_ptrs)
            audit_start = len(audit_entries)
            request_error = False
            for local_region, remote_region in zip(
                local_regions, remote_regions, strict=False
            ):
                local_group_index = int(local_region.group_index)
                remote_group_index = int(remote_region.group_index)
                if local_group_index >= len(
                    local_block_ids_by_group
                ) or remote_group_index >= len(remote_block_ids_by_group):
                    logger.error(
                        "req %s: transfer region group index out of range: "
                        "local=%d/%d remote=%d/%d",
                        d_req_id,
                        local_group_index,
                        len(local_block_ids_by_group),
                        remote_group_index,
                        len(remote_block_ids_by_group),
                    )
                    request_error = True
                    if err_msg is None:
                        err_msg = "KV group index out of range"
                    break

                local_block_ids = local_block_ids_by_group[local_group_index]
                remote_block_ids = remote_block_ids_by_group[remote_group_index]
                n_local = len(local_block_ids)
                n_remote = len(remote_block_ids)
                if paged_tail:
                    try:
                        local_block_ids, remote_block_ids = pair_prefix_blocks(
                            local_block_ids,
                            remote_block_ids,
                            cdiv(resume, self.block_size),
                        )
                    except ValueError as exc:
                        request_error = True
                        err_msg = str(exc)
                        break
                elif n_local < n_remote:
                    logger.error(
                        "req %s: local blocks(%d) < remote blocks(%d) for "
                        "layer %s (local_group=%d remote_group=%d)",
                        d_req_id,
                        n_local,
                        n_remote,
                        local_region.layer_name,
                        local_group_index,
                        remote_group_index,
                    )
                    request_error = True
                    if err_msg is None:
                        err_msg = "P num blocks less than D"
                    break
                if not paged_tail and n_local > n_remote:
                    # Partial prefix cache hit: read only uncomputed blocks.
                    local_block_ids = (
                        local_block_ids[-n_remote:] if n_remote > 0 else []
                    )
                if not local_block_ids:
                    continue

                group_local_block_ids, group_remote_block_ids = (
                    group_concurrent_contiguous(local_block_ids, remote_block_ids)
                )
                (
                    should_transfer,
                    src_region_offset,
                    dst_region_offset,
                    transfer_len,
                ) = self._get_region_transfer_plan(
                    local_region,
                    remote_region,
                    agent_meta.remote_tp_rank,
                    agent_meta.remote_tp_size,
                )
                if not should_transfer:
                    continue

                assert src_region_offset + transfer_len <= local_region.kv_block_len, (
                    "Computed source transfer region exceeds local KV block size."
                )
                assert dst_region_offset + transfer_len <= remote_region.kv_block_len, (
                    "Destination transfer region exceeds remote KV block size."
                )
                can_coalesce = not kv_audit.enabled() and _can_coalesce_block_transfers(
                    local_region_block_len=local_region.block_len,
                    remote_region_block_len=remote_region.block_len,
                    src_region_offset=src_region_offset,
                    dst_region_offset=dst_region_offset,
                    transfer_len=transfer_len,
                )
                for group_local_block_id, group_remote_block_id in zip(
                    group_local_block_ids, group_remote_block_ids, strict=False
                ):
                    if can_coalesce:
                        src_ptrs.append(
                            local_region.base_addr
                            + group_local_block_id[0] * local_region.block_len
                            + src_region_offset
                        )
                        dst_ptrs.append(
                            remote_region.base_addr
                            + group_remote_block_id[0] * remote_region.block_len
                            + dst_region_offset
                        )
                        lengths.append(transfer_len * len(group_local_block_id))
                    else:
                        for local_block_id, remote_block_id in zip(
                            group_local_block_id, group_remote_block_id, strict=False
                        ):
                            src_ptrs.append(
                                local_region.base_addr
                                + local_block_id * local_region.block_len
                                + src_region_offset
                            )
                            dst_ptrs.append(
                                remote_region.base_addr
                                + remote_block_id * remote_region.block_len
                                + dst_region_offset
                            )
                            lengths.append(transfer_len)
                            if kv_audit.enabled():
                                audit_entries.append(
                                    {
                                        "transfer_id": send_meta.transfer_id,
                                        "d_req_id": d_req_id,
                                        "src_tp_rank": int(self.tp_rank),
                                        "src_pp_rank": int(self.pp_rank),
                                        "src_dp_rank": int(self.dp_rank),
                                        "src_pid": os.getpid(),
                                        "layer_name": local_region.layer_name,
                                        "layer_index": int(local_region.layer_index),
                                        "group_index": int(local_group_index),
                                        "remote_group_index": int(remote_group_index),
                                        "group_spec": self.kv_cache_config.kv_cache_groups[
                                            local_group_index
                                        ].manager_cls.__name__,
                                        "block_len": int(local_region.block_len),
                                        "kv_block_len": int(local_region.kv_block_len),
                                        "plane": int(local_region.plane),
                                        "src_block_id": int(local_block_id),
                                        "src_offset": int(src_region_offset),
                                        "dst_block_id": int(remote_block_id),
                                        "dst_offset": int(dst_region_offset),
                                        "length": int(transfer_len),
                                    }
                                )

            if request_error:
                del src_ptrs[start:]
                del dst_ptrs[start:]
                del lengths[start:]
                del audit_entries[audit_start:]
                err_reqs.append(d_req_id)
                continue

            if paged_tail:
                try:
                    self._append_raw_tail_transfers(
                        agent_meta,
                        d_req_id,
                        src_ptrs,
                        dst_ptrs,
                        lengths,
                    )
                except ValueError as exc:
                    logger.error("req %s: %s", d_req_id, exc)
                    del src_ptrs[start:]
                    del dst_ptrs[start:]
                    del lengths[start:]
                    del audit_entries[audit_start:]
                    err_reqs.append(d_req_id)
                    if err_msg is None:
                        err_msg = str(exc)
                    continue

            logger.debug(
                "Sending kv_caches for request %s to %s (local_groups=%d, "
                "remote_groups=%d)",
                d_req_id,
                remote_session,
                len(local_block_ids_by_group),
                len(remote_block_ids_by_group),
            )

        return src_ptrs, dst_ptrs, lengths, audit_entries, err_reqs, err_msg

    def _append_raw_tail_transfers(
        self,
        agent_meta: MooncakeXferMetadata,
        d_req_id: ReqId,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
    ) -> None:
        """Append the request's open CSA region to the producer write.

        The consumer advertises its request-slot slabs in the same metadata as
        the KV destinations. Slot ids are request-scoped, so they bypass the
        page manifest and are paired by owner layer, exactly like NIXL's
        request-slot pools.
        """
        if not self._raw_tail_pools:
            return
        slots = agent_meta.req_raw_tail_slots.get(d_req_id)
        if slots is None:
            return
        d_slot, p_slot = (int(slot) for slot in slots)
        if d_slot < 0 or p_slot < 0:
            # The consumer replays the open region instead of importing it.
            return
        remote_by_layer: dict[str, tuple[int, int, int]] = {}
        for layer, base, remote_slots, page_bytes in agent_meta.raw_tail_slot_regions:
            if layer in remote_by_layer:
                raise ValueError(f"duplicate raw-tail destination for layer {layer}")
            remote_by_layer[str(layer)] = (
                int(base),
                int(remote_slots),
                int(page_bytes),
            )
        for layer, base, local_slots, page_bytes in self._raw_tail_pools:
            remote = remote_by_layer.get(layer)
            if remote is None:
                continue
            remote_base, remote_slots, remote_page_bytes = remote
            if remote_page_bytes != page_bytes:
                raise ValueError(
                    "Step5 raw-tail pool layout differs across peers: "
                    f"layer={layer}, local={page_bytes}, "
                    f"remote={remote_page_bytes}"
                )
            if p_slot >= local_slots or d_slot >= remote_slots:
                raise ValueError("Step5 raw-tail slot id exceeds its pool")
            src_ptrs.append(int(base) + p_slot * int(page_bytes))
            dst_ptrs.append(remote_base + d_slot * remote_page_bytes)
            lengths.append(int(page_bytes))

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        if not is_step5_backends(self.attn_backends):
            return self._register_kv_caches_base(kv_caches)

        # With a consumer-local Step5 drafter, the MTP block KV is private to
        # D.  It must not be registered or transferred: P runs without MTP and
        # has no matching MTP regions, and D rebuilds the draft tail locally.
        local_mtp = bool(
            self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                "step5_local_mtp", False
            )
        )

        logger.info(
            "Registering Step5 split-KV caches with Mooncake (use_mla=%s, local_mtp=%s).",
            self.use_mla,
            local_mtp,
        )

        kv_data_ptrs: list[int] = []
        kv_data_lens: list[int] = []
        region_base_addresses: list[int] = []
        seen_storage_ptrs: set[int] = set()
        self.block_len_per_layer = []
        self.kv_block_len_per_layer = []
        self.registered_layer_names = []
        self.registered_layer_indices = []
        self.registered_group_indices = []

        num_blocks = int(self.kv_cache_config.num_blocks)

        def register_segments(
            layer_name: str,
            layer_index: int,
            group_index: int,
            cache: torch.Tensor,
            layer_spec: Any,
            *,
            block_dim: int | None,
        ) -> None:
            log_cache = getattr(self, "_log_debug_cache_registration", None)
            if log_cache is not None:
                log_cache(layer_name, cache)
            packed = (
                cache.ndim == 4
                and not self.use_mla
                and not isinstance(layer_spec, MambaSpec)
            )
            if packed:
                view, head_major = packed_kv_pages(cache)
                if view.shape[0] != num_blocks:
                    raise ValueError(
                        "Step5 packed KV requires one row per manager block"
                    )
                suffix = _PACKED_HEAD_SUFFIX if head_major else _PACKED_TOKEN_SUFFIX
                layer_name += suffix
                segments = [(cache.data_ptr(), cache.stride(0) * cache.element_size())]
                packed_payload_bytes = view[0].numel() * cache.element_size()
            else:
                segments = split_cache_segments(cache, num_blocks, block_dim=block_dim)
            for base_addr, segment_block_bytes in segments:
                if packed:
                    kv_block_len = packed_payload_bytes
                elif isinstance(layer_spec, MLAAttentionSpec):
                    kv_block_len = int(layer_spec.page_size_bytes)
                elif self.transfer_topo.virtually_split_kv_in_blocks and not isinstance(
                    layer_spec, MambaSpec
                ):
                    kv_block_len = segment_block_bytes // 2
                else:
                    kv_block_len = segment_block_bytes

                region_base_addresses.append(base_addr)
                self.block_len_per_layer.append(segment_block_bytes)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(group_index)

            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            if storage_addr not in seen_storage_ptrs:
                seen_storage_ptrs.add(storage_addr)
                kv_data_ptrs.append(storage_addr)
                kv_data_lens.append(storage.nbytes())

        static_forward_context = (
            self.vllm_config.compilation_config.static_forward_context
        )
        for layer_name, cache_or_caches in kv_caches.items():
            if hasattr(
                static_forward_context.get(layer_name), "get_kv_cache_transfer_sidecars"
            ):
                continue
            if local_mtp and ".mtp_block." in layer_name:
                continue
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue

            if isinstance(layer_spec, MambaSpec):
                cache_list = [cache_or_caches[0]]
            else:
                cache_list = [cache_or_caches]

            layer_index = extract_layer_index(layer_name)
            group_index = self._layer_group_indices[layer_name]
            for cache in cache_list:
                # Packed pages have the block axis first.
                block_dim = 1 if cache.ndim == 5 and cache.shape[0] == 2 else None
                register_segments(
                    layer_name,
                    layer_index,
                    group_index,
                    cache,
                    layer_spec,
                    block_dim=block_dim,
                )

        # Transfer CSA payloads once, under the owning attention layer's
        # group and block IDs, as used by the Step5 kernels.
        side_entries: list[tuple[str, torch.Tensor]] = []
        seen_owners: set[str] = set()
        for layer in static_forward_context.values():
            owner = getattr(layer, "main_layer_name", None)
            side = getattr(layer, "side_kv_cache", None)
            if owner is None or not isinstance(side, torch.Tensor) or side.numel() == 0:
                continue
            owner = str(owner)
            if owner in seen_owners:
                continue
            seen_owners.add(owner)
            side_entries.append((owner, side))

        for owner, side in sorted(side_entries, key=lambda item: item[0]):
            if local_mtp and ".mtp_block." in owner:
                continue
            sidecar_group_index = self._layer_group_indices.get(owner)
            if sidecar_group_index is None:
                logger.warning_once(
                    "Step5 summary sidecar owner %s has no KV cache group; "
                    "the sidecar will not be transferred.",
                    owner,
                )
                continue
            # Summary sidecar: (1, num_blocks, allocated_bytes).
            block_dim = 1 if side.ndim == 3 and side.shape[0] == 1 else None
            register_segments(
                f"{owner}{SUMMARY_LAYER_SUFFIX}",
                extract_layer_index(owner),
                sidecar_group_index,
                side,
                None,
                block_dim=block_dim,
            )

        # Request-slot raw-tail slabs are not page sidecars: one contiguous
        # slab per owner layer holds the open CSA region plus position tags.
        # They are registered outside the page manifest so a prompt's block
        # table never drags a tail copy per page.
        self._raw_tail_slabs = []
        self._raw_tail_pools = []
        seen_pool_providers: set[int] = set()
        for provider in static_forward_context.values():
            hook = getattr(provider, "get_pd_raw_tail_slot_buffer", None)
            if hook is None or id(provider) in seen_pool_providers:
                continue
            seen_pool_providers.add(id(provider))
            slab = hook()
            if slab is None:
                continue
            owner = str(provider.main_layer_name)
            if local_mtp and ".mtp_block." in owner:
                continue
            if (
                slab.ndim != 2
                or slab.dtype != torch.uint8
                or slab.shape[0] <= 0
                or slab.shape[1] <= 0
                or not slab.is_contiguous()
            ):
                raise ValueError(f"Invalid per-request raw-tail slab: {owner}")
            self._raw_tail_slabs.append(slab)
            self._raw_tail_pools.append(
                (
                    owner,
                    int(slab.data_ptr()),
                    int(slab.shape[0]),
                    int(slab.shape[1]),
                )
            )
            storage = slab.untyped_storage()
            storage_addr = storage.data_ptr()
            if storage_addr not in seen_storage_ptrs:
                seen_storage_ptrs.add(storage_addr)
                kv_data_ptrs.append(storage_addr)
                kv_data_lens.append(storage.nbytes())
        self._raw_tail_slot_regions = tuple(self._raw_tail_pools)

        self.kv_caches_base_addr = region_base_addresses
        self.seen_base_addresses = kv_data_ptrs

        if not kv_data_ptrs:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")

        self.device_kv_caches = kv_caches
        logger.debug(
            "registered block_lens=%s kv_block_lens=%s",
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        )

        if kv_audit.enabled():
            for group_index, group in enumerate(self.kv_cache_config.kv_cache_groups):
                layer_infos = []
                for layer_name in getattr(group, "layer_names", []):
                    cache = self.device_kv_caches.get(
                        _unpack_wire_layer_name(str(layer_name))
                    )
                    try:
                        layer_index = self.registered_layer_names.index(layer_name)
                    except ValueError:
                        layer_index = -1
                    info: dict[str, Any] = {
                        "layer_name": layer_name,
                        "registered_index": layer_index,
                    }
                    if isinstance(cache, torch.Tensor):
                        info.update(
                            {
                                "cache_kind": "tensor",
                                "shape": list(cache.shape),
                                "stride": list(cache.stride()),
                                "dtype": str(cache.dtype),
                                "contiguous": bool(cache.is_contiguous()),
                            }
                        )
                    elif isinstance(cache, (list, tuple)):
                        info.update(
                            {
                                "cache_kind": type(cache).__name__,
                                "tensors": [
                                    {
                                        "shape": list(c.shape),
                                        "stride": list(c.stride()),
                                        "dtype": str(c.dtype),
                                    }
                                    for c in cache
                                    if torch.is_tensor(c)
                                ],
                            }
                        )
                    if layer_index >= 0:
                        info["block_len"] = int(self.block_len_per_layer[layer_index])
                        info["kv_block_len"] = int(
                            self.kv_block_len_per_layer[layer_index]
                        )
                    layer_infos.append(info)
                kv_audit.record(
                    "meta_groups",
                    {
                        "group_index": group_index,
                        "spec": group.manager_cls.__name__,
                        "block_size": group.block_size,
                        "page_size_bytes": group.page_size_bytes,
                        "layer_names": list(getattr(group, "layer_names", [])),
                        "layers": layer_infos,
                        "role": "producer" if self.is_kv_producer else "consumer",
                        "tp_rank": int(self.tp_rank),
                        "pp_rank": int(self.pp_rank),
                        "dp_rank": int(self.dp_rank),
                    },
                )

        if self.is_kv_consumer:
            return

        ready_event = threading.Event()
        asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event),
            self.sender_loop,
        )
        ready_event.wait()


def group_concurrent_contiguous(
    src_indices: list[int], dst_indices: list[int]
) -> tuple[list[list[int]], list[list[int]]]:
    """Vectorised NumPy implementation."""
    if len(src_indices) == 0:
        return [], []

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    return [g.tolist() for g in src_groups], [g.tolist() for g in dst_groups]


def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    # This logic is now centralized
    return (
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
        + vllm_config.parallel_config.data_parallel_index
        * vllm_config.parallel_config.tensor_parallel_size
    )


def _async_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


def should_launch_bootstrap_server(vllm_config: VllmConfig) -> bool:
    assert (parallel_config := vllm_config.parallel_config)
    # Only the TP=0, PP=0 worker of the designated engine should launch it.
    if get_tensor_model_parallel_rank() != 0:
        return False
    if get_pp_group().rank_in_group != 0:
        return False

    # In hybrid or external LB mode,
    # each instance should have its own bootstrap server.
    if parallel_config.local_engines_only:
        return parallel_config.data_parallel_rank_local == 0

    # In internal LB mode,
    # only the first data-parallel engine should launch the bootstrap server.
    return parallel_config.data_parallel_index == 0


def get_mooncake_bootstrap_addr(vllm_config: VllmConfig) -> tuple[str, int]:
    """
    Returns the address of the Mooncake bootstrap server.
    This is only used by prefillers to register workers.
    Decoders should get addr from kv_transfer_params.
    """
    assert (parallel_config := vllm_config.parallel_config)
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    port = envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
    return (host, port)
