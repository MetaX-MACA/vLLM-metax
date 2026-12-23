# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata dataclasses and helpers for the NIXL connector."""

from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

TransferHandle = int
ReqId = str

GET_META_MSG = b"get_meta_msg"

# Push-mode (WRITE-based) registration notification.
# Sent worker-to-worker over NIXL: D worker -> P worker, encoded as
# PUSH_REG_NOTIF_PREFIX + msgpack(registration_data).
PUSH_REG_NOTIF_PREFIX = b"PUSH_REG:"
#
# NIXL Connector Version
#
# Increment this version whenever there is an incompatible change to:
#   - NixlAgentMetadata schema
#   - kv_transfer_params schema or semantics
#   - NIXL transfer protocol or wire format
#   - KV cache memory layout or block organization
#   - Any other change that breaks P/D interoperability
#
# Version History:
#   1: Initial version with compatibility checking
#   2: Add remote_request_id to kv_transfer_params
#   3: Add physical_blocks_per_logical_kv_block to NixlAgentMetadata
#   4: Add KV block lease renewal through heartbeats
#   5: Add remote_blocks_expiry_time to kv_transfer_params + handshake
#      clock-sync timestamp
#   6: Add Step5 consumer-private MTP capability (request protocol v4).
#   7: Add Step5 per-request raw-tail slot pools + request protocol v5.
#
NIXL_CONNECTOR_VERSION: int = 7

# Rows carried per request slot: two CSA regions. The open region needs at most
# seven rows, and the producer also writes the ``backoff`` tokens after the
# consumer's resume point into the same ring, so one region would alias them
# (positions 864 and 872 share a slot at region size 8).
RAW_TAIL_REGION_ROWS: int = 8
DEFAULT_RAW_TAIL_SLOTS: int = 256


def raw_tail_bytes(rows: int) -> int:
    """``[K rows | Z rows | position tags]`` bytes for one request slot."""
    return 2 * int(rows) * 256 * 2 + int(rows) * 8


def raw_tail_rows(config) -> int:
    from vllm_metax.distributed.kv_transfer.step5_mooncake import is_step5_mooncake
    from vllm_metax.distributed.kv_transfer.step5_nixl import is_step5_connector

    transfer = config.kv_transfer_config
    if (
        transfer is None
        or not (is_step5_connector(config) or is_step5_mooncake(config))
        or not transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
    ):
        return 0
    return 2 * RAW_TAIL_REGION_ROWS


def raw_tail_slots(config) -> int:
    """Per-request tail slots owned by this peer.

    A producer keeps one slab per admitted request until the decoder's READ
    releases its blocks, so its pool is sized for unread prefills rather than
    for a batch. A consumer only holds a slot from the READ until the restore in
    the request's first forward.
    """
    if not raw_tail_rows(config):
        return 0
    transfer = config.kv_transfer_config
    max_num_seqs = int(config.scheduler_config.max_num_seqs)
    if transfer.kv_role != "kv_producer":
        return 4 * max_num_seqs + 2 * RAW_TAIL_REGION_ROWS
    slots = transfer.kv_connector_extra_config.get(
        "step5_raw_tail_slots", DEFAULT_RAW_TAIL_SLOTS
    )
    if isinstance(slots, bool) or not isinstance(slots, int):
        raise ValueError("step5_raw_tail_slots must be an integer")
    return max(slots, max_num_seqs)


def step5_region_replay_enabled(config) -> bool:
    """Import closed CSA summaries plus the open region's raw rows.

    Decode recomputes only the local-MTP backoff (K-1), not a whole region.
    """
    transfer = config.kv_transfer_config
    if transfer is None:
        return False
    extra = transfer.kv_connector_extra_config
    enabled = extra.get("step5_region_replay", False)
    if not isinstance(enabled, bool):
        raise ValueError("step5_region_replay must be a boolean")
    if enabled and not extra.get("step5_dsa_paged_tail", False):
        raise ValueError("step5_region_replay requires step5_dsa_paged_tail=true")
    return enabled


def step5_replay_backoff(mtp_tokens: int) -> int:
    """Prompt tokens Decode recomputes. Local MTP keeps K-1; K=0 keeps none."""
    if not 0 <= mtp_tokens <= 3:
        raise ValueError("Step5 replay requires MTP K=0..3")
    return max(mtp_tokens - 1, 0)


def step5_replay_boundary(prompt_tokens: int, mtp_tokens: int) -> int:
    """Reusable prefix. The open region's raw rows cover a cut that is not 8-aligned."""
    if prompt_tokens < 0:
        raise ValueError("Step5 replay requires a nonempty prompt and MTP K=0..3")
    return max(0, prompt_tokens - step5_replay_backoff(mtp_tokens))


def step5_aligned_replay_boundary(prompt_tokens: int, replay: int) -> int:
    """Fallback cut when no raw-tail slot was leased for the request.

    The decoder rebuilds the open region itself, so the cut must sit on a region
    boundary and the replayed suffix stays inside ``replay + 7`` tokens.
    """
    if prompt_tokens < 0 or replay < 1:
        raise ValueError("Step5 fallback replay requires replay >= 1")
    return max(0, (int(prompt_tokens) - int(replay)) // 8 * 8)


def step5_local_mtp_enabled(config) -> bool:
    """Opt in to consumer-private draft KV; only target state crosses PD."""
    transfer = config.kv_transfer_config
    if transfer is None:
        return False
    enabled = transfer.kv_connector_extra_config.get("step5_local_mtp", False)
    if not isinstance(enabled, bool):
        raise ValueError("step5_local_mtp must be a boolean")
    if enabled and not step5_region_replay_enabled(config):
        raise ValueError("step5_local_mtp requires step5_region_replay=true")
    if (
        enabled
        and transfer.kv_role == "kv_producer"
        and config.speculative_config is not None
    ):
        raise ValueError("step5_local_mtp requires MTP disabled on the producer")
    return enabled


def step5_is_private_mtp_layer(config, layer_name: str) -> bool:
    return ".mtp_block." in layer_name and step5_local_mtp_enabled(config)


def step5_mtp_contract(config) -> tuple[int, int]:
    """Opt-in Step5 PD: (draft token count, committed prompt-tail replay).

    Normally both peers run the same drafter. Replaying eight prompt tokens on D
    repairs draft KV's lookahead-dependent tail and rebuilds proposer history.
    Local-MTP mode carries no draft state, so its wire contract is always (0, 0)
    even when the consumer runs a drafter. That consumer replays K-1 locally.
    """
    transfer = config.kv_transfer_config
    spec = config.speculative_config
    if step5_local_mtp_enabled(config):
        return 0, 0
    if (
        transfer is None
        or not transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
        or spec is None
    ):
        return 0, 0
    return spec.num_speculative_tokens, 8


@dataclass
class NixlAgentMetadata:
    engine_id: str
    agent_metadata: bytes
    kv_caches_base_addr: list[int]
    device_id: int
    num_blocks: int
    block_lens: list[int]
    kv_cache_layout: str
    block_size: int
    ssm_sizes: tuple[int, int]
    attn_backend_name: str
    physical_blocks_per_logical_kv_block: int
    # Split K/V uses two independent contiguous regions, not packed block bytes.
    transfer_layout: str = "blocks_first"
    # Explicit region ownership for split K/V and model-owned page sidecars.
    # (stable region name, owning cache groups, bytes per physical page).
    # Capacity and addresses are intentionally excluded: peers may have
    # different cache capacities and physical block IDs.
    region_manifest: tuple[tuple[str, tuple[int, ...], int], ...] = ()
    # Number of logical TP shards per region, independent of the TP size.
    # 1 means fully replicated; 0 means undeclared (homogeneous TP only).
    # Main KV uses the global KV-head count; a rank can own several heads.
    region_tp_shards: tuple[int, ...] = ()
    tp_rank: int = -1
    pp_rank: int = 0
    pp_size: int = 1
    # Per physical region, retain EACH logical alias and its scheduler group.
    # Group numbers and pooling/aliasing can differ across P/D and PP stages.
    region_alias_groups: tuple[tuple[tuple[str, int], ...], ...] = ()
    # Required even if the user disables compatibility-hash checks.
    step5_mtp: tuple[int, int] = (0, 0)
    # Closed summaries plus the open region's raw-tail payload. The payload is
    # request-slot keyed (see ``raw_tail_slot_regions``), so resume is not
    # required to be a multiple of the 8-token region.
    step5_region_replay: bool = False
    # Per-request raw-tail pools registered outside the page manifest:
    # (owner layer name, device base address, slots, bytes per slot).
    raw_tail_slot_regions: tuple[tuple[str, int, int, int], ...] = ()
    # Draft KV is initialized on D, excluded from transfer aliases/coverage.
    step5_local_mtp: bool = False
    # Main KV page geometry: (tokens, local KV heads, bytes per head).
    # Opaque summary/raw-tail sidecars use (0, 0, 0). An empty tuple denotes
    # older metadata, for which only the strict whole-page path is allowed.
    region_kv_geometry: tuple[tuple[int, int, int], ...] = ()
    # A packed view can have gaps between pages that belong to other layers.
    region_block_strides: tuple[int, ...] = ()
    # BLNHC layers share a slab: payload length and distance between
    # blocks differ, so the transfer needs explicit page strides.
    page_strides: tuple[int, ...] = ()


@dataclass
class NixlHandshakePayload(KVConnectorHandshakeMetadata):
    """
    Wrapper for NIXL handshake sent over the wire.

    Enables two-phase decoding for graceful compatibility checking:
    1. Decode NixlHandshakePayload to get compatibility_hash
    2. Compute local hash and compare
    3. Only if hashes match, decode agent_metadata_bytes

    This prevents decoder errors when NixlAgentMetadata schema is
    incompatible, allowing graceful failure with clear error message.
    """

    compatibility_hash: str
    agent_metadata_bytes: bytes  # NixlAgentMetadata encoded


def compute_nixl_compatibility_hash(
    vllm_config: VllmConfig, attn_backend_name: str, cross_layers_blocks: bool
) -> str:
    """
    Compute compatibility hash for NIXL KV transfer.

    Hash only the factors that affect whether two NIXL instances can
    successfully transfer KV cache data.

    Factors included:
    - vLLM version and NIXL connector version
    - Model architecture (name, dtype, KV heads, layers)
    - KV cache format (dtype, sliding window)
    - Attention backend

    Note: Factors like tensor_parallel_size, block_size, and kv_cache_layout
    are validated at runtime in _validate_remote_agent_handshake and are not
    included in this hash to support heterogeneous deployments.

    Note - the set of factors are likely to evolve significantly over
    time to be more or less permissive.

    Returns:
        SHA-256 hex digest
    """
    from vllm import __version__ as vllm_version
    from vllm.config.utils import hash_factors

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    is_hma_enabled = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    factors = {
        # Version compatibility
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        # Model architecture - affects KV cache shape
        "model": model_config.model,
        "dtype": str(model_config.dtype),
        "num_kv_heads": model_config.get_total_num_kv_heads(),
        "head_size": model_config.get_head_size(),
        "num_hidden_layers": model_config.get_total_num_hidden_layers(),
        # Attention backend and KV cache dtype affect memory layout
        "attn_backend_name": attn_backend_name,
        "cache_dtype": str(cache_config.cache_dtype),
        "cross_layers_blocks": cross_layers_blocks,
        "is_hma_enabled": is_hma_enabled,
    }

    compat_hash = hash_factors(factors)
    logger.debug(
        "NIXL compatibility hash: %s (model=%s, dtype=%s, num_kv_heads=%d, "
        "cache_dtype=%s, attn_backend=%s)",
        compat_hash,
        factors["model"],
        factors["dtype"],
        factors["num_kv_heads"],
        factors["cache_dtype"],
        attn_backend_name,
    )
    return compat_hash


@dataclass
class HeartbeatInfo:
    """Heartbeat data for a single remote engine, sent from D worker to P."""

    req_ids: set[ReqId]
    host: str
    port: int
    tp_size: int
    pp_size: int = 1


@dataclass
class RemoteMeta:
    block_ids: BlockIds
    host: str
    port: int
    engine_id: str
    request_id: str
    blocks_expiry_time: float | None = None


@dataclass
class ReqMeta:
    local_block_ids: BlockIds
    # To be used when logical block size does not match the kernel block size
    local_physical_block_ids: BlockIds
    tp_size: int
    remote: RemoteMeta | None = None
    # Remote block size, discovered during NIXL handshake (push mode).
    remote_block_size: int | None = None
    # Remote producer pipeline-parallel size (push mode, D side).
    pp_size: int = 1
    # Actual first query position after the scheduler's full-prompt-hit rewind.
    state_resume_tokens: int | None = None
    # MTP, region replay and the fallback import only the reusable prefix.
    # Legacy non-MTP keeps the existing N-token READ / N-1 resume protocol.
    state_transfer_tokens: int | None = None
    # Producer's raw-tail slot for this request (-1/None: the decoder replays
    # the open region instead of importing it).
    raw_tail_slot: int | None = None
    # This worker's copy of that payload; assigned with the READ descriptors.
    raw_tail_local_slot: int = -1
    # The scheduler parked this request in WAITING_FOR_REMOTE_KVS and needs
    # finished_recving. An empty notification-only task must stay unreported.
    awaiting_kvs: bool = False


class NixlConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.reqs_to_recv: dict[ReqId, ReqMeta] = {}
        self.reqs_to_save: dict[ReqId, ReqMeta] = {}
        self.reqs_to_send: dict[ReqId, float] = {}
        # The scheduler process's time.perf_counter() when this metadata was
        # built. reqs_to_send deadlines are stamped with the scheduler's
        # clock, which is NOT comparable across processes (perf_counter is
        # process/boot-local): workers must rebase the remaining TTL onto
        # their own clock via this reference. 0.0 = unset (legacy metadata).
        self.scheduler_clock: float = 0.0
        self.reqs_in_batch: set[ReqId] = set()
        self.reqs_not_processed: set[ReqId] = set()
        # Heartbeat data grouped by remote engine, sent by D worker to P.
        self.heartbeat_by_engine: dict[EngineId, HeartbeatInfo] = {}
        # Push mode (D side): registration data the D worker should send to
        # P workers via NIXL notification on this step.
        self.push_registrations: dict[ReqId, dict[str, Any]] = {}
        # Push mode (P side): newly finished request blocks to be matched
        # against pending D registrations on the P worker.
        self.push_finished_blocks: dict[ReqId, BlockIds] = {}
        # Step5 producer: request -> leased raw-tail slot for this step.
        self.reqs_raw_tail_slot: dict[ReqId, int] = {}

    def _add_new_req(
        self,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        awaiting_kvs: bool = False,
    ) -> ReqMeta:
        return ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=local_block_ids,
            # P workers don't need to receive tp_size from proxy here.
            tp_size=kv_transfer_params.get("tp_size", 1),
            remote_block_size=kv_transfer_params.get("remote_block_size"),
            pp_size=kv_transfer_params.get("pp_size", 1),
            state_resume_tokens=kv_transfer_params.get("_step5_state_resume_tokens"),
            state_transfer_tokens=kv_transfer_params.get(
                "_step5_state_transfer_tokens"
            ),
            raw_tail_slot=kv_transfer_params.get("_step5_raw_tail_slot"),
            awaiting_kvs=awaiting_kvs,
        )

    def add_new_req_to_save(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
    ):
        self.reqs_to_save[request_id] = self._add_new_req(
            local_block_ids, kv_transfer_params
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        awaiting_kvs: bool = False,
    ):
        req = self._add_new_req(
            local_block_ids, kv_transfer_params, awaiting_kvs=awaiting_kvs
        )
        req.remote = RemoteMeta(
            block_ids=kv_transfer_params["remote_block_ids"],
            engine_id=kv_transfer_params["remote_engine_id"],
            request_id=kv_transfer_params["remote_request_id"],
            host=kv_transfer_params["remote_host"],
            port=kv_transfer_params["remote_port"],
            blocks_expiry_time=kv_transfer_params.get("remote_blocks_expiry_time"),
        )
        self.reqs_to_recv[request_id] = req
