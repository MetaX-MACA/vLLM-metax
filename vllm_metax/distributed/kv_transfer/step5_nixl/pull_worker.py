# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import time
from typing import TYPE_CHECKING

import numpy as np

from vllm_metax.distributed.kv_transfer.step5_nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.tp_mapping import (
    ReadSpec,
    split_region_descriptor_ids,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Slack (seconds) subtracted from D's exported block-expiry deadline on the turn-2
# readback, absorbing clock-offset error and read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


def _validate_split_descriptor_coverage(coverage) -> None:
    """Check all stages together without allocating Python objects per page.

    Entries contain original local IDs, byte offsets, expected piece counts,
    and piece indices. Compact IDs belong to different stage-local descriptor
    tables and therefore must not be used to detect overlapping writes.
    """
    if not coverage:
        return
    local_ids = np.concatenate([entry[0] for entry in coverage])
    if all(np.all(entry[1] == 0) and np.all(entry[2] == 1) for entry in coverage):
        # The usual whole-page path has exactly one piece per destination.
        ordered_ids = np.sort(local_ids)
        if np.any(ordered_ids[1:] == ordered_ids[:-1]):
            raise ValueError("Overlapping split KV head writes")
        return

    offsets, expected, pieces = (
        np.concatenate([entry[column] for entry in coverage]) for column in (1, 2, 3)
    )
    order = np.lexsort((offsets, local_ids))
    local_ids = local_ids[order]
    offsets, expected, pieces = offsets[order], expected[order], pieces[order]
    same_page = local_ids[1:] == local_ids[:-1]
    if np.any(same_page & (offsets[1:] == offsets[:-1])):
        raise ValueError("Overlapping split KV head writes")
    if np.any(same_page & (expected[1:] != expected[:-1])):
        raise ValueError("Inconsistent split KV head pieces")
    if np.any((pieces < 0) | (pieces >= expected)):
        raise ValueError("Incomplete split KV head-group coverage")
    # Within a page, consistent geometry makes piece indices nondecreasing
    # with offsets. Count distinct pieces, not descriptors: two different
    # byte offsets must not masquerade as two complete head pieces.
    first_page = np.concatenate(([True], ~same_page))
    first_piece = np.concatenate(([True], ~same_page | (pieces[1:] != pieces[:-1])))
    starts = np.flatnonzero(first_page)
    counts = np.add.reduceat(first_piece.astype(np.int32), starts)
    if np.any(counts != expected[starts]):
        raise ValueError("Incomplete split KV head-group coverage")


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """
        Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # Only actual/awaited receives participate in failure recovery.
            # Notification-only tasks may refer to running or already removed
            # requests; neither success nor handshake failure may report them.
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
            if remote_engine_id not in self._remote_agents:
                # Initiate handshake with remote engine to exchange metadata.
                with self._handshake_lock:
                    if remote_engine_id not in self._remote_agents:
                        self._background_nixl_handshake(req_id, remote_engine_id, meta)
                        continue

            # Handshake already completed, start async read xfer.
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        # Deadlines are stamped with the scheduler process's perf_counter,
        # which is not comparable to ours when the worker runs in another
        # process on another node (perf_counter epochs differ by boot time).
        # Rebase the remaining TTL onto our clock; broadcast latency only
        # lengthens the lease, which is the safe direction. A cross-node
        # epoch gap larger than the TTL otherwise expires the lease on
        # arrival and the blocks are freed before D reads them.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)

    def _is_turn2_read_expired(self, meta: ReqMeta) -> bool:
        """Whether D's cached blocks for this turn-2 readback have (nearly) expired."""
        assert meta.remote is not None
        blocks_expiry_time = meta.remote.blocks_expiry_time
        # Deadline may be absent (router may not forward it) -> read as usual.
        if blocks_expiry_time is None or not meta.local_physical_block_ids:
            return False
        clock_offset = self._engine_clock_offset[meta.remote.engine_id]
        deadline = blocks_expiry_time - clock_offset
        return time.perf_counter() + _KV_BLOCKS_EXPIRY_SAFETY_MARGIN >= deadline

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        if self._bidirectional_kv_xfer_enabled and self._is_turn2_read_expired(meta):
            logger.warning(
                "Declining expired remote read for %s from engine %s.",
                req_id,
                engine_id,
            )
            self.xfer_stats.record_kv_expired_req()
            self._handle_failed_transfer(req_id, None)
            return

        # The raw-tail payload rides in the same READ as the KV pages: one
        # transfer, one completion notification, one block/slot release.
        remote_slot = -1 if meta.raw_tail_slot is None else int(meta.raw_tail_slot)
        if (
            any(meta.local_physical_block_ids)
            and remote_slot >= 0
            and self._state_handoff is not None
        ):
            meta.raw_tail_local_slot = self._state_handoff.acquire_local_slot(req_id)
        else:
            meta.raw_tail_local_slot = -1

        if engine_id in getattr(self, "_split_remote_stages", {}):
            self._read_split_stages(req_id, meta)
            return

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        remote_block_ids = meta.remote.block_ids
        local_block_ids = meta.local_physical_block_ids
        num_groups = len(local_block_ids)
        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=[
                    list(local_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
                remote_block_ids=[
                    list(remote_block_ids[g])
                    if rank in plan.source_ranks_per_group[g]
                    else []
                    for g in range(num_groups)
                ],
            )
            for rank in plan.all_source_ranks
        ]

        # D may have to perform multiple reads from different remote ranks.
        # Pure MLA reads once because its cache is replicated. Hybrid
        # MLA+SSM still needs one read per SSM source rank.
        if self.use_mla and tp_ratio < 0 and not self._has_mamba:
            assert len(read_specs) == 1

        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and (not self.use_mla or len(read_specs) > 1):
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            # Destination handle: remote_engine_id -> remote_rank -> handle.
            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            tail_local, tail_remote = self._raw_tail_ids_for_spec(
                meta, i, spec.remote_rank
            )
            self._read_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                tail_local_ids=tail_local,
                tail_remote_ids=tail_remote,
                awaiting_kvs=meta.awaiting_kvs,
            )

        if (
            (
                self.use_mla
                or getattr(self, "transfer_layout", "blocks_first")
                in ("split_kv", "step5_blnhc")
            )
            and tp_ratio < 0
            and len(read_specs) == 1
        ):
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            notif_id = f"{meta.remote.request_id}:{self.world_size}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify != (0, read_specs[0].remote_rank):
                    self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)

    def _raw_tail_ids_for_spec(self, meta: ReqMeta, index: int, remote_rank: int):
        """Raw-tail descriptors for the first read of a request.

        The payload is replicated across a stage's TP ranks, so exactly one read
        carries it; every other read of the same request stays KV-only.
        """
        empty = np.empty(0, dtype=np.int64)
        assert meta.remote is not None
        if index != 0 or meta.raw_tail_local_slot < 0:
            return empty, empty
        if meta.raw_tail_slot is None or int(meta.raw_tail_slot) < 0:
            return empty, empty
        remote_tail = self._remote_raw_tail.get(meta.remote.engine_id, {}).get(
            remote_rank
        )
        return self.raw_tail_desc_ids(
            meta.raw_tail_local_slot, int(meta.raw_tail_slot), remote_tail
        )

    def _read_split_stages(self, req_id: str, meta: ReqMeta) -> None:
        """Read all producer stages before reporting this request complete."""
        remote = meta.remote
        assert remote is not None
        stages = self._split_remote_stages[remote.engine_id]
        sources = self.tp_mappings[remote.engine_id].all_source_ranks
        notif = f"{remote.request_id}:{self.world_size}".encode()
        local_handle = self.src_xfer_handles_by_block_size[self.block_size]
        prepared = []
        coverage = []
        merge_page_parts: dict[int, tuple[int, list[np.ndarray]]] = {}
        region_replay = getattr(
            getattr(self, "_split_local_metadata", None), "step5_region_replay", False
        )
        try:
            if {pp for pp, _ in stages} != set(range(meta.pp_size)):
                raise ValueError("Request PP size disagrees with cached handshake")
            if any(meta.local_physical_block_ids):
                if meta.state_resume_tokens is None or meta.state_resume_tokens < 0:
                    raise ValueError("Split stage read lacks the committed boundary")
                if region_replay and (
                    meta.state_resume_tokens <= 0
                    or meta.state_transfer_tokens != meta.state_resume_tokens
                ):
                    raise ValueError(
                        "Step5 region replay requires a positive resume equal "
                        "to the transfer length"
                    )
                prompt_blocks = (
                    meta.state_resume_tokens + self.block_size
                ) // self.block_size
                source_blocks = remote.block_ids
                if meta.state_transfer_tokens is not None:
                    if (
                        meta.state_transfer_tokens <= 0
                        or meta.state_transfer_tokens != meta.state_resume_tokens
                    ):
                        raise ValueError("Invalid Step5 transfer/replay boundary")
                    prompt_blocks = (
                        meta.state_transfer_tokens + self.block_size - 1
                    ) // self.block_size
                    # Protocol v2/v3 carries logical, untrimmed P tables (including
                    # SWA nulls). Never read replay/lookahead pages beyond the
                    # prefix allocated on D. Preserve logical indices when slicing.
                    if any(len(ids) < prompt_blocks for ids in source_blocks):
                        raise ValueError("MTP producer table is shorter than prefix")
                    source_blocks = [ids[:prompt_blocks] for ids in source_blocks]
                tail_done: set[int] = set()
                for pp in range(meta.pp_size):
                    for source in sources:
                        stage = stages[(pp, source)]
                        local_ids, remote_ids = split_region_descriptor_ids(
                            stage.matches,
                            meta.local_physical_block_ids,
                            source_blocks,
                            self.num_blocks,
                            stage.metadata.num_blocks,
                            prompt_blocks,
                        )
                        compact_ids = local_ids
                        if local_ids.size:
                            regions, pages = np.divmod(
                                local_ids.astype(np.int64), self.num_blocks
                            )
                            unique_regions, inverse = np.unique(
                                regions, return_inverse=True
                            )
                            offsets, expected = np.asarray(
                                [
                                    stage.chunks[int(region)]
                                    for region in unique_regions
                                ],
                                dtype=np.int64,
                            ).T
                            page_bytes = np.asarray(
                                [
                                    self.block_len_per_layer[int(region)]
                                    for region in unique_regions
                                ],
                                dtype=np.int64,
                            )
                            if np.any((expected <= 0) | (expected > page_bytes)):
                                raise ValueError("Invalid split KV head pieces")
                            piece_indices = offsets // (page_bytes // expected)
                            coverage.append(
                                (
                                    local_ids,
                                    offsets[inverse],
                                    expected[inverse],
                                    piece_indices[inverse],
                                )
                            )
                            if stage.local_regions is not None:
                                compact_regions = np.asarray(
                                    [
                                        stage.local_regions[int(region)]
                                        for region in unique_regions
                                    ],
                                    dtype=np.int64,
                                )
                                compact_ids = (
                                    compact_regions[inverse] * self.num_blocks + pages
                                )
                                if np.any(
                                    (compact_ids < 0)
                                    | (compact_ids > np.iinfo(np.int32).max)
                                ):
                                    raise ValueError(
                                        "Compact split descriptor exceeds NIXL index range"
                                    )
                                compact_ids = np.ascontiguousarray(
                                    compact_ids, dtype=np.int32
                                )
                            for index in np.flatnonzero(expected > 1):
                                region = int(unique_regions[index])
                                merge_page_parts.setdefault(
                                    region, (int(expected[index]), [])
                                )[1].append(pages[inverse == index])
                        prepared.append(((pp, source), stage, compact_ids, remote_ids))
                        if (
                            len(local_ids)
                            and pp not in tail_done
                            and meta.raw_tail_local_slot >= 0
                            and meta.raw_tail_slot is not None
                            and int(meta.raw_tail_slot) >= 0
                        ):
                            # One stage read carries the stage's raw-tail slabs:
                            # each PP stage owns only the layers it registered.
                            tail_done.add(pp)
                            tail_local, tail_remote = self.raw_tail_desc_ids(
                                meta.raw_tail_local_slot,
                                -1
                                if meta.raw_tail_slot is None
                                else int(meta.raw_tail_slot),
                                (
                                    len(stage.metadata.kv_caches_base_addr)
                                    * stage.metadata.num_blocks,
                                    stage.metadata.raw_tail_slot_regions,
                                ),
                            )
                            if len(tail_local):
                                if stage.local_handle is not None:
                                    # This READ writes through the compact
                                    # head-merge dlist, whose slot suffix does
                                    # not start at num_regions * num_blocks.
                                    if stage.raw_tail_local_base is None:
                                        raise RuntimeError(
                                            "Head-merge stage is missing its "
                                            "raw-tail descriptor base"
                                        )
                                    tail_local = self.compact_raw_tail_local_ids(
                                        tail_local,
                                        full_base=self.num_regions * self.num_blocks,
                                        compact_base=stage.raw_tail_local_base,
                                        slot_count=sum(
                                            pool.slots for pool in self._raw_tail_pools
                                        ),
                                    )
                                prepared[-1] = (
                                    (pp, source),
                                    stage,
                                    np.concatenate([compact_ids, tail_local]),
                                    np.concatenate([remote_ids, tail_remote]),
                                )
                _validate_split_descriptor_coverage(coverage)
            # Validate every stage BEFORE issuing any writes or notifications.
            if merge_page_parts:
                self._split_merge_pages[req_id] = {
                    region: (pieces, set(np.unique(np.concatenate(parts)).tolist()))
                    for region, (pieces, parts) in merge_page_parts.items()
                }
            reading_agents = set()
            for key, stage, local_ids, remote_ids in prepared:
                if len(local_ids) == 0:
                    continue
                handle = None
                try:
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        stage.local_handle
                        if stage.local_handle is not None
                        else local_handle,
                        local_ids,
                        stage.handle,
                        remote_ids,
                        notif_msg=notif,
                    )
                    self.nixl_wrapper.transfer(handle)
                    self._recving_transfers[req_id].append(handle)
                    reading_agents.add(key)
                except Exception:
                    if handle is not None:
                        self.nixl_wrapper.release_xfer_handle(handle)
                    raise
            # Replicas not read still participate in P's all-worker completion.
            # For D_TP>P_TP each P worker receives D_TP/P_TP notifications.
            for key, agent in self._remote_agents[remote.engine_id].items():
                if key not in reading_agents:
                    try:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif)
                    except Exception as error:
                        self._log_failure(
                            failure_type="notification_failed",
                            msg="P worker blocks will be freed after timeout.",
                            req_id=req_id,
                            error=error,
                            remote_agent_name=agent,
                        )
                        self.xfer_stats.record_failed_notification()
            # Awaited empty receives must complete even if a P notification
            # fails. Pure notifications must never reach the D scheduler.
            if meta.awaiting_kvs:
                self._recving_transfers.setdefault(req_id, [])
                if not any(meta.local_physical_block_ids):
                    self._cleanup_only_reqs.add(req_id)
        except Exception as error:
            self._log_failure("split_stage_read_failed", req_id, error=error)
            self._handle_failed_transfer(req_id, None)

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        tail_local_ids=None,
        tail_remote_ids=None,
        awaiting_kvs: bool = False,
    ):
        """
        Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        if block_size_ratio > 1:
            local_block_ids, remote_block_ids = (
                self._map_block_ids_for_block_size_ratio(
                    local_block_ids, remote_block_ids, block_size_ratio
                )
            )
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of D TP workers that will read from dst P. Propagate info
        # on notification so that dst worker can wait before freeing blocks.
        notif_id = f"{remote_request_id}:{self.world_size}".encode()

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if not any(local_block_ids) and (
            tail_local_ids is None or len(tail_local_ids) == 0
        ):
            # A full prefix cache hit is indicated with an empty list.
            agent_name = self._remote_agents[dst_engine_id][(0, remote_rank)]
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()
            # A parked request needs completion even on notification failure;
            # a notification-only request must not be reported at all.
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
                self._cleanup_only_reqs.add(request_id)
            return

        assert (
            len(remote_block_ids)
            == len(local_block_ids)
            == len(self.kv_cache_config.kv_cache_groups)
        )
        remote_physical_per_logical = remote_info.remote_physical_blocks_per_logical
        local_block_ids, remote_block_ids = self._apply_prefix_caching(
            local_block_ids, remote_block_ids, remote_physical_per_logical
        )

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids.
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        # The open region's raw rows share this READ (and its notification) with
        # the KV pages, so the producer frees the payload with the blocks.
        if tail_local_ids is not None and len(tail_local_ids):
            local_block_descs_ids = np.concatenate(
                [local_block_descs_ids, tail_local_ids]
            )
            remote_block_descs_ids = np.concatenate(
                [remote_block_descs_ids, tail_remote_ids]
            )

        # Prepare transfer with Nixl.
        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )

            # Begin async xfer.
            self.nixl_wrapper.transfer(handle)

            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
        except Exception as e:
            # mark all (logical) blocks for this request as invalid
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Marking blocks as invalid",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            self._handle_failed_transfer(request_id, handle)

    def _get_new_notifs(self) -> set[str]:
        """
        Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP scenario), wait
        for all consumers to be done pulling.

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
                    continue

                req_id, tp_size = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # NOTE: `tp_ratio` is the opposite when swapping local<>remote
                n_consumers = int(tp_size)
                tp_ratio = self.transfer_topo.tp_ratio(n_consumers)

                # Number of reads *per producer* to wait for.
                # When remote D TP > local P TP we expect `tp_ratio` reads.
                consumers_per_producer = (
                    -tp_ratio if n_consumers > self.world_size else 1
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == consumers_per_producer
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
