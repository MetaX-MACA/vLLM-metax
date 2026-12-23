# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific scheduler-side logic for the NIXL connector."""

import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm_metax.distributed.kv_transfer.step5_nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
    raw_tail_rows,
    raw_tail_slots,
    step5_aligned_replay_boundary,
    step5_local_mtp_enabled,
    step5_mtp_contract,
    step5_region_replay_enabled,
    step5_replay_boundary,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class NixlPullConnectorScheduler(NixlBaseConnectorScheduler):
    """Pull-specific scheduler logic (READ-based KV transfer)."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Producer-side raw-tail slot pool. A slot is leased from admission
        # until the decoder's READ releases the request's blocks, so the pool
        # covers unread prefills rather than the batch. Empty on a consumer.
        producer = (
            raw_tail_rows(vllm_config) > 0
            and vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self._raw_tail_lease: dict[str, int] = {}
        self._raw_tail_producer = producer
        self._raw_tail_free: list[int] = (
            list(range(raw_tail_slots(vllm_config))) if producer else []
        )
        self._raw_tail_warned = False
        # Producer: how much of the prompt a request already had cached when it
        # was first offered. A cached prefix is never re-captured, so such a
        # request must not advertise a raw tail.
        self._raw_tail_prefix_hit: dict[str, int] = {}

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
        paged_tail = self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "step5_dsa_paged_tail", False
        )
        region_replay = step5_region_replay_enabled(self.vllm_config)
        local_mtp = step5_local_mtp_enabled(self.vllm_config)
        if self._raw_tail_producer and (
            request.request_id not in self._raw_tail_prefix_hit
        ):
            # First offer: whatever prefix the producer's cache already holds
            # will not be recomputed, so its open region cannot be captured.
            self._raw_tail_prefix_hit[request.request_id] = int(num_computed_tokens)
        if (
            paged_tail
            and step5_mtp_contract(self.vllm_config)[0]
            and self.vllm_config.kv_transfer_config.kv_role == "kv_producer"
            and request.max_tokens != 1
        ):
            # Producer CSA capture treats every target query as committed.
            # Enforce this even for direct requests without handoff metadata.
            raise ValueError(
                "Step5 PD MTP producer is prefill-only: max_tokens must be 1"
            )
        if paged_tail and params is not None:
            wire_mtp = step5_mtp_contract(self.vllm_config)
            mtp_tokens, replay = wire_mtp
            if local_mtp and self.vllm_config.speculative_config is not None:
                mtp_tokens = self.vllm_config.speculative_config.num_speculative_tokens
            if params.get("do_remote_decode") and request.max_tokens != 1:
                raise ValueError("Step5 PD producer requests must use max_tokens=1")
            if params.get("do_remote_decode") and params.get("remote_block_ids"):
                raise ValueError("Step5 PD does not support decoder-cache readback")
            if params.get("do_remote_decode") and mtp_tokens:
                draft = self.vllm_config.speculative_config.draft_model_config
                limit = min(
                    self.vllm_config.model_config.max_model_len,
                    draft.max_model_len or self.vllm_config.model_config.max_model_len,
                )
                if request.num_prompt_tokens + mtp_tokens > limit:
                    raise ValueError(
                        "Step5 PD MTP producer prompt leaves no drafter lookahead; "
                        "draft KV would not be computed"
                    )
            if params.get("do_remote_prefill"):
                if not params.get("remote_block_ids") or not all(
                    key in params
                    for key in (
                        "remote_engine_id",
                        "remote_request_id",
                        "remote_host",
                        "remote_port",
                    )
                ):
                    raise ValueError(
                        "Step5 PD receive requires complete remote metadata"
                    )
                expected_protocol = (
                    5 if local_mtp or region_replay else (2 if mtp_tokens else 1)
                )
                if (
                    params.get("step5_state_protocol") != expected_protocol
                    or tuple(params.get("step5_mtp", (0, 0))) != wire_mtp
                    or params.get("remote_num_tokens") != request.num_prompt_tokens
                    or num_computed_tokens != 0
                    or not request.prompt_token_ids
                ):
                    raise ValueError(
                        "Step5 PD requires the same tokenized prompt on P/D, "
                        "a full committed producer prefix, matching MTP protocol "
                        "and no local hit"
                    )
                if mtp_tokens or region_replay:
                    if region_replay:
                        # Local MTP replays K-1. Images do not move the cut.
                        # The open region's raw rows travel in a request slot.
                        remote_slot = params.get("_step5_raw_tail_slot")
                        local_k = mtp_tokens if local_mtp else 0
                        if remote_slot is not None and int(remote_slot) >= 0:
                            resume = step5_replay_boundary(
                                request.num_prompt_tokens, local_k
                            )
                        else:
                            # No slot (pool exhausted or an older producer):
                            # replay the open region from an aligned cut.
                            replay = 8 if local_mtp else 1
                            resume = step5_aligned_replay_boundary(
                                request.num_prompt_tokens, replay
                            )
                            logger.warning(
                                "Step5 NIXL region replay has no raw-tail slot "
                                "for request %s; falling back to the 8-aligned "
                                "cut (prompt=%d, replay=%d, resume=%d)",
                                request.request_id,
                                request.num_prompt_tokens,
                                replay,
                                resume,
                            )
                    else:
                        resume = max(0, request.num_prompt_tokens - replay)
                    params["_step5_state_resume_tokens"] = resume
                    params["_step5_state_transfer_tokens"] = resume
                    return resume, resume > 0
                remote_slot = params.get("_step5_raw_tail_slot")
                if remote_slot is not None and int(remote_slot) >= 0:
                    params["_step5_state_resume_tokens"] = request.num_prompt_tokens - 1
                else:
                    resume = step5_aligned_replay_boundary(request.num_prompt_tokens, 8)
                    logger.warning(
                        "Step5 NIXL replay has no raw-tail slot for request %s; "
                        "falling back to the 8-aligned cut "
                        "(prompt=%d, replay=8, resume=%d)",
                        request.request_id,
                        request.num_prompt_tokens,
                        resume,
                    )
                    params["_step5_state_resume_tokens"] = resume
        logger.debug(
            "NIXLConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            token_ids = request.prompt_token_ids or []
            actual = self._get_remote_prefill_token_count(len(token_ids))
            count = actual - num_computed_tokens
            if count > 0:
                return count, True

        if params is not None and params.get("do_remote_decode") and self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)

        if (
            params is not None
            and params.get("do_remote_decode")
            and params.get("remote_block_ids")
            and all(
                p in params
                for p in (
                    "remote_engine_id",
                    "remote_request_id",
                    "remote_host",
                    "remote_port",
                )
            )
        ):
            # Decode node has kv blocks for part of prefill request, so, provide them
            # as an external token count to scheduler.
            # The tokens will be loaded if not already present
            # in the prefill node local cache
            remote_num_tokens = params.get("remote_num_tokens") or 0
            count = (
                min(remote_num_tokens, request.num_prompt_tokens) - num_computed_tokens
            )
            if count > 0:
                # Check kv_recompute_threshold: skip pull if
                # remote tokens are below the threshold.
                if (
                    self.kv_recompute_threshold > 0
                    and count < self.kv_recompute_threshold
                ):
                    logger.debug(
                        "Skipping remote pull for %s: %d remote tokens < threshold %d",
                        request.request_id,
                        count,
                        self.kv_recompute_threshold,
                    )
                    return 0, False
                return count, True

        # No remote prefill for this request.
        return 0, False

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
        for req_id in connector_output.finished_sending or ():
            self._release_raw_tail_slot(req_id)
        super().update_connector_output(connector_output)

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector update_state_after_alloc: "
            "num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if not params:
            return
        if params.get("do_remote_decode") and self._raw_tail_producer:
            # Leased before the forward: the capture kernel writes the slot in
            # this step, and the decoder may read it as soon as the response is
            # published. Released with the request's blocks.
            self._lease_raw_tail_slot(request.request_id)

        if params.get("do_remote_decode") or (
            params.get("do_remote_prefill") and self.is_bidirectional_kv_xfer_enabled
        ):
            self._reqs_in_batch.add(request.request_id)
        if self.use_host_buffer and params.get("do_remote_decode"):
            # NOTE: when accelerator is not directly supported by Nixl,
            # prefilled blocks need to be saved to host memory before transfer.
            self._reqs_need_save[request.request_id] = request
        elif params.get("do_remote_prefill") or (
            params.get("do_remote_decode")
            and self.is_bidirectional_kv_xfer_enabled
            and not params.get("_remote_blocks_processed")
        ):
            if params.get("remote_block_ids"):
                if all(
                    p in params
                    for p in (
                        "remote_engine_id",
                        "remote_request_id",
                        "remote_host",
                        "remote_port",
                    )
                ):
                    # If remote_blocks and num_external_tokens = 0, we have
                    # a full prefix cache hit on the local node. We need to call
                    # send_notif in _read_blocks to free the memory on the remote node.

                    unhashed_local_block_ids: BlockIds = (
                        blocks.get_unhashed_block_ids_all_groups()
                        if num_external_tokens > 0
                        else ()
                    )
                    local_block_ids = self.get_exchange_clipped_blocks(
                        unhashed_local_block_ids
                    )
                    if (
                        self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                            "step5_dsa_paged_tail", False
                        )
                        and num_external_tokens > 0
                    ):
                        # Keep logical positions, including SWA null pages and
                        # speculative lookahead. The split receiver clips to N.
                        local_block_ids = blocks.get_block_ids()

                    # Get unhashed blocks to pull from remote. Mind that a full prefix
                    # cache hit is indicated with an empty list.
                    self._reqs_need_recv[request.request_id] = (
                        request,
                        local_block_ids,
                        num_external_tokens > 0,
                    )

                else:
                    logger.warning(
                        "Got invalid KVTransferParams: %s. This "
                        "request will not utilize KVTransfer",
                        params,
                    )
            else:
                assert num_external_tokens == 0
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False
            params["_remote_blocks_processed"] = True
            if num_external_tokens == 0:
                # This task only releases P's blocks: no receive completion
                # will arrive to remove its heartbeat registration.
                self._stop_heartbeat(request.request_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: "BlockIds",
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        from vllm.v1.request import RequestStatus

        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector request_finished(%s), request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params:
            return False, None

        is_p_node = bool(params.get("do_remote_decode"))
        is_d_node = not is_p_node

        # Stop heartbeating for aborted requests that never reached finished_recving:
        # normal path cleans up in update_connector_output.
        self._stop_heartbeat(request.request_id)

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled, e.g. via the
            # abort_immediately path used to clean up KV-transfer requests
            # rejected at the D-side serving layer).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            self._reqs_need_recv[request.request_id] = (request, [], False)
            params["do_remote_prefill"] = False
            # No READ was dispatched. The worker only notifies P, even if its
            # handshake fails, and must not report a receive for this request.
            # There is no local I/O to wait for before freeing the request.
            return False, None

        # A recv for this request is already in flight, so a `finished_recving`
        # report is still coming for it. Ask the scheduler to delay the free:
        # if it drops the request now, the late report trips
        # `assert req_id in self.requests` in
        # Scheduler._update_from_kv_xfer_finished and kills the engine core.
        # (Typical triggers: client disconnect / router cancel / request
        # rejected at the D-side serving layer after the recv was dispatched.)
        if request.request_id in self._recv_dispatched:
            logger.debug(
                "NIXLConnector request_finished(%s): recv still in flight "
                "(status=%s), delaying block free until finished_recving",
                request.request_id,
                request.status,
            )
            self._reqs_not_processed.add(request.request_id)
            return True, None

        if is_d_node and not self.is_bidirectional_kv_xfer_enabled:
            return False, None

        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(request.request_id)
            # Clear _reqs_need_save if a request is aborted as partial prefill.
            self._reqs_need_save.pop(request.request_id, None)
            # An aborted prefill never publishes transfer params, so nothing
            # will read its raw tail: give the slot back now.
            self._release_raw_tail_slot(request.request_id)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        remote_num_tokens = 0
        blocks_expiry_time = None
        if delay_free_blocks:
            # Prefill request on remote. It will be read from D upon completion
            request_kv_blocks_ttl = self._kv_lease_duration
            if is_d_node:
                # For blocks pinned on D, use a simpler timeout for now instead of a
                # lease mechanism as turn2 request is client-driven.
                request_kv_blocks_ttl = self.decoder_kv_blocks_ttl
            logger.debug(
                "NIXLConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                request_kv_blocks_ttl,
            )
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + request_kv_blocks_ttl
            )
            if is_d_node:
                # D blocks expiry time exported for the turn-2 readback.
                blocks_expiry_time = self._reqs_need_send[request.request_id]
            # NOTE HMA will "mark" empty/null blocks in groups with 0s (eg SWA ones),
            # trimming down after allocating for the whole sequence length. Empty
            # blocks are always at the start of the list.
            # Here we "unpad" blocks to send the actual remote blocks to be read.
            if not self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                "step5_dsa_paged_tail", False
            ):
                block_ids = self.get_exchange_clipped_blocks(block_ids)

            remote_num_tokens = request.num_computed_tokens
            if (
                is_p_node
                and self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                    "step5_dsa_paged_tail", False
                )
            ):
                # With MTP the scheduler count can include draft lookahead
                # even when max_tokens=1. Only the prompt is a committed target
                # prefix; never advertise those speculative positions as KV.
                if remote_num_tokens < request.num_prompt_tokens:
                    raise ValueError(
                        "Step5 producer cannot export an incomplete prompt"
                    )
                remote_num_tokens = request.num_prompt_tokens

        transfer_params = dict(
            do_remote_prefill=is_p_node,
            do_remote_decode=is_d_node,
            remote_block_ids=block_ids,
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
            pp_size=self.vllm_config.parallel_config.pipeline_parallel_size,
            remote_num_tokens=remote_num_tokens,
            remote_blocks_expiry_time=blocks_expiry_time,
        )
        if self.vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "step5_dsa_paged_tail", False
        ):
            mtp_tokens, replay = step5_mtp_contract(self.vllm_config)
            transfer_params["step5_state_protocol"] = (
                5
                if step5_local_mtp_enabled(self.vllm_config)
                or step5_region_replay_enabled(self.vllm_config)
                else (2 if mtp_tokens else 1)
            )
            transfer_params["step5_mtp"] = (mtp_tokens, replay)
            transfer_params["_step5_raw_tail_slot"] = self._raw_tail_lease.get(
                request.request_id, -1
            )
        return delay_free_blocks, transfer_params
