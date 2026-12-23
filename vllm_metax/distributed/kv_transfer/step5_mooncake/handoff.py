# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Mooncake adapter for the Step5 paged-tail state handoff.

Mooncake groups the requests it has to pull per remote engine, while the model
side handoff only needs one entry per request. Everything else (draft page
initialization, CSA snapshot/restore ordering) is transport agnostic and lives
in ``vllm_metax.models.step5.pd_paged_tail``.
"""

from __future__ import annotations

from typing import Any

from vllm_metax.models.step5.pd_paged_tail import PagedTailHandoff


class MooncakePagedTailHandoff(PagedTailHandoff):
    """Apply the Step5 restore contract to Mooncake's recv metadata."""

    def accept_receive(self, req_id, req, *, logical_blocks=None) -> None:
        if getattr(req, "cancel", False) or not any(req.local_block_ids):
            return
        blocks = req.step5_block_ids if logical_blocks is None else logical_blocks
        if blocks is None:
            raise RuntimeError("Step5 Mooncake receive lacks the logical block table")
        super().accept_receive(req_id, req, logical_blocks=blocks)
        raw_tail_slot = getattr(req, "raw_tail_slot", None)
        if raw_tail_slot is not None and int(raw_tail_slot) >= 0:
            # Lease the producer's open CSA region destination before the
            # worker encodes its transfer metadata. This hook runs on the
            # runner thread, so the slot pool is not mutated from the async
            # receiver. A missing consumer pool cannot change the committed cut.
            req.raw_tail_local_slot = self.acquire_local_slot(req_id)
            if req.raw_tail_local_slot < 0:
                raise RuntimeError("Step5 raw-tail receive has no consumer slot pool")

    def start_load(self, metadata: Any) -> None:
        self.update_producer_slots(metadata)
        for engine_reqs in metadata.reqs_to_recv.values():
            for req_id, req in engine_reqs.items():
                resume = getattr(req, "step5_resume_tokens", None)
                if not resume:
                    # No imported prefix (short prompt or full local hit):
                    # the consumer builds the state with a local replay.
                    continue
                self.accept_receive(req_id, req)
