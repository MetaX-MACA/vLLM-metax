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

    def start_load(self, metadata: Any) -> None:
        for engine_reqs in metadata.reqs_to_recv.values():
            for req_id, req in engine_reqs.items():
                resume = getattr(req, "step5_resume_tokens", None)
                if not resume:
                    # No imported prefix (short prompt or full local hit):
                    # the consumer builds the state with a local replay.
                    continue
                if not any(req.local_block_ids):
                    continue
                blocks = getattr(req, "step5_block_ids", None)
                if blocks is None:
                    raise RuntimeError(
                        "Step5 Mooncake receive lacks the logical block table"
                    )
                if req_id in self.waiting:
                    raise RuntimeError("Duplicate in-flight Step5 state receive")
                self.waiting[req_id] = int(resume)
                self.waiting_blocks[req_id] = tuple(
                    tuple(int(block) for block in group) for group in blocks
                )
