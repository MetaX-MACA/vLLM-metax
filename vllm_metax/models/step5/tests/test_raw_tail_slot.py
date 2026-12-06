# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-only checks for the per-request raw-tail handoff.

# mypy: disable-error-code="arg-type,attr-defined"
Run where ``vllm_metax`` imports (the Step5 container), without the repo's
conftest:

    python -m pytest vllm_metax/models/step5/tests/test_raw_tail_slot.py \
        --noconftest -q
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_metax.distributed.kv_transfer.step5_nixl.base_worker import (
    NixlBaseConnectorWorker,
    RawTailPool,
)
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
    raw_tail_bytes,
    raw_tail_rows,
    raw_tail_slots,
    step5_aligned_replay_boundary,
    step5_replay_backoff,
    step5_replay_boundary,
)
from vllm_metax.models.step5.pd_paged_tail import (
    PagedTailHandoff,
    _local_tail_slot,
    raw_tail_views,
    snapshot_from_slot,
)

ROWS = 16
SLOTS = 4


def _slab(slots=SLOTS, rows=ROWS):
    slab = torch.zeros((slots, raw_tail_bytes(rows)), dtype=torch.uint8)
    kz, positions = raw_tail_views(slab, rows)
    positions.fill_(-1)
    return slab, kz, positions


def _provider(slab, kz, positions, slot, positions_present):
    """Fill one slot as the producer's capture would after a 873-token prompt."""
    for pos in positions_present:
        offset = pos % ROWS
        positions[slot, offset] = pos
        # bf16 only represents multiples of 4 around 864, so compare offsets.
        kz[slot, 0, offset, :] = float(offset)
        kz[slot, 1, offset, :] = -float(offset)
    return SimpleNamespace(_pd_raw_tail=kz, _pd_raw_positions=positions)


def _binding(rows=ROWS):
    # Pending is [slots, window, region, heads, PROXY_DIM]; one layer only.
    layer = SimpleNamespace(
        pending_k=torch.zeros((1, 2, 8, 1, 256), dtype=torch.bfloat16),
        pending_z=torch.zeros((1, 2, 8, 1, 256), dtype=torch.bfloat16),
    )
    state = SimpleNamespace(proxy_dim=256)
    return SimpleNamespace(
        owner="layer.0.attn",
        block_size=16,
        layer=layer,
        state=state,
        summary_pages=torch.zeros((0, 512), dtype=torch.uint8),
    )


class _Config:
    def __init__(self, role="kv_producer", max_num_seqs=8, extra=None):
        transfer = SimpleNamespace(
            kv_role=role,
            kv_connector="Step5NixlConnector",
            kv_connector_module_path=(
                "vllm_metax.distributed.kv_transfer.step5_nixl.connector"
            ),
            kv_connector_extra_config=(
                {"step5_dsa_paged_tail": True, "step5_region_replay": True}
                if extra is None
                else extra
            ),
        )
        self.kv_transfer_config = transfer
        self.scheduler_config = SimpleNamespace(max_num_seqs=max_num_seqs)


def test_views_split_slots_without_alias():
    slab, kz, positions = _slab()
    assert tuple(kz.shape) == (SLOTS, 2, ROWS, 256)
    assert kz.stride() == (raw_tail_bytes(ROWS) // 2, ROWS * 256, 256, 1)
    kz[1, 0, 3, :] = 7.0
    positions[1, 5] = 871
    assert float(kz[0].abs().sum()) == 0.0
    assert float(kz[2].abs().sum()) == 0.0
    assert float(kz[1, 1].abs().sum()) == 0.0
    assert int(positions[0, 5]) == -1
    assert int(positions[2, 5]) == -1
    # The tag array owns bytes no K/Z row can reach.
    assert float(kz[1].abs().sum()) == 7.0 * 256


def test_snapshot_copies_only_the_open_region():
    slab, kz, positions = _slab()
    provider = _provider(
        slab, kz, positions, slot=2, positions_present=list(range(857, 873))
    )
    binding = _binding()
    snapshot = snapshot_from_slot(provider, binding, 2, 871)
    assert snapshot.computed_tokens == 871
    assert snapshot.window_logical_regions == ((871 - 1) // 8, -1)
    rows = 871 % 8
    assert rows == 7
    # The snapshot carries the window; restore_dsa_request copies it into the
    # request's pending slot afterwards.
    got = snapshot.pending_k[0, :rows, 0].float()
    expected = torch.tensor([float(p % ROWS) for p in range(864, 871)])
    assert torch.equal(got[:, 0], expected)
    assert torch.equal(got, expected[:, None].expand(-1, got.shape[1]))
    assert torch.equal(snapshot.pending_z[0, :rows, 0].float()[:, 0], -expected)
    # Rows past the open region stay untouched.
    assert float(snapshot.pending_k[0, rows:].abs().sum()) == 0.0


def test_snapshot_rejects_a_missing_row():
    slab, kz, positions = _slab()
    provider = _provider(
        slab, kz, positions, slot=0, positions_present=list(range(865, 873))
    )
    with pytest.raises(RuntimeError, match="does not cover the resumed prefix"):
        snapshot_from_slot(provider, _binding(), 0, 871)


def test_snapshot_isolated_between_slots():
    slab, kz, positions = _slab()
    provider = _provider(
        slab, kz, positions, slot=1, positions_present=list(range(864, 873))
    )
    with pytest.raises(RuntimeError, match="does not cover the resumed prefix"):
        snapshot_from_slot(provider, _binding(), 3, 871)


def test_snapshot_needs_no_payload_when_the_cut_is_aligned():
    slab, kz, positions = _slab()
    provider = SimpleNamespace(_pd_raw_tail=kz, _pd_raw_positions=positions)
    snapshot = snapshot_from_slot(provider, _binding(), -1, 864)
    assert snapshot.window_logical_regions == (-1, -1)
    assert snapshot.pending_k.abs().sum() == 0


def test_snapshot_rejects_a_negative_slot_for_a_nonzero_resume():
    slab, kz, positions = _slab()
    provider = SimpleNamespace(_pd_raw_tail=kz, _pd_raw_positions=positions)
    with pytest.raises(ValueError, match="raw-tail slot"):
        snapshot_from_slot(provider, _binding(), -1, 871)


def test_local_tail_slot_keeps_slot_zero():
    # Slot 0 is a real slot: a truthiness test would fold it into "no payload"
    # and a nonzero-resume request would fail its tag check.
    assert _local_tail_slot(SimpleNamespace(raw_tail_local_slot=0)) == 0
    assert _local_tail_slot(SimpleNamespace(raw_tail_local_slot=47)) == 47
    assert _local_tail_slot(SimpleNamespace(raw_tail_local_slot=-1)) == -1
    assert _local_tail_slot(None) == -1
    # A metadata object without the field (older peer) also imports nothing.
    assert _local_tail_slot(SimpleNamespace()) == -1


def test_snapshot_imports_from_slot_zero():
    slab, kz, positions = _slab()
    provider = _provider(
        slab, kz, positions, slot=0, positions_present=list(range(864, 873))
    )
    snapshot = snapshot_from_slot(provider, _binding(), 0, 871)
    expected = torch.tensor([float(p % ROWS) for p in range(864, 871)])
    assert torch.equal(snapshot.pending_k[0, :7, 0].float()[:, 0], expected)


def test_boundaries():
    assert step5_replay_backoff(3) == 2
    assert step5_replay_boundary(873, 3) == 871
    assert step5_replay_boundary(873, 1) == 873
    assert step5_replay_boundary(873, 0) == 873
    assert step5_replay_boundary(2, 3) == 0
    # Fallback cut: aligned, suffix stays inside replay + 7 tokens.
    assert step5_aligned_replay_boundary(873, 8) == 864
    assert 873 - step5_aligned_replay_boundary(873, 8) <= 8 + 7
    assert step5_aligned_replay_boundary(5, 8) == 0


def test_pool_sizing_follows_the_role():
    producer = _Config(role="kv_producer", max_num_seqs=32)
    assert raw_tail_rows(producer) == 16
    assert raw_tail_slots(producer) == 256

    consumer = _Config(role="kv_consumer", max_num_seqs=8)
    assert raw_tail_slots(consumer) == 4 * 8 + 16

    small = _Config(
        role="kv_producer",
        max_num_seqs=64,
        extra={
            "step5_dsa_paged_tail": True,
            "step5_region_replay": True,
            "step5_raw_tail_slots": 16,
        },
    )
    assert raw_tail_slots(small) == 64

    tuned = _Config(
        role="kv_producer",
        max_num_seqs=8,
        extra={
            "step5_dsa_paged_tail": True,
            "step5_region_replay": True,
            "step5_raw_tail_slots": 1,
        },
    )
    assert raw_tail_slots(tuned) == 8

    with pytest.raises(ValueError, match="step5_raw_tail_slots"):
        raw_tail_slots(
            _Config(
                role="kv_producer",
                extra={
                    "step5_dsa_paged_tail": True,
                    "step5_region_replay": True,
                    "step5_raw_tail_slots": "many",
                },
            )
        )

    disabled = _Config(extra={"step5_dsa_paged_tail": False})
    assert raw_tail_rows(disabled) == 0
    assert raw_tail_slots(disabled) == 0


def test_desc_ids_follow_each_peer_pool_order():
    stub = SimpleNamespace(
        _raw_tail_pools=[
            RawTailPool("l0", 0x1000, 8, raw_tail_bytes(ROWS)),
            RawTailPool("l1", 0x2000, 4, raw_tail_bytes(ROWS)),
        ],
        num_regions=3,
        num_blocks=10,
    )
    remote_tail = (
        30,  # 3 remote regions * 10 blocks
        (
            ("l1", 0x9000, 2, raw_tail_bytes(ROWS)),
            ("l0", 0xA000, 4, raw_tail_bytes(ROWS)),
        ),
    )
    local, remote = NixlBaseConnectorWorker.raw_tail_desc_ids(stub, 2, 1, remote_tail)
    assert local.tolist() == [30 + 0 + 2, 30 + 8 + 2]
    assert remote.tolist() == [30 + 2 + 1, 30 + 0 + 1]

    # A layer the stage does not own drops out of both lists.
    stage_only = (30, (("l0", 0xA000, 4, raw_tail_bytes(ROWS)),))
    local, remote = NixlBaseConnectorWorker.raw_tail_desc_ids(stub, 2, 1, stage_only)
    assert local.tolist() == [32]
    assert remote.tolist() == [31]

    with pytest.raises(ValueError, match="layout differs"):
        NixlBaseConnectorWorker.raw_tail_desc_ids(
            stub, 2, 1, (30, (("l0", 0xA000, 4, 8),))
        )
    with pytest.raises(ValueError, match="exceeds its pool"):
        NixlBaseConnectorWorker.raw_tail_desc_ids(stub, 2, 9, remote_tail)
    # -1 is the producer's "no tail" answer, so the read carries no payload.
    assert (
        NixlBaseConnectorWorker.raw_tail_desc_ids(stub, 2, -1, remote_tail)[0].size == 0
    )
    assert (
        NixlBaseConnectorWorker.raw_tail_desc_ids(stub, -1, 1, remote_tail)[0].size == 0
    )
    assert NixlBaseConnectorWorker.raw_tail_desc_ids(stub, 2, 1, None)[0].size == 0


def test_start_load_records_a_remote_receive(monkeypatch):
    """The consumer handoff only records a receive; the runner owns eager steps.

    The resumed forward is forced eager from ``_step5_state_resume_tokens`` in
    ``patch/enhancement/step5_handoff.py``, so ``start_load`` must not reach for
    runner-side state of its own.
    """
    from vllm_metax.models.step5 import pd_paged_tail

    # __init__ validates the whole Step5 PD config; this test covers the
    # receive bookkeeping only.
    monkeypatch.setattr(pd_paged_tail, "validate_config", lambda config: None)
    config = _Config(role="kv_consumer")
    config.scheduler_config.async_scheduling = False
    config.speculative_config = None

    handoff = PagedTailHandoff(config, [])
    request = SimpleNamespace(
        local_block_ids=[[1, 2, 3]],
        state_resume_tokens=871,
        state_transfer_tokens=871,
    )
    handoff.start_load(SimpleNamespace(reqs_to_recv={"req-0": request}))

    assert handoff.waiting == {"req-0": 871}
    assert handoff.waiting_blocks == {"req-0": ((1, 2, 3),)}
    assert handoff.waiting_meta["req-0"] is request

    handoff.finished(set(), {"req-0"})
    assert handoff.waiting == {}
    assert handoff.waiting_blocks == {}
    assert handoff.waiting_meta == {}
