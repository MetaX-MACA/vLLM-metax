# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager PD state primitives and standalone snapshot lifecycle utilities.

The active page-sidecar protocol in pd_paged_tail uses the restore primitives
with locally reconstructed snapshots, and the core NIXL page lease. It does
not use Step5PDLifecycle or send these snapshot objects over the network.
Standalone exports own their tensors and contain logical window IDs, never
producer physical page/slot IDs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch


STATE_VERSION = 3  # Pending tensors include the indexer-head axis.


@dataclass(frozen=True)
class Step5DSATransferBinding:
    owner: str
    summary_pages: torch.Tensor
    state: Any
    layer: Any
    block_size: int

    def validate(self, *, for_restore: bool = False) -> None:
        state = self.state
        if state is None or self.layer is None:
            raise RuntimeError("CSA request_slot state must be initialized before PD")
        if state.provisional and not for_restore:
            raise NotImplementedError("DSA PD speculative state is import-only")
        if state.window != 2 or state.region_size != 8:
            raise NotImplementedError("Unsupported CSA window/region geometry")
        if self.block_size != state.spp * state.region_size:
            raise ValueError("Owner block size and summary region geometry disagree")
        pages = self.summary_pages
        if (
            pages.ndim != 2
            or pages.dtype != torch.uint8
            or pages.shape[0] != state.num_pages
            or not pages.is_contiguous()
        ):
            raise ValueError("Expected contiguous byte summary pages [blocks, bytes]")
        if state.num_kv_heads != 1:
            raise NotImplementedError("Step5 PD currently requires one indexer K head")
        expected = (
            state.n_req_slots,
            state.window,
            state.region_size,
            state.num_kv_heads,
            state.proxy_dim,
        )
        for tensor in (self.layer.pending_k, self.layer.pending_z):
            if (
                tuple(tensor.shape) != expected
                or not tensor.is_contiguous()
                or tensor.dtype != torch.bfloat16
                or tensor.device != pages.device
            ):
                raise ValueError("Unsupported CSA pending tensor layout/dtype/device")
        if pages.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DSA PD snapshots must execute outside CUDA graphs")


@dataclass(frozen=True)
class Step5DSATransferSnapshot:
    version: int
    owner: str
    computed_tokens: int
    block_size: int
    region_size: int
    proxy_dim: int
    window_logical_regions: tuple[int, int]
    home_logical_region: int
    current_window: int
    last_start: int
    summary_pages: torch.Tensor
    pending_k: torch.Tensor
    pending_z: torch.Tensor
    summary_mode: str = "inline"

    def tensors(self) -> dict[str, torch.Tensor]:
        """Payload buffers to register; keep this snapshot alive until ACK."""
        payloads = {
            "pending_k": self.pending_k,
            "pending_z": self.pending_z,
        }
        if self.summary_mode == "inline":
            payloads["summary_pages"] = self.summary_pages
        elif self.summary_mode != "registered_pages":
            raise ValueError("Unknown DSA summary transfer mode")
        return payloads

    def metadata(self) -> dict[str, Any]:
        """Address-free schema; transport supplies addresses separately."""
        return {
            "version": self.version,
            "owner": self.owner,
            "computed_tokens": self.computed_tokens,
            "block_size": self.block_size,
            "region_size": self.region_size,
            "proxy_dim": self.proxy_dim,
            "window_logical_regions": list(self.window_logical_regions),
            "home_logical_region": self.home_logical_region,
            "current_window": self.current_window,
            "last_start": self.last_start,
            "summary_mode": self.summary_mode,
            "tensors": {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in self.tensors().items()
            },
        }


def _pages(
    blocks: Sequence[int], count: int, capacity: int, device: torch.device
) -> torch.Tensor:
    if len(blocks) < count:
        raise ValueError("Block table is shorter than the computed prefix")
    selected = [int(block) for block in blocks[:count]]
    # Block 0 is padding, not a transferable request page.
    if len(set(selected)) != count or any(b <= 0 or b >= capacity for b in selected):
        raise ValueError("Request pages must be unique, non-null and in range")
    return torch.tensor(selected, dtype=torch.long, device=device)


@torch.inference_mode()
def export_dsa_request(
    binding: Step5DSATransferBinding,
    *,
    block_ids: Sequence[int],
    request_slot: int | None,
    computed_tokens: int,
    include_summary: bool = True,
) -> Step5DSATransferSnapshot:
    """Snapshot one layer after its committed forward has finished.

    block_ids is the full logical-prefix table, not just a cached suffix.
    request_slot is the request's current batch position. No draft rows allowed.
    Caller must order this operation after model writes on the current stream.
    """
    binding.validate()
    state, layer = binding.state, binding.layer
    if computed_tokens <= 0:
        raise ValueError("Cannot export an empty computed prefix")
    count = math.ceil(computed_tokens / binding.block_size)
    pages = _pages(block_ids, count, state.num_pages, binding.summary_pages.device)
    pending_k = torch.zeros_like(layer.pending_k[0])
    pending_z = torch.zeros_like(layer.pending_z[0])
    windows = [-1, -1]
    current_window = 0
    last_start = computed_tokens - 1
    home = (computed_tokens - 1) // state.region_size

    if computed_tokens % state.region_size:
        if request_slot is None or not 0 <= request_slot < state.n_req_slots:
            raise ValueError("An incomplete region requires its CSA batch slot")
        slot = request_slot
        if int(state.last_pos[slot]) != computed_tokens - 1:
            raise ValueError("CSA state is not at the requested committed prefix")
        current_window = int(state.cur_win[slot])
        last_start = int(state.last_start[slot])
        if int(state.home_L[slot]) != home or not 0 <= last_start < computed_tokens:
            raise ValueError("CSA position history disagrees with computed prefix")
        if current_window not in (0, 1):
            raise ValueError("Invalid CSA window index")
        seen = state.win_seen0.view(-1, 2)[slot]
        physical = state.win_region.view(-1, 2)[slot]
        page_index, region_offset = divmod(home, state.spp)
        expected_region = int(block_ids[page_index]) * state.spp + region_offset
        if (
            int(seen[current_window]) != 1
            or int(physical[current_window]) != expected_region
        ):
            raise ValueError("Tail window is not owned by this request's page")
        # Only the committed prefix of the open window is persistent state.
        # Do not export stale rows, closed-window bytes, or producer slot IDs.
        rows = computed_tokens % state.region_size
        windows[current_window] = home
        pending_k[current_window, :rows].copy_(
            layer.pending_k[slot, current_window, :rows]
        )
        pending_z[current_window, :rows].copy_(
            layer.pending_z[slot, current_window, :rows]
        )

    return Step5DSATransferSnapshot(
        version=STATE_VERSION,
        owner=binding.owner,
        computed_tokens=computed_tokens,
        block_size=binding.block_size,
        region_size=state.region_size,
        proxy_dim=state.proxy_dim,
        window_logical_regions=(windows[0], windows[1]),
        home_logical_region=home,
        current_window=current_window,
        last_start=last_start,
        summary_pages=(
            binding.summary_pages.index_select(0, pages)
            if include_summary
            else binding.summary_pages.new_empty((0, binding.summary_pages.shape[1]))
        ),
        pending_k=pending_k,
        pending_z=pending_z,
        summary_mode="inline" if include_summary else "registered_pages",
    )


@torch.inference_mode()
def restore_dsa_request(
    bindings: Mapping[str, Step5DSATransferBinding],
    snapshots: Mapping[str, Step5DSATransferSnapshot],
    *,
    block_ids: Mapping[str, Sequence[int]],
    request_slot: int,
    registered_summaries_received: bool = False,
) -> None:
    """Restore all layers, then publish shared slot metadata.

    Caller must reserve destination pages/slot and wait for all NIXL reads
    before invoking this. Execute immediately before the resumed forward, on
    its stream, outside graphs. Do not report receive completion beforehand.
    This is not a slot allocator or a scheduler hook.
    """
    if (
        not bindings
        or bindings.keys() != snapshots.keys()
        or bindings.keys() != block_ids.keys()
    ):
        raise ValueError("Every DSA layer must have one payload and destination table")
    if len({snapshot.computed_tokens for snapshot in snapshots.values()}) != 1:
        raise ValueError("DSA layers disagree on the committed token boundary")
    if len({binding.summary_pages.device for binding in bindings.values()}) != 1:
        raise ValueError("One PD worker must restore on one device")
    plans = []
    shared_states: dict[int, tuple[Any, tuple[Any, ...], torch.Tensor]] = {}
    for name, binding in bindings.items():
        # The snapshot is a COMMITTED prefix; the receiving request-slot
        # engine may subsequently verify drafts. Never export a provisional
        # window as a committed snapshot (export retains the stricter check).
        binding.validate(for_restore=True)
        snapshot = snapshots[name]
        state = binding.state
        if snapshot.version != STATE_VERSION or snapshot.owner != binding.owner:
            raise ValueError("DSA PD schema/owner mismatch")
        if (
            snapshot.block_size != binding.block_size
            or snapshot.region_size != state.region_size
            or snapshot.proxy_dim != state.proxy_dim
            or snapshot.computed_tokens <= 0
        ):
            raise ValueError("DSA PD geometry mismatch")
        if not 0 <= request_slot < state.n_req_slots:
            raise ValueError("Destination batch slot out of range")
        if int(state.last_pos[request_slot]) >= 0:
            raise RuntimeError("Destination CSA slot is live; reserve an unused slot")
        count = math.ceil(snapshot.computed_tokens / binding.block_size)
        if snapshot.summary_mode not in ("inline", "registered_pages"):
            raise ValueError("Unknown DSA summary transfer mode")
        if (
            snapshot.summary_mode == "registered_pages"
            and not registered_summaries_received
        ):
            raise RuntimeError("Registered summary READ must complete before restore")
        pages = _pages(
            block_ids[name], count, state.num_pages, binding.summary_pages.device
        )
        expected_shapes = {
            "summary_pages": (
                count if snapshot.summary_mode == "inline" else 0,
                binding.summary_pages.shape[1],
            ),
            "pending_k": tuple(binding.layer.pending_k.shape[1:]),
            "pending_z": tuple(binding.layer.pending_z.shape[1:]),
        }
        tensors = {"summary_pages": snapshot.summary_pages, **snapshot.tensors()}
        for field, tensor in tensors.items():
            dtype = torch.uint8 if field == "summary_pages" else torch.bfloat16
            if (
                tuple(tensor.shape) != expected_shapes[field]
                or tensor.dtype != dtype
                or tensor.device != binding.summary_pages.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Invalid received tensor {name}/{field}")
        n = snapshot.computed_tokens
        home = (n - 1) // state.region_size
        if (
            snapshot.home_logical_region != home
            or snapshot.current_window not in (0, 1)
            or not 0 <= snapshot.last_start < n
        ):
            raise ValueError("Invalid received position history")
        expected_windows = [-1, -1]
        if n % state.region_size:
            expected_windows[snapshot.current_window] = home
        if tuple(expected_windows) != snapshot.window_logical_regions:
            raise ValueError("Invalid received tail window claims")
        dst_regions = []
        for logical in expected_windows:
            if logical < 0:
                dst_regions.append(-1)
            else:
                page_index, offset = divmod(logical, state.spp)
                dst_regions.append(
                    int(block_ids[name][page_index]) * state.spp + offset
                )
        fields = (
            n,
            snapshot.last_start,
            home,
            snapshot.current_window,
            snapshot.window_logical_regions,
            tuple(dst_regions),
        )
        previous = shared_states.get(id(state))
        if previous is not None and previous[1] != fields:
            raise ValueError("Layers disagree on shared CSA destination metadata")
        regions = torch.tensor(
            dst_regions, device=state.win_region.device, dtype=state.win_region.dtype
        )
        # A destination page must not overlap another live request's tail.
        for region in dst_regions:
            if region >= 0 and bool((state.win_region == region).any()):
                raise RuntimeError(
                    "Destination tail region still has a live/stale slot claim"
                )
        shared_states[id(state)] = (state, fields, regions)
        plans.append((binding, snapshot, pages))

    # Validation is complete for ALL layers before any destination is modified.
    for binding, snapshot, pages in plans:
        if snapshot.summary_mode == "inline":
            binding.summary_pages.index_copy_(0, pages, snapshot.summary_pages)
        binding.layer.pending_k[request_slot].copy_(snapshot.pending_k)
        binding.layer.pending_z[request_slot].copy_(snapshot.pending_z)
    for state, fields, regions in shared_states.values():
        n, start, home, window, _logical_regions, _ = fields
        section = slice(request_slot * 2, request_slot * 2 + 2)
        state.win_region[section].copy_(regions)
        state.win_seen0[section].copy_((regions >= 0).to(state.win_seen0.dtype))
        state.home_L[request_slot] = home
        state.cur_win[request_slot] = window
        state.last_start[request_slot] = start
        state.last_pos[request_slot] = n - 1


class CSABatchStateTracker:
    """Keep request-owned carried rows aligned with upstream's batch-slot CSA.

    Used only by Step5 PD/fake connectors. Reordering runs on the model stream
    before replay; tensor storage captured by the graph never changes. A stable
    batch submits no copies and reads no GPU scalars.
    """

    def __init__(self):
        self._layouts = {}
        self._invalidated = set()

    def forget(self, req_ids):
        self._invalidated.update(req_ids)

    @torch.inference_mode()
    def remap(self, providers, batch_indices):
        layout = dict(batch_indices)
        if len(set(layout.values())) != len(layout):
            raise ValueError("CSA batch indices must be unique")
        groups: dict[int, tuple[Any, dict[int, Any]]] = {}
        for provider in providers:
            binding = provider.get_pd_transfer_binding(for_restore=True)
            state, layers = groups.setdefault(id(binding.state), (binding.state, {}))
            layers[id(binding.layer)] = binding.layer
        for key, (state, layers) in groups.items():
            if any(i < 0 or i >= state.n_req_slots for i in layout.values()):
                raise ValueError("CSA request index exceeds state capacity")
            previous = self._layouts.get(key)
            if previous == layout and not self._invalidated.intersection(layout):
                continue
            previous = previous or {}
            sources = [-1] * state.n_req_slots
            for req_id, dest in layout.items():
                if req_id not in self._invalidated:
                    sources[dest] = previous.get(req_id, -1)
            device = state.last_pos.device
            source = torch.tensor(sources, dtype=torch.long, device=device)
            missing = source < 0
            source = source.clamp_min(0)

            def move(tensor, fill, windows=False):
                view = (
                    tensor.view(state.n_req_slots, state.window) if windows else tensor
                )
                # Gather all sources before overwriting destinations (cycles allowed).
                copied = view.index_select(0, source)
                mask = missing.view((-1,) + (1,) * (view.ndim - 1))
                copied.masked_fill_(mask, fill)
                view.copy_(copied)

            for name, fill in (
                ("home_L", -1),
                ("cur_win", 0),
                ("last_start", 1 << 30),
                ("last_pos", -1),
            ):
                move(getattr(state, name), fill)
            move(state.win_region, -1, windows=True)
            move(state.win_seen0, 0, windows=True)
            for layer in layers.values():
                move(layer.pending_k, 0)
                move(layer.pending_z, 0)
            self._layouts[key] = layout.copy()
        self._invalidated.clear()


@dataclass(frozen=True)
class Step5PDRequestKey:
    """Generation is a transfer nonce, not a reusable scheduler request ID."""

    request_id: str
    generation: str

    def __post_init__(self) -> None:
        if not self.request_id or not self.generation:
            raise ValueError("PD requires a non-empty request ID and generation")


@dataclass
class _SourceLease:
    snapshots: dict[str, Step5DSATransferSnapshot]
    expires_at: float
    copy_event: Any
    acknowledged: bool = False
    expired: bool = False


@dataclass
class _ReceiveTransaction:
    bindings: dict[str, Step5DSATransferBinding]
    snapshots: dict[str, Step5DSATransferSnapshot]
    block_ids: dict[str, tuple[int, ...]]
    request_slot: int
    completed: set[str]
    phase: str = "reading"
    restore_event: Any = None


class Step5PDLifecycle:
    """Bounded eager handoff ledger, called on the model worker thread only.

    This is intentionally independent of the transport. A connector adapter
    must supply generation-aware completion/ACKs and hold the owner's KV page
    lease. Transport threads must enqueue completions, not mutate this ledger.
    It does NOT reserve slots against the CSA GPU planner or install scheduler
    hooks. Callers must supply that reservation before queue_receive().

    Expiry/cancellation never frees buffers while a peer might still READ them.
    Keep this object alive until all NIXL handles have quiesced at shutdown.
    """

    COMPONENTS = frozenset(("main_kv", "summary", "tail"))

    def __init__(self, *, max_requests: int, max_payload_bytes: int) -> None:
        if max_requests <= 0 or max_payload_bytes <= 0:
            raise ValueError("PD staging requires a positive explicit memory budget")
        self.max_requests = max_requests
        self.max_payload_bytes = max_payload_bytes
        self.sources: dict[Step5PDRequestKey, _SourceLease] = {}
        self.receives: dict[Step5PDRequestKey, _ReceiveTransaction] = {}

    @staticmethod
    def _payload_bytes(snapshots: Mapping[str, Step5DSATransferSnapshot]) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for snapshot in snapshots.values()
            for tensor in snapshot.tensors().values()
        )

    def _admit(
        self,
        key: Step5PDRequestKey,
        snapshots: Mapping[str, Step5DSATransferSnapshot],
    ) -> None:
        existing = [*self.sources, *self.receives]
        if any(other.request_id == key.request_id for other in existing):
            raise RuntimeError("Request ID still has a live PD generation")
        if len(existing) >= self.max_requests:
            raise RuntimeError("PD staging request budget exhausted")
        records: list[_SourceLease | _ReceiveTransaction] = [
            *self.sources.values(),
            *self.receives.values(),
        ]
        size = self._payload_bytes(snapshots)
        size += sum(self._payload_bytes(record.snapshots) for record in records)
        if size > self.max_payload_bytes:
            raise RuntimeError("PD staging payload budget exhausted")
        if not snapshots or len({s.computed_tokens for s in snapshots.values()}) != 1:
            raise ValueError("All DSA layers must describe one committed prefix")

    @staticmethod
    def _event_done(event: Any) -> bool:
        return event is None or bool(event.query())

    def hold_source(
        self,
        key: Step5PDRequestKey,
        snapshots: Mapping[str, Step5DSATransferSnapshot],
        *,
        expires_at: float,
        copy_event: Any = None,
    ) -> None:
        """Adopt immutable snapshots before source request state is removed.

        GPU callers MUST record copy_event after all snapshot copies. Main KV
        and registered summary pages remain owned by the scheduler's page lease.
        Budget checks here are admission checks, not GPU memory profiling.
        """
        self._admit(key, snapshots)
        if not math.isfinite(expires_at):
            raise ValueError("A source lease needs a finite deadline")
        if copy_event is None and any(
            snapshot.pending_k.is_cuda for snapshot in snapshots.values()
        ):
            raise ValueError("GPU snapshots require a recorded copy completion event")
        self.sources[key] = _SourceLease(dict(snapshots), expires_at, copy_event)

    def source_ready(self, key: Step5PDRequestKey) -> bool:
        lease = self.sources[key]
        return not lease.expired and self._event_done(lease.copy_event)

    def renew_source(self, key: Step5PDRequestKey, *, expires_at: float) -> None:
        lease = self.sources[key]
        if lease.expired or not math.isfinite(expires_at):
            raise ValueError(
                "Cannot renew an expired lease or use a non-finite deadline"
            )
        lease.expires_at = max(lease.expires_at, expires_at)

    def acknowledge_source(self, key: Step5PDRequestKey) -> None:
        """Only after the peer finished ALL main/summary/tail READs."""
        self.sources[key].acknowledged = True

    def expired_sources(self, *, now: float) -> set[Step5PDRequestKey]:
        expired = set()
        for key, lease in self.sources.items():
            if now >= lease.expires_at:
                lease.expired = True
                expired.add(key)
        return expired

    def release_source(
        self, key: Step5PDRequestKey, *, transport_quiesced: bool = False
    ) -> bool:
        """No TTL-only free: require an all-payload ACK or verified quiescence."""
        lease = self.sources[key]
        if not (lease.acknowledged or transport_quiesced):
            raise RuntimeError("Cannot release a snapshot still readable by a peer")
        if not self._event_done(lease.copy_event):
            return False
        del self.sources[key]
        return True

    def queue_receive(
        self,
        key: Step5PDRequestKey,
        *,
        bindings: Mapping[str, Step5DSATransferBinding],
        snapshots: Mapping[str, Step5DSATransferSnapshot],
        block_ids: Mapping[str, Sequence[int]],
        request_slot: int,
        resume_at: int,
    ) -> None:
        """Take ownership of receive buffers and an externally reserved slot.

        resume_at is the ACTUAL first query position after scheduler adjustment,
        not the prompt length. N -> N-1 replay is not silently accepted.
        """
        self._admit(key, snapshots)
        if bindings.keys() != snapshots.keys() or bindings.keys() != block_ids.keys():
            raise ValueError("Every DSA owner requires buffers and a full block table")
        if any(s.computed_tokens != resume_at for s in snapshots.values()):
            raise ValueError(
                "PD committed boundary differs from first Decode query; "
                "last-token replay requires a matching earlier tail snapshot"
            )
        states = {id(binding.state) for binding in bindings.values()}
        for transaction in self.receives.values():
            other_states = {id(b.state) for b in transaction.bindings.values()}
            if transaction.request_slot == request_slot and states & other_states:
                raise RuntimeError(
                    "CSA destination slot already reserved for a receive"
                )
        self.receives[key] = _ReceiveTransaction(
            dict(bindings),
            dict(snapshots),
            {name: tuple(pages) for name, pages in block_ids.items()},
            request_slot,
            set(),
        )

    def component_received(self, key: Step5PDRequestKey, component: str) -> None:
        transaction = self.receives[key]
        if transaction.phase != "reading" or component not in self.COMPONENTS:
            raise ValueError("Unexpected PD component completion")
        transaction.completed.add(component)

    def restore(self, key: Step5PDRequestKey) -> None:
        """Run on the compute stream; never publish partial-layer success."""
        transaction = self.receives[key]
        if transaction.phase != "reading" or transaction.completed != self.COMPONENTS:
            raise RuntimeError("All three PD payloads must complete before restore")
        # Any validation/device failure is terminal. Retain all receive buffers
        # until the caller has drained handles and failed/retired the request.
        transaction.phase = "failed"
        restore_dsa_request(
            transaction.bindings,
            transaction.snapshots,
            block_ids=transaction.block_ids,
            request_slot=transaction.request_slot,
            registered_summaries_received=True,
        )
        devices = {b.summary_pages.device for b in transaction.bindings.values()}
        for device in devices:
            if device.type == "cuda":
                if len(devices) != 1:
                    raise ValueError("One PD worker must restore on one device")
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device))
                transaction.restore_event = event
        transaction.phase = "restoring"

    def receive_ready(self, key: Step5PDRequestKey) -> bool:
        transaction = self.receives[key]
        return transaction.phase == "restoring" and self._event_done(
            transaction.restore_event
        )

    def retire_receive(
        self, key: Step5PDRequestKey, *, transport_quiesced: bool
    ) -> None:
        """Call after first-forward consumption or a drained cancellation.

        Retiring the ledger entry does not retire the CSA slot itself.
        """
        transaction = self.receives[key]
        if not transport_quiesced or not self._event_done(transaction.restore_event):
            raise RuntimeError("Receive buffers are still in use")
        del self.receives[key]
