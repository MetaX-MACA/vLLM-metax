# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Committed CSA state for NIXL handoff.

The open CSA region's raw rows travel in per-request slot buffers, not in
page-owned rings: one 16-row slab per (request, layer) holds the last two
regions plus their position tags, and the slot lease follows the request's KV
block lease. A slot-sized payload costs 16 KiB per layer instead of 16 KiB per
KV page, which is what made the page-owned ring unaffordable (see
``docs/20261108_pd_mm_replay/step6_per_request_raw_tail.md``). Region replay
imports closed summaries plus that payload and recomputes only the local-MTP
backoff (K-1), not a whole CSA region; a request without a slot falls back to
the region-aligned replay.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

from vllm_metax.distributed.kv_transfer.contract import connector_owns_paged_tail
from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
    RAW_TAIL_REGION_ROWS,
    raw_tail_bytes,
    raw_tail_rows,
    raw_tail_slots,
)

from .pd_transfer import (
    STATE_VERSION,
    CSABatchStateTracker,
    Step5DSATransferSnapshot,
    restore_dsa_request,
)

logger = init_logger(__name__)


def raw_tail_views(slab: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split one request slot into K/Z rows and position tags.

    A slot is ``[K rows | Z rows | position tags]``: one NIXL region per layer,
    so a request's tail travels as a single page and the tags cannot be
    registered separately.
    """
    rows = int(rows)
    page_bytes = raw_tail_bytes(rows)
    if (
        slab.dtype is not torch.uint8
        or slab.dim() != 2
        or slab.shape[1] != page_bytes
        or not slab.is_contiguous()
    ):
        raise ValueError("PD raw tail slab has an unexpected layout")
    blocks = int(slab.shape[0])
    kz = slab.view(torch.bfloat16).as_strided(
        (blocks, 2, rows, 256), (page_bytes // 2, rows * 256, 256, 1)
    )
    positions = slab.view(torch.int64)[:, (2 * rows * 256 * 2) // 8 :]
    return kz, positions


def enabled(config) -> bool:
    transfer = config.kv_transfer_config
    return bool(
        transfer is not None
        and transfer.kv_connector_extra_config.get("step5_dsa_paged_tail", False)
    )


def producer_prefix_cache_enabled(config) -> bool:
    """A producer rebuilds request-owned CSA state after a local cache hit."""
    transfer = config.kv_transfer_config
    return bool(
        enabled(config)
        and transfer.kv_role == "kv_producer"
        and config.cache_config.enable_prefix_caching
    )


_STEP_MTP_MODEL_TYPES = ("step5", "step5_vl", "step5_mtp", "step3p5_mtp")


def uses_step_mtp(spec) -> bool:
    """Recognize Step draft configurations across vLLM releases."""
    if spec is None:
        return False
    if getattr(spec, "method", None) != "mtp":
        return False
    draft = getattr(spec, "draft_model_config", None)
    model_type = getattr(getattr(draft, "hf_config", None), "model_type", None)
    if model_type in _STEP_MTP_MODEL_TYPES:
        return True
    for name in ("use_step_mtp", "use_step3p5_mtp"):
        predicate = getattr(spec, name, None)
        if callable(predicate) and predicate():
            return True
    return False


def validate_config(config) -> None:
    from vllm.config.compilation import CUDAGraphMode

    from .fake_prefill import enabled as fake_enabled, validate_config as validate_fake

    # Fake initialization is a prompt replay, not a remote committed-state
    # handoff. Its fixed-K async support does not relax real PD restrictions.
    if fake_enabled(config):
        validate_fake(config)
        return

    # vLLM 0.33 forbids Step5 on Model Runner V1, so the handoff is installed on
    # the V2 runner (patch/models/step5_handoff.py); nothing to gate here.

    transfer = config.kv_transfer_config
    spec = config.speculative_config
    from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
        step5_local_mtp_enabled,
        step5_region_replay_enabled,
        step5_replay_backoff,
    )

    region_replay = step5_region_replay_enabled(config)
    local_mtp = step5_local_mtp_enabled(config)
    if region_replay:
        k = spec.num_speculative_tokens if local_mtp and spec is not None else 0
        # K-1 normally, but a request without a raw-tail slot falls back to the
        # region-aligned replay, so the budget must fit that whole region too.
        need = max(step5_replay_backoff(k), RAW_TAIL_REGION_ROWS + 7)
        if config.scheduler_config.max_num_batched_tokens < need:
            raise ValueError(
                f"Step5 region replay requires max_num_batched_tokens >= {need}"
            )
    async_scheduling = config.scheduler_config.async_scheduling
    async_opt_in = transfer.kv_connector_extra_config.get("step5_async", False) or (
        spec is not None
        and transfer.kv_connector_extra_config.get("step5_async_mtp", False)
    )
    if async_scheduling and (transfer.kv_role != "kv_consumer" or not async_opt_in):
        raise NotImplementedError(
            "Step5 async PD requires an opt-in consumer (step5_async=true; "
            "step5_async_mtp=true is also accepted for MTP consumers)"
        )
    if spec is not None:
        if (
            not uses_step_mtp(spec)
            or not 1 <= spec.num_speculative_tokens <= 3
            or spec.uses_dynamic_speculative_decoding()
            or (
                async_scheduling
                and getattr(spec, "disable_padded_drafter_batch", False)
            )
        ):
            raise NotImplementedError(
                "Step5 PD MTP requires fixed K=1..3, Step MTP, "
                "paged CSA and padded drafter batches for async scheduling"
            )
    if config.cache_config.enable_prefix_caching:
        if transfer.kv_role != "kv_producer":
            raise ValueError("Step5 PD prefix caching is supported only on kv_producer")
        if not region_replay or async_scheduling or spec is not None:
            raise ValueError(
                "Step5 PD producer prefix caching requires step5_region_replay=true, "
                "synchronous scheduling and producer MTP disabled"
            )
        # Region replay exposes its KV/summary writes to torch.compile. The
        # common producer check below still requires CUDA graphs to be disabled.
        block_size = config.cache_config.block_size
        if block_size is None or block_size <= 0 or block_size % 8:
            raise ValueError(
                "Step5 PD producer prefix caching requires a positive block_size "
                "divisible by the 8-token CSA region"
            )
        from vllm import envs as vllm_envs

        if getattr(vllm_envs, "VLLM_PREFIX_CACHE_RETENTION_INTERVAL", None) is not None:
            # Sparse SWA checkpointing currently retains the usual N-1 replay
            # boundary, not necessarily the earlier N-block_size boundary.
            raise ValueError(
                "Step5 PD producer prefix caching requires dense prefix retention; "
                "unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL"
            )
    if (
        not enabled(config)
        or not connector_owns_paged_tail(config)
        or transfer.kv_buffer_device != "cuda"
        or transfer.kv_connector_extra_config.get("bidirectional_kv_xfer", False)
        or (
            config.parallel_config.pipeline_parallel_size != 1
            and transfer.kv_role != "kv_producer"
        )
        or getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "prefill_context_parallel_size", 1) != 1
        # Region replay exports KV, summaries, and the raw-tail ring. Those
        # writes are mutated arguments of the DSA custom op, so a producer can
        # stay compiled with CUDA graphs disabled. The connector's
        # compute-stream fence still precedes publication. A consumer restores
        # outside the model graph, then replays K-1 tokens in place.
        or (
            not config.model_config.enforce_eager
            and transfer.kv_role != "kv_consumer"
            and (
                not region_replay
                or config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            )
        )
        or transfer.kv_load_failure_policy != "fail"
        or transfer.enable_permute_local_kv
    ):
        raise ValueError(
            "Step5 PD bring-up requires Step5NixlConnector or "
            "Step5MooncakeConnector with step5_dsa_paged_tail=true, "
            "CUDA buffers, D PP=1, DCP=PCP=1, "
            "eager producer or region replay with producer CUDA graphs disabled, "
            "request-slot CSA, kv_load_failure_policy=fail, "
            "no consumer prefix cache/bidirectional transfers/local KV permutation"
        )


@dataclass(frozen=True)
class _LocalMTPCache:
    group: int
    name: str
    cache: torch.Tensor
    # HMA may share a backing pool across groups, never their allocated pages.
    shared_groups: tuple[int, ...]
    # 只有尾段这 retained_blocks 个槽是「本请求仍拥有的 draft 窗口」。
    # SWA 组的位置表会保留窗口外的历史 block id，那些页已被释放并可能被
    # 重新分配给别的请求，不能当成所有权参与比对/清零。
    retained_blocks: int = 0


def _cache_byte_range(cache):
    # nbytes is not the address span for a strided view. Be conservative when
    # rejecting unsupported overlaps; do not overlook padding between rows.
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(cache.shape, cache.stride())
    )
    return cache.data_ptr(), cache.data_ptr() + span * cache.element_size()


def _split_page_geometry(cache):
    if cache.ndim != 5 or cache.shape[0] != 2 or not cache.is_contiguous():
        return None
    return (
        cache.data_ptr(),
        cache.shape[1],
        cache.stride(0) * cache.element_size(),
        cache.stride(1) * cache.element_size(),
    )


def _local_mtp_caches(config, kv_cache_config):
    from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
        step5_is_private_mtp_layer,
        step5_local_mtp_enabled,
    )
    from vllm.v1.kv_cache_interface import (
        SlidingWindowSpec,
        UniformTypeKVCacheSpecs,
    )

    if (
        not step5_local_mtp_enabled(config)
        or config.kv_transfer_config.kv_role != "kv_consumer"
        or config.speculative_config is None
    ):
        return []
    context = config.compilation_config.static_forward_context
    all_caches, private = [], []
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            layer = context[name]
            cache = layer.kv_cache
            if isinstance(cache, torch.Tensor) and cache.numel():
                all_caches.append((group_id, name, cache))
            if not step5_is_private_mtp_layer(config, name) or hasattr(
                layer, "get_kv_cache_transfer_sidecars"
            ):
                continue
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            # The attention backend validates KV dtype (including FP8).
            # Local MTP only requires owned, contiguous split-KV pages.
            if (
                not isinstance(spec, SlidingWindowSpec)
                or spec.sliding_window <= 0
                or not isinstance(cache, torch.Tensor)
                or cache.ndim != 5
                or cache.shape[0] != 2
                or cache.shape[1] == 0
                or cache.shape[2] != spec.block_size
                or not cache.is_contiguous()
            ):
                shape = tuple(cache.shape) if isinstance(cache, torch.Tensor) else None
                dtype = cache.dtype if isinstance(cache, torch.Tensor) else None
                contiguous = (
                    cache.is_contiguous() if isinstance(cache, torch.Tensor) else None
                )
                raise ValueError(
                    "Step5 local MTP requires contiguous split-KV SWA draft pages: "
                    f"layer={name}, group={group_id}, "
                    f"spec={type(spec).__name__}, "
                    f"block={getattr(spec, 'block_size', None)}, "
                    f"shape={shape}, dtype={dtype}, contiguous={contiguous}"
                )
            private.append((group_id, name, cache))
    if len(private) < config.speculative_config.num_speculative_tokens:
        raise ValueError("Step5 local MTP is missing draft attention KV caches")
    result = []
    for group_id, name, cache in private:
        start, end = _cache_byte_range(cache)
        shared_groups = {group_id}
        for other_group, other_name, other in all_caches:
            if other_name == name or other.device != cache.device:
                continue
            other_start, other_end = _cache_byte_range(other)
            if not (start < other_end and other_start < end):
                continue
            # VLLM 0.33 may describe two overlays with separate tensor descriptors.
            # Only identical K/V page lanes let us compare their block IDs directly.
            if group_id == other_group or (
                _split_page_geometry(cache) != _split_page_geometry(other)
            ):
                raise ValueError(
                    "Step5 local MTP has an unsupported KV alias: "
                    f"layer={name}, group={group_id}, "
                    f"other_layer={other_name}, other_group={other_group}; "
                    "only declared cross-group HMA split-page sharing is supported"
                )
            shared_groups.add(other_group)
        # SWA 保留窗口（窗口 + draft re-prefill 额外保留）换算成调度块数。
        # 位置表按调度块编号，因此用 cache_config.block_size，而不是 spec 的块大小。
        scheduler_block_size = config.cache_config.block_size or spec.block_size
        retained_blocks = cdiv(spec.retained_window_size(), scheduler_block_size) + 1
        result.append(
            _LocalMTPCache(
                group_id,
                name,
                cache,
                tuple(sorted(shared_groups)),
                retained_blocks,
            )
        )
    return result


def initialize_local_mtp_kv(
    caches, block_groups, *, current_block_groups=None, other_block_groups=()
) -> None:
    """Cold-start only owned draft pages; target KV is never modified.

    Zero history is an approximate drafter prefix, NOT a reconstructed one.
    Target verification still sees the full imported prefix. New prompt rows
    and generated rows progressively replace this finite SWA history.
    """
    if not caches:
        return
    current = block_groups if current_block_groups is None else current_block_groups
    others = tuple(other_block_groups)
    plans = []
    for entry in caches:
        group, cache = entry.group, entry.cache
        # P0：只取窗口尾段。位置表里的老 id 可能早已被回收并重新分配给别人，
        # 把它们当所有权去比对会误判（也会在通过校验后清零别人的 KV）。
        table = block_groups[group]
        if entry.retained_blocks > 0:
            table = table[-entry.retained_blocks :]
        pages = sorted({page for page in table})
        if any(page < 0 or page >= cache.shape[1] for page in pages):
            raise ValueError("Step5 local MTP received an invalid draft page")
        pages = [page for page in pages if page != 0]
        logger.debug(
            "Step5 local MTP init: layer=%s group=%s retained_blocks=%d pages=%d "
            "(table_len=%d)",
            entry.name,
            group,
            entry.retained_blocks,
            len(pages),
            len(block_groups[group]),
        )
        owned = set(pages)
        skipped: set[int] = set()
        for shared_group in entry.shared_groups:
            tables = [(f"other#{index}", table) for index, table in enumerate(others)]
            if shared_group != group:
                tables.append(("current", current))
            for label, table in tables:
                # P2：只与对方的活跃窗口比较。位置表同样保留窗口外的历史 block id，
                # 那些页早已释放、可能已分配给本请求；拿整张表求交会把历史 id 当成
                # "别人正占着"，产生大量假阳性（实测 1 万余次里尾段命中为 0）。
                other_blocks = table[shared_group]
                if entry.retained_blocks > 0:
                    other_blocks = other_blocks[-entry.retained_blocks :]
                conflict = owned.intersection(other_blocks)
                if conflict:
                    # Live target KV still owns these pages. Draft history is an
                    # approximation (target verification sees the imported
                    # prefix), so keep the ring away from pages another owner
                    # holds instead of clearing someone else's KV or aborting
                    # the engine.
                    skipped.update(conflict)
                    logger.warning_once(
                        "Step5 local MTP keeps %d draft pages untouched: "
                        "layer=%s group=%s other_group=%s keeper=%s first_page=%s "
                        "draft_pages=%d owner_pages=%d",
                        len(conflict),
                        entry.name,
                        group,
                        shared_group,
                        label,
                        min(conflict),
                        len(pages),
                        len(table[shared_group]),
                    )
        if skipped:
            pages = [page for page in pages if page not in skipped]
        plans.append((cache, pages))
    # Validate every layer before writing any of them: a late conflict must not
    # leave an earlier draft/main shared pool partially cleared.
    for cache, pages in plans:
        if pages:
            ids = torch.tensor(pages, device=cache.device, dtype=torch.int64)
            target = cache
            if cache.dtype.is_floating_point and cache.element_size() == 1:
                # torch has no float8 index_fill kernel; zero the byte view.
                target = cache.view(torch.uint8)
            target.index_fill_(1, ids, 0)


def create_handoff(config, kv_cache_config, handoff_cls=None):
    """Build the paged-tail state handoff for a Step5 PD connector.

    ``handoff_cls`` lets a transport adapt the completion metadata (Mooncake
    nests its recv requests per remote engine) without forking the model-side
    snapshot/restore logic.
    """
    private_mtp_caches = _local_mtp_caches(config, kv_cache_config)
    providers = []
    seen = set()
    for provider in config.compilation_config.static_forward_context.values():
        if not getattr(provider, "_pd_enabled", False) or id(provider) in seen:
            continue
        seen.add(id(provider))
        groups = [
            i
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
            if provider.main_layer_name in group.layer_names
        ]
        if len(groups) != 1:
            raise ValueError("PD summary owner must belong to exactly one KV group")
        provider._pd_group_id = groups[0]
        provider._pd_registered = True
        providers.append(provider)
    if not providers and config.kv_transfer_config.kv_role != "kv_producer":
        raise RuntimeError("Step5 PD handoff has no registered state providers")
    if len({p.main_layer_name for p in providers}) != len(providers):
        raise RuntimeError("Multiple Step5 state providers share the same KV owner")
    # ``PagedTailHandoff`` is defined below this factory.
    handoff = (PagedTailHandoff if handoff_cls is None else handoff_cls)(
        config, providers
    )
    handoff.local_mtp_caches = private_mtp_caches
    return handoff


@triton.jit
def _capture_tail(
    K,
    Z,
    Raw,
    Positions,
    SlotMap,
    RowRegion,
    RowSlot,
    TokenPos,
    MaxPos,
    StrideK: tl.constexpr,
    StrideZ: tl.constexpr,
    PageStride: tl.constexpr,
    PosStride: tl.constexpr,
    D: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0)
    physical_region = tl.load(RowRegion + row)
    if physical_region < 0:
        return
    slot = tl.load(RowSlot + row)
    if slot < 0:
        return
    # Per-request slot assigned by the scheduler's raw-tail pool; -1 means the
    # request fell back to the region-aligned replay and carries no tail.
    raw_slot = tl.load(SlotMap + slot)
    if raw_slot < 0:
        return
    pos = tl.load(TokenPos + row).to(tl.int64)
    last = tl.load(MaxPos + slot).to(tl.int64)
    # Only the request's final TAIL positions of this step write. The ring is
    # request-scoped, not page-scoped: rows from different pages of one chunk
    # share `pos % TAIL`, so a per-page window would let two rows race for one
    # slot (positions 9 and 25 both land on 9 when TAIL is 16). Anchoring at the
    # request's last position leaves exactly TAIL consecutive positions, which
    # are distinct modulo TAIL.
    if pos <= last - TAIL:
        return
    off = pos % TAIL
    dims = tl.arange(0, D)
    dest = raw_slot.to(tl.int64) * PageStride + off * D + dims
    tl.store(Raw + dest, tl.load(K + row.to(tl.int64) * StrideK + dims))
    tl.store(Raw + dest + TAIL * D, tl.load(Z + row.to(tl.int64) * StrideZ + dims))
    tl.store(Positions + raw_slot.to(tl.int64) * PosStride + off, pos)


def capture(state, layer, index_k, index_z, live_tokens: int) -> None:
    raw = getattr(layer, "pd_raw_tail", None)
    if (
        raw is None
        or live_tokens == 0
        or not getattr(layer, "pd_capture_enabled", True)
    ):
        return
    slots = getattr(state, "pd_raw_slots", None)
    if slots is None:
        raise RuntimeError("PD raw tail has no request-slot map")
    # P is prefill-only (max_tokens=1), even when its drafter is configured.
    # A provisional-capable state is safe here only with no verifier requests.
    if state.provisional and state.pd_num_verifier_requests != 0:
        raise RuntimeError("PD raw tail cannot capture speculative/unkeyed rows")
    _capture_tail[(live_tokens,)](
        index_k,
        index_z,
        raw,
        layer.pd_raw_positions,
        slots,
        state.row_region,
        state.row_req,
        state.pd_token_positions,
        state.step_max_pos,
        index_k.stride(0),
        index_z.stride(0),
        raw.stride(0),
        layer.pd_raw_positions.stride(0),
        state.proxy_dim,
        raw.shape[2],
        num_warps=4,
    )


def _local_tail_slot(meta) -> int:
    """The decoder's payload slot for a request; ``-1`` imports nothing.

    Slot ``0`` is a real slot, so the sentinel is compared, never truth-tested:
    ``0 or -1`` would silently turn the first slot into "no payload" and the
    request would fail its tag check for a nonzero resume.
    """
    if meta is None:
        return -1
    return int(getattr(meta, "raw_tail_local_slot", -1))


def snapshot_from_slot(provider, binding, slot: int, resume_at: int):
    """Build the small pending window at the actual first D query position.

    ``slot`` is this peer's copy of the producer's raw-tail payload. The rows
    are selected by their position tags, not by a block-table lookup, because
    the payload is request-scoped rather than page-scoped.
    """
    if resume_at <= 0:
        raise ValueError("An empty prefix needs no CSA restoration")
    n = resume_at
    home = (n - 1) // 8
    pending_k = torch.zeros_like(binding.layer.pending_k[0])
    pending_z = torch.zeros_like(binding.layer.pending_z[0])
    windows = (-1, -1)
    rows = n % 8
    if rows:
        # A region-aligned cut needs no payload; any other cut is served by the
        # request's imported slot, never by a block-table lookup.
        if slot is None or int(slot) < 0:
            raise ValueError("A nonzero resume requires an imported raw-tail slot")
        slot = int(slot)
        base = n - rows
        expected = torch.arange(
            base, n, device=provider._pd_raw_positions.device, dtype=torch.int64
        )
        offsets = expected % provider._pd_raw_positions.shape[1]
        actual = provider._pd_raw_positions[slot, offsets]
        if not torch.equal(actual, expected):
            raise RuntimeError(
                "Received raw tail does not cover the resumed prefix: "
                f"owner={binding.owner}, resume_at={n}, slot={slot}, "
                f"tail_rows={provider._pd_raw_positions.shape[1]}, "
                f"expected={expected.tolist()}, actual={actual.tolist()}"
            )
        pending_k[0, :rows, 0].copy_(provider._pd_raw_tail[slot, 0, offsets])
        pending_z[0, :rows, 0].copy_(provider._pd_raw_tail[slot, 1, offsets])
        windows = (home, -1)
    return Step5DSATransferSnapshot(
        version=STATE_VERSION,
        owner=binding.owner,
        computed_tokens=n,
        block_size=binding.block_size,
        region_size=8,
        proxy_dim=binding.state.proxy_dim,
        window_logical_regions=windows,
        home_logical_region=home,
        current_window=0,
        last_start=n - 1,
        summary_pages=binding.summary_pages.new_empty(
            (0, binding.summary_pages.shape[1])
        ),
        pending_k=pending_k,
        pending_z=pending_z,
        summary_mode="registered_pages",
    )


class PagedTailHandoff:
    """Restore immediately before the first resumed model forward, after READ.

    The open region's raw rows ride in per-request slots: on the producer the
    scheduler leases a slot per admitted request and the capture kernel writes
    it; on the consumer the READ lands in a local slot that this handoff leases
    until the restore. No page-owned rings.
    """

    def __init__(self, config, providers):
        validate_config(config)
        self.providers = {p.main_layer_name: p for p in providers}
        self._csa_batch = CSABatchStateTracker()
        self.waiting: dict[str, int] = {}
        self.waiting_blocks: dict[str, tuple[tuple[int, ...], ...]] = {}
        # Consumer: the received payload's request metadata, whose
        # ``raw_tail_local_slot`` is assigned with the READ descriptors.
        self.waiting_meta: dict[str, object] = {}
        self.ready: set[str] = set()
        self.local_mtp_caches = []
        from vllm_metax.distributed.kv_transfer.step5_nixl.metadata import (
            step5_region_replay_enabled,
        )

        transfer = config.kv_transfer_config
        self.region_replay = step5_region_replay_enabled(config)
        self.producer = transfer.kv_role == "kv_producer"
        self.tail_rows = raw_tail_rows(config)
        # Producer: scheduler-assigned request -> raw-tail slot, refreshed each
        # step from the connector metadata.
        self._producer_slots: dict[str, int] = {}
        # Consumer: local pool, sized for this peer by ``raw_tail_slots``.
        pool = raw_tail_slots(config) if self.tail_rows else 0
        self._slot_count = pool
        self._slot_leases: dict[str, int] = {}
        self._free_slots = list(range(pool))
        self.async_mtp = bool(
            config.scheduler_config.async_scheduling
            and config.speculative_config is not None
        )

    # -- raw-tail slot leases ---------------------------------------------

    def acquire_local_slot(self, req_id: str) -> int:
        """Lease this worker's payload copy for the READ destination.

        The scheduler has already committed this request to the ``K-1`` resume,
        so an exhausted consumer pool is a wiring error rather than a reason to
        change the boundary: fail closed instead of importing a wrong prefix.
        """
        if not self.tail_rows:
            return -1
        slot = self._slot_leases.get(req_id)
        if slot is not None:
            return slot
        if not self._free_slots:
            raise RuntimeError(
                f"Step5 raw-tail slot pool is exhausted ({self._slot_count} slots)"
            )
        slot = self._free_slots.pop()
        self._slot_leases[req_id] = slot
        return slot

    def release_local_slot(self, req_id: str) -> None:
        slot = self._slot_leases.pop(req_id, None)
        if slot is not None:
            self._free_slots.append(slot)

    def update_producer_slots(self, metadata) -> None:
        # The scheduler publishes a full snapshot for this batch.
        self._producer_slots = dict(metadata.reqs_raw_tail_slot)

    def start_load(self, metadata) -> None:
        for req_id, req in metadata.reqs_to_recv.items():
            if not any(req.local_block_ids):
                continue  # Aborted/unallocated request: core sends release notification.
            if req.state_resume_tokens is None:
                raise RuntimeError(
                    "Step5 remote receive lacks committed-boundary metadata"
                )
            if self.region_replay and (
                req.state_resume_tokens <= 0
                or req.state_transfer_tokens != req.state_resume_tokens
            ):
                raise RuntimeError("Step5 region replay received an invalid boundary")
            if req_id in self.waiting:
                raise RuntimeError("Duplicate in-flight Step5 state receive")
            self.waiting[req_id] = req.state_resume_tokens
            # The READ destination slot is assigned with this step's
            # descriptors, after this hook runs; keep the request and read it
            # back at restore time.
            self.waiting_meta[req_id] = req
            # Keep the READ destination, not a mutable runner page table that
            # later queued steps may extend or replace before the first replay.
            self.waiting_blocks[req_id] = tuple(
                tuple(group) for group in req.local_block_ids
            )

    def finished(self, received, retired) -> None:
        for req_id in retired:
            self.waiting.pop(req_id, None)
            self.waiting_blocks.pop(req_id, None)
            self.waiting_meta.pop(req_id, None)
            self.release_local_slot(req_id)
            self._producer_slots.pop(req_id, None)
            self.ready.discard(req_id)
        # Core NIXL completion covers ALL registered regions, not just K/V.
        self.ready.update(req_id for req_id in received if req_id in self.waiting)

    def requests_reset(self, req_ids) -> None:
        self._csa_batch.forget(req_ids)
        for req_id in req_ids:
            self.waiting.pop(req_id, None)
            self.waiting_blocks.pop(req_id, None)
            self.waiting_meta.pop(req_id, None)
            self.release_local_slot(req_id)
            self._producer_slots.pop(req_id, None)
            self.ready.discard(req_id)

    def before_forward(
        self, requests, batch_indices, computed_tokens, *, all_batch_indices=None
    ) -> None:
        layout = batch_indices if all_batch_indices is None else all_batch_indices
        self._csa_batch.remap(self.providers.values(), layout)
        if self.producer:
            self._publish_slot_map(layout)
            return
        for req_id, rank in batch_indices.items():
            if req_id not in self.waiting:
                continue
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Step5 PD restore must run outside model CUDA graph capture"
                )
            if req_id not in self.ready:
                raise RuntimeError(
                    "Step5 request scheduled before KV transfer completion"
                )
            if self.async_mtp and getattr(
                requests[req_id], "prev_num_draft_len", False
            ):
                raise RuntimeError(
                    "Step5 PD state must be restored during prompt replay, "
                    "before any draft acceptance correction"
                )
            n = int(computed_tokens[rank])
            if n != self.waiting[req_id]:
                raise RuntimeError(
                    "Step5 resumed query differs from agreed committed boundary"
                )
            blocks = self.waiting_blocks[req_id]
            for entry in self.local_mtp_caches:
                group = entry.group
                current = requests[req_id].block_ids[group][: len(blocks[group])]
                if tuple(current) != blocks[group]:
                    raise RuntimeError(
                        "Step5 local MTP page ownership changed before initialization"
                    )
            for provider in self.providers.values():
                group = provider._pd_group_id
                count = (n + provider._kv_cache_block_size - 1) // (
                    provider._kv_cache_block_size
                )
                if (
                    tuple(requests[req_id].block_ids[group][:count])
                    != blocks[group][:count]
                ):
                    raise RuntimeError(
                        "Step5 READ destination changed before state restore"
                    )
            initialize_local_mtp_kv(
                self.local_mtp_caches,
                blocks,
                current_block_groups=requests[req_id].block_ids,
                other_block_groups=[
                    request.block_ids
                    for other_id, request in requests.items()
                    if other_id != req_id
                ]
                + [
                    table
                    for other_id, table in self.waiting_blocks.items()
                    if other_id != req_id and other_id not in requests
                ],
            )
            if n:
                slot = _local_tail_slot(self.waiting_meta.get(req_id))
                logger.debug(
                    "Step5 PD resume: req=%s resume=%d raw_tail_slot=%d rows=%d",
                    req_id,
                    n,
                    slot,
                    n % 8,
                )
                self._restore(blocks, n, rank, slot)
            del self.waiting[req_id]
            del self.waiting_blocks[req_id]
            self.waiting_meta.pop(req_id, None)
            self.release_local_slot(req_id)
            self.ready.remove(req_id)

    def _publish_slot_map(self, layout) -> None:
        """Point each live CSA request slot at its raw-tail slot (-1 = none)."""
        if not self.tail_rows:
            return
        states = {}
        for provider in self.providers.values():
            binding = provider.get_pd_transfer_binding(for_restore=True)
            states[id(binding.state)] = binding.state
        for state in states.values():
            map_tensor = getattr(state, "pd_raw_slots", None)
            if map_tensor is None:
                raise RuntimeError("PD raw tail has no request-slot map")
            sources = [-1] * int(map_tensor.numel())
            for req_id, rank in layout.items():
                source = self._producer_slots.get(req_id, -1)
                if 0 <= rank < len(sources):
                    sources[rank] = source
            map_tensor.copy_(
                torch.tensor(sources, dtype=map_tensor.dtype, device=map_tensor.device)
            )

    def _restore(self, block_groups, n, rank, local_slot):
        bindings, snapshots, tables = {}, {}, {}
        for owner, provider in self.providers.items():
            group = provider._pd_group_id
            blocks = block_groups[group]
            # Incoming pages belong exclusively to this request (prefix cache
            # is disabled). Keep their received payloads. The batch tracker has
            # already cleared the new request's local carried state.
            provider.release_kv_cache_side_storage(blocks)
            binding = provider.get_pd_transfer_binding(for_restore=True)
            bindings[owner] = binding
            tables[owner] = blocks
            snapshots[owner] = snapshot_from_slot(provider, binding, local_slot, n)
        restore_dsa_request(
            bindings,
            snapshots,
            block_ids=tables,
            request_slot=rank,
            registered_summaries_received=True,
        )
        if self.region_replay:
            # READs still move whole KV pages. A cut inside a page can import
            # summaries from P's replay suffix. Invalidate those future regions
            # before D recomputes them; never clear the retained prefix regions.
            for owner, provider in self.providers.items():
                binding = bindings[owner]
                page_index, token_offset = divmod(n, binding.block_size)
                if token_offset:
                    page = int(tables[owner][page_index])
                    region_offset = token_offset // binding.state.region_size
                    provider._budget_only_cache.mean_cache[page, region_offset:].view(
                        torch.uint8
                    ).zero_()
        # Restoration and the subsequent graph are ordered on the model stream.
