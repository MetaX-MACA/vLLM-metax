# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP mapping computation for NIXL KV cache transfers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    TransferTopology,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MambaSpec

# ======================================================================
# Data structures
# ======================================================================


@dataclass(frozen=True)
class ReadSpec:
    """Specification for a single remote block read operation."""

    remote_rank: int
    local_block_ids: BlockIds
    remote_block_ids: BlockIds


def _is_attention_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, AttentionSpec)


def _is_ssm_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, MambaSpec)


@dataclass(frozen=True)
class TPMapping:
    """Complete local-to-remote TP mapping for one remote engine.

    Generated once per remote engine during handshake.
    """

    # Remote TP ranks that this local rank reads from, per group.
    # Position = local piece index.
    source_ranks_per_group: tuple[tuple[int, ...], ...]

    # Superset of all source ranks (union of all groups).
    all_source_ranks: tuple[int, ...]

    # Maps each source rank to its FA head slot index.
    rank_to_attention_slot: dict[int, int]

    # FA head offset factor for hetero-TP (D_TP > P_TP).
    rank_offset_factor: int


# ======================================================================
# TP mapping computation
# ======================================================================


def _split_region_geometry(meta, region: int, tp_size: int | None):
    """Validate explicit token-major geometry; sidecars/old peers are opaque."""
    geometries = getattr(meta, "region_kv_geometry", ())
    if not geometries:
        return None
    if len(geometries) != len(meta.block_lens):
        raise ValueError("Incomplete split region KV geometry")
    tokens, heads, head_bytes = geometries[region]
    if (tokens, heads, head_bytes) == (0, 0, 0):
        return None
    shards = meta.region_tp_shards[region]
    if (
        min(tokens, heads, head_bytes, shards) <= 0
        or tokens * heads * head_bytes != meta.block_lens[region]
        or (
            tp_size is not None
            and (
                min(tp_size, shards) <= 0
                or max(tp_size, shards) % min(tp_size, shards)
                or heads != max(1, shards // tp_size)
            )
        )
    ):
        raise ValueError("Inconsistent split region token/head geometry")
    return tokens, heads, head_bytes


def match_split_regions(
    local,
    remote,
    *,
    local_tp_size: int | None = None,
    remote_tp_size: int | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """Match a producer stage by global alias, not region order or group ID.

    Returns (local region, remote region, local group, remote group). Main
    KV may merge whole producer head groups when both peers declare their
    geometry and TP sizes. Opaque sidecars and older metadata retain strict
    whole-page matching. The caller checks coverage across ALL P stages.
    """
    if (local_tp_size is None) != (remote_tp_size is None):
        raise ValueError("Both split region TP sizes must be supplied together")
    if (
        local_tp_size is not None
        and remote_tp_size is not None
        and min(local_tp_size, remote_tp_size) <= 0
    ):
        raise ValueError("Invalid split region TP sizes")

    def aliases(meta):
        if getattr(meta, "transfer_layout", None) == "step5_blnhc":
            # 0.33 records the page pitch as region_block_strides;
            # page_strides is the 0.27 name and stays empty here.
            strides = getattr(meta, "page_strides", ()) or getattr(
                meta, "region_block_strides", ()
            )
            if len(strides) != len(meta.block_lens) or any(
                stride < length or length <= 0
                for stride, length in zip(strides, meta.block_lens, strict=False)
            ):
                raise ValueError("Invalid BLNHC transfer page strides")
        if not (
            len(meta.region_alias_groups)
            == len(meta.region_manifest)
            == len(meta.region_tp_shards)
            == len(meta.block_lens)
            == len(meta.kv_caches_base_addr)
        ):
            raise ValueError("Incomplete split region ownership metadata")
        result = {}
        for region, entries in enumerate(meta.region_alias_groups):
            name, groups, page_bytes = meta.region_manifest[region]
            if (
                not entries
                or page_bytes <= 0
                or meta.block_lens[region] != page_bytes
                or set(name.split("|")) != {alias for alias, _ in entries}
                or set(groups) != {group for _, group in entries}
            ):
                raise ValueError("Inconsistent split region aliases/page size")
            for alias, group in entries:
                if alias in result or group < 0:
                    raise ValueError("Ambiguous split region alias/group")
                result[alias] = (region, group)
        return result

    local_aliases, remote_aliases = aliases(local), aliases(remote)
    matches = set()
    for alias, (remote_region, remote_group) in remote_aliases.items():
        if alias not in local_aliases:
            raise ValueError(f"Unknown producer region: {alias}")
        local_region, local_group = local_aliases[alias]
        local_geometry = _split_region_geometry(local, local_region, local_tp_size)
        remote_geometry = _split_region_geometry(remote, remote_region, remote_tp_size)
        explicit = bool(
            getattr(local, "region_kv_geometry", ())
            and getattr(remote, "region_kv_geometry", ())
        )
        if local.region_tp_shards[local_region] != remote.region_tp_shards[
            remote_region
        ] or (explicit and (local_geometry is None) != (remote_geometry is None)):
            raise ValueError(f"Split region geometry/shards differ: {alias}")
        if explicit and local_geometry is not None and local_tp_size is not None:
            local_tokens, local_heads, local_head_bytes = local_geometry
            remote_tokens, remote_heads, remote_head_bytes = remote_geometry
            if (
                local_tokens != remote_tokens
                or local_head_bytes != remote_head_bytes
                or local_heads < remote_heads
                or local_heads % remote_heads
            ):
                raise ValueError(
                    f"Unsupported split region token/head merge geometry: {alias}"
                )
        elif local.block_lens[local_region] != remote.block_lens[remote_region]:
            raise ValueError(f"Split region geometry/shards differ: {alias}")
        matches.add((local_region, remote_region, local_group, remote_group))
    return tuple(sorted(matches))


def split_region_chunk(
    local,
    remote,
    local_region: int,
    remote_region: int,
    *,
    local_tp_size: int,
    remote_tp_size: int,
) -> tuple[int, int] | None:
    """Return receive byte offset/piece count, or skip this producer rank.

    Pieces are complete producer pages. For a multi-head destination they
    must be interleaved by token after READ completion, rather than written
    directly to the destination's token-major KV page. Opaque sidecars come
    only from the same canonical producer replica as the first KV piece.
    """
    if (
        min(local_tp_size, remote_tp_size) <= 0
        or max(local_tp_size, remote_tp_size) % min(local_tp_size, remote_tp_size)
        or not 0 <= local.tp_rank < local_tp_size
        or not 0 <= remote.tp_rank < remote_tp_size
    ):
        raise ValueError("Invalid split region TP rank/size")
    canonical = local.tp_rank * remote_tp_size // local_tp_size
    local_geometry = _split_region_geometry(local, local_region, local_tp_size)
    remote_geometry = _split_region_geometry(remote, remote_region, remote_tp_size)
    if local_geometry is None or remote_geometry is None:
        if (
            local.block_lens[local_region] != remote.block_lens[remote_region]
            or local.region_tp_shards[local_region]
            != remote.region_tp_shards[remote_region]
        ):
            raise ValueError("Opaque split regions require equal page geometry")
        return (0, 1) if remote.tp_rank == canonical else None
    tokens, local_heads, head_bytes = local_geometry
    remote_tokens, remote_heads, remote_head_bytes = remote_geometry
    shards = local.region_tp_shards[local_region]
    if (
        shards != remote.region_tp_shards[remote_region]
        or tokens != remote_tokens
        or head_bytes != remote_head_bytes
        or local_heads < remote_heads
        or local_heads % remote_heads
    ):
        raise ValueError("Unsupported split region head-group geometry")
    pieces = local_heads // remote_heads
    replica_stride = max(1, remote_tp_size // shards)
    rank_delta = remote.tp_rank - canonical
    if rank_delta < 0 or rank_delta % replica_stride:
        return None
    piece = rank_delta // replica_stride
    if piece >= pieces:
        return None
    return piece * remote.block_lens[remote_region], pieces


def split_region_descriptor_ids(
    matches,
    local_blocks,
    remote_blocks,
    local_capacity,
    remote_capacity,
    prompt_blocks,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair prompt pages, preserving clipped SWA suffixes and spare D slots.

    Never use the end of D's allocation as the prompt end: speculative
    lookahead may allocate additional pages beyond it.
    """
    if min(local_capacity, remote_capacity, prompt_blocks) <= 0:
        raise ValueError("Invalid split transfer page capacity/prompt length")
    # Convert each scheduler group once, rather than once per K/V/sidecar
    # region. Keep int64 until range checks have proved that the NIXL signed
    # int32 descriptor indices cannot overflow.
    local_arrays: dict[int, np.ndarray] = {}
    remote_arrays: dict[int, np.ndarray] = {}
    page_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    local_parts: list[np.ndarray] = []
    remote_parts: list[np.ndarray] = []
    max_index = np.iinfo(np.int32).max

    def block_array(blocks) -> np.ndarray:
        array = np.asarray(blocks)
        if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
            raise ValueError("Split KV block IDs must be one-dimensional integers")
        return np.asarray(array, dtype=np.int64)

    for local_region, remote_region, local_group, remote_group in matches:
        if not (
            0 <= local_group < len(local_blocks)
            and 0 <= remote_group < len(remote_blocks)
        ):
            raise ValueError("Missing scheduler block group")
        group_pair = (local_group, remote_group)
        if group_pair not in page_pairs:
            if local_group not in local_arrays:
                local_arrays[local_group] = block_array(
                    local_blocks[local_group][:prompt_blocks]
                )
            if remote_group not in remote_arrays:
                remote_arrays[remote_group] = block_array(remote_blocks[remote_group])
            dst = local_arrays[local_group]
            src = remote_arrays[remote_group]
            if dst.size != prompt_blocks or src.size > prompt_blocks:
                raise ValueError("Incomplete destination prompt or oversized source")
            # Producer clips leading null SWA pages; preserve their logical
            # offset, and ignore speculative spare pages after prompt_blocks.
            start = prompt_blocks - src.size
            if np.any(dst[:start]):
                raise ValueError("Producer omitted live destination prefix pages")
            dst = dst[start:]
            live = dst != 0
            invalid = live & (
                (dst < 0)
                | (dst >= local_capacity)
                | (src <= 0)
                | (src >= remote_capacity)
            )
            if np.any(invalid):
                index = int(np.flatnonzero(invalid)[0])
                raise ValueError(
                    "Null/out-of-range split KV page: "
                    f"groups={local_group}/{remote_group}, "
                    f"logical_page={start + index}/{prompt_blocks}, "
                    f"pages={dst[index]}/{src[index]}, "
                    f"capacities={local_capacity}/{remote_capacity}"
                )
            page_pairs[group_pair] = (dst[live], src[live])
        dst, src = page_pairs[group_pair]
        if not dst.size:
            continue
        local_offset = local_region * local_capacity
        remote_offset = remote_region * remote_capacity
        if (
            local_offset < 0
            or remote_offset < 0
            or local_offset + int(dst.max()) > max_index
            or remote_offset + int(src.max()) > max_index
        ):
            raise ValueError("Split KV descriptor index exceeds NIXL int32 range")
        local_parts.append(local_offset + dst)
        remote_parts.append(remote_offset + src)

    if not local_parts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    local_ids = np.concatenate(local_parts)
    remote_ids = np.concatenate(remote_parts)
    # Pooled aliases may select the same local descriptor repeatedly. Dedup
    # using its first occurrence, exactly like the old insertion-ordered dict,
    # while rejecting a second, different remote source for that destination.
    _, first, inverse = np.unique(local_ids, return_index=True, return_inverse=True)
    if first.size != local_ids.size:
        if np.any(remote_ids != remote_ids[first][inverse]):
            raise ValueError("Conflicting pooled-region destination writes")
        first.sort()
        local_ids = local_ids[first]
        remote_ids = remote_ids[first]
    return (
        np.ascontiguousarray(local_ids, dtype=np.int32),
        np.ascontiguousarray(remote_ids, dtype=np.int32),
    )


def compute_split_kv_tp_mapping(
    *,
    tp_rank: int,
    tp_size: int,
    remote_tp_size: int,
    region_tp_shards: tuple[int, ...],
    num_groups: int,
) -> TPMapping:
    """Find producer ranks needed by all split KV regions and sidecars.

    A destination may merge complete head groups from multiple producer
    ranks. Replicated heads are read once; opaque sidecars use the canonical
    source. The READ planner filters this union with ``split_region_chunk``.
    Slicing a producer's multi-head page remains unsupported.
    """
    if (
        min(tp_size, remote_tp_size, num_groups) <= 0
        or not 0 <= tp_rank < tp_size
        or max(tp_size, remote_tp_size) % min(tp_size, remote_tp_size)
        or not region_tp_shards
    ):
        raise ValueError("Invalid split-KV TP geometry")
    source = tp_rank * remote_tp_size // tp_size
    sources = {source}
    for shards in region_tp_shards:
        if shards < 0:
            raise ValueError("Negative split-KV logical shard count")
        if shards == 0:
            if tp_size == remote_tp_size:
                continue
            raise NotImplementedError(
                "Heterogeneous split KV requires declared logical shards"
            )
        if any(
            max(size, shards) % min(size, shards) for size in (tp_size, remote_tp_size)
        ):
            raise ValueError("Split KV heads and TP sizes must divide each other")
        local_heads = max(1, shards // tp_size)
        remote_heads = max(1, shards // remote_tp_size)
        if local_heads < remote_heads or local_heads % remote_heads:
            raise NotImplementedError(
                "Split KV cannot slice a producer multi-head page; "
                "use equal TP or merge complete producer head groups"
            )
        pieces = local_heads // remote_heads
        replica_stride = max(1, remote_tp_size // shards)
        sources.update(source + piece * replica_stride for piece in range(pieces))
    all_sources = tuple(sorted(sources))
    if all_sources[-1] >= remote_tp_size:
        raise ValueError("Split KV source rank is outside the producer TP group")
    return TPMapping(
        source_ranks_per_group=(all_sources,) * num_groups,
        all_source_ranks=all_sources,
        rank_to_attention_slot={rank: slot for slot, rank in enumerate(all_sources)},
        rank_offset_factor=0,
    )


def compute_tp_mapping(
    transfer_topology: TransferTopology,
    remote_tp_size: int,
    group_spec_types: tuple[type[KVCacheSpec], ...],
) -> TPMapping:
    """Build the complete local-to-remote TP mapping.

    Computes source ranks, head slot assignments, and the rank offset
    factor in a single pass.
    """
    tp_rank = transfer_topology.tp_rank
    tp_size = transfer_topology.tp_size
    total_num_kv_heads = transfer_topology.total_num_kv_heads
    # --- Attention source ranks ---
    if transfer_topology.is_mla or tp_size >= remote_tp_size:
        # D (local TP) > P (remote TP): multiple local ranks read different chunks from
        # *one* remote rank, corresponding to different kv heads.
        # For MLA, we only need one remote since cache is duplicated. When P TP=k*TP k,
        # this will spread mla ranks to read from remote k*tp_rank.
        attn_ranks = [tp_rank * remote_tp_size // tp_size]
    else:
        # P (remote TP) > D (local TP): one local rank
        # reads from multiple remote ranks.
        # GQA dedup: when K < remote_tp_size, several remote ranks
        # hold the same KV head.  np.unique keeps only the first
        # rank per unique head so we don't issue redundant reads.
        abs_tp = remote_tp_size // tp_size
        start = tp_rank * abs_tp
        heads = np.arange(start, start + abs_tp) * total_num_kv_heads // remote_tp_size
        _, unique_idx = np.unique(heads, return_index=True)
        attn_ranks = (start + np.sort(unique_idx)).tolist()

    # --- SSM source ranks ---
    has_ssm = any(_is_ssm_spec(t) for t in group_spec_types)
    if has_ssm:
        if tp_size < remote_tp_size:
            abs_tp = remote_tp_size // tp_size
            ssm_ranks = list(range(tp_rank * abs_tp, (tp_rank + 1) * abs_tp))
        else:
            ssm_ranks = list(attn_ranks)
    else:
        ssm_ranks = []

    all_ranks = sorted(set(attn_ranks) | set(ssm_ranks))

    # --- Per-group ordered source ranks ---
    source_ranks_per_group = tuple(
        tuple(ssm_ranks) if _is_ssm_spec(t) else tuple(attn_ranks)
        for t in group_spec_types
    )

    # --- Attention head slots ---
    head_to_slot: dict[int, int] = {}
    for i, r in enumerate(attn_ranks):
        head_to_slot[r * total_num_kv_heads // remote_tp_size] = i
    rank_to_attention_slot = {
        r: head_to_slot.get(r * total_num_kv_heads // remote_tp_size, 0)
        for r in all_ranks
    }

    # --- Rank offset factor ---
    if transfer_topology.is_mla or tp_size <= remote_tp_size:
        # We don't index into remote for reading, no offset needed.
        rank_offset_factor = 0
    elif tp_size > total_num_kv_heads:
        local_head = tp_rank * total_num_kv_heads // tp_size
        p_start = attn_ranks[0] * total_num_kv_heads // remote_tp_size
        rank_offset_factor = local_head - p_start
    else:
        # D TP > P TP: we index into remote to read different heads depending on rank.
        rank_offset_factor = tp_rank % (tp_size // remote_tp_size)

    return TPMapping(
        source_ranks_per_group=source_ranks_per_group,
        all_source_ranks=tuple(all_ranks),
        rank_to_attention_slot=rank_to_attention_slot,
        rank_offset_factor=rank_offset_factor,
    )
