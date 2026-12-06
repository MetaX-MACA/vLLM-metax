# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pure layout helpers for the Step5/Mooncake runtime patch.

Kept separate from ``mooncake_step5`` so the address math can be unit-tested
without importing vLLM or installing the Mooncake transfer engine.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import torch

# Synthetic layer name used for the summary sidecar.  It must not collide with
# a real layer name, and both sides must register it identically so the
# connector can align it by (name, occurrence).
SUMMARY_LAYER_SUFFIX = ".sparse_summary_cache"


def is_step5_backends(backends: Iterable[type[Any]]) -> bool:
    """Whether the connector is running Step5's split-KV attention backend."""
    return any(
        getattr(backend, "is_step5_split_kv", False)
        or str(backend.get_name()).startswith("STEP5_")
        for backend in backends
    )


def split_cache_segments(
    cache: torch.Tensor,
    num_blocks: int,
    *,
    block_dim: int | None = None,
) -> list[tuple[int, int]]:
    """Split *cache* into ``(base_address, bytes_per_block)`` regions.

    Step5 stores K and V in an outer dimension::

        (2, num_blocks, block_size, num_kv_heads, head_size)

    The scheduler block dimension is 1.  The summary sidecar uses
    ``(1, num_blocks, allocated_bytes)``; its block dimension is also 1.
    Every other dimension that is at least one block wide and has an
    independent plane gets its own transfer region.
    """
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}.")

    element_size = cache.element_size()
    if block_dim is None:
        block_dims = [
            dim for dim in range(cache.ndim) if cache.shape[dim] == num_blocks
        ]
        if not block_dims:
            raise RuntimeError(
                "Cannot find the block dimension: "
                f"shape={tuple(cache.shape)}, num_blocks={num_blocks}."
            )
        block_dim = min(block_dims, key=lambda dim: cache.stride(dim))

    if block_dim < 0 or block_dim >= cache.ndim:
        raise ValueError(
            f"Invalid block_dim={block_dim} for shape={tuple(cache.shape)}."
        )
    if cache.shape[block_dim] != num_blocks:
        raise RuntimeError(
            "Block dimension does not match num_blocks: "
            f"shape={tuple(cache.shape)}, block_dim={block_dim}, "
            f"num_blocks={num_blocks}."
        )

    block_bytes = cache.stride(block_dim) * element_size
    if block_bytes <= 0:
        raise RuntimeError(f"Invalid block stride for shape={tuple(cache.shape)}.")

    outer_dims = [
        dim
        for dim in range(cache.ndim)
        if dim != block_dim
        and cache.shape[dim] > 1
        and cache.stride(dim) * element_size >= block_bytes
    ]
    if not outer_dims:
        return [(cache.data_ptr(), block_bytes)]

    outer_dim = outer_dims[0]
    segment_stride = cache.stride(outer_dim) * element_size
    if segment_stride % num_blocks != 0:
        raise RuntimeError(
            "Segment stride is not block-aligned: "
            f"segment_stride={segment_stride}, num_blocks={num_blocks}."
        )
    segment_block_bytes = segment_stride // num_blocks
    return [
        (cache.data_ptr() + index * segment_stride, segment_block_bytes)
        for index in range(cache.shape[outer_dim])
    ]


def kv_head_range(
    total_num_kv_heads: int,
    tp_size: int,
    tp_rank: int,
) -> tuple[int, int] | None:
    """Return the ``[start, end)`` KV-head range owned by one TP rank.

    vLLM partitions KV heads over TP ranks.  When there are more TP ranks
    than KV heads, the extra ranks replicate the same heads::

        replicas = tp_size // total_num_kv_heads
        shard = tp_rank // replicas

    When there are fewer TP ranks than KV heads, each rank owns several
    consecutive heads.  ``None`` means the head count and TP size are not
    compatible; callers then fall back to the upstream TP-ratio logic.
    """
    try:
        total = int(total_num_kv_heads)
        tp_size = int(tp_size)
        tp_rank = int(tp_rank)
    except (TypeError, ValueError):
        return None
    if total <= 0 or tp_size <= 0 or not 0 <= tp_rank < tp_size:
        return None

    if tp_size % total == 0:
        replicas = tp_size // total
        heads = 1
    elif total % tp_size == 0:
        replicas = 1
        heads = total // tp_size
    else:
        return None

    shard = tp_rank // replicas
    return shard * heads, (shard + 1) * heads


def plan_region_transfer(
    *,
    total_num_kv_heads: int,
    local_tp_size: int,
    local_tp_rank: int,
    remote_tp_size: int,
    remote_tp_rank: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    summary: bool = False,
    head_major: bool = False,
) -> tuple[bool, int, int, int] | None:
    """Plan one producer-region to consumer-region copy.

    Returns ``(should_transfer, src_offset, dst_offset, length)`` in bytes, or
    ``None`` when the KV-head layout cannot be determined and the upstream
    TP-ratio plan should be used.

    The main KV cache is sharded by KV head.  Producer and consumer may hold
    different head ranges (for example P TP4 / D TP8 with four KV heads:
    producer rank 0 owns head 0, consumer ranks 0 and 1 both own a replica of
    head 0).  Only the intersection of the two ranges is transferred, with
    offsets relative to each side's own registered region.

    The summary sidecar is *not* head-sharded: it is a whole-page replica and
    is transferred in full to every consumer replica.

    Step5's KV layout is token-major (``block_size`` before ``heads``), so a
    partial head slice is only contiguous when the rank owns exactly one KV
    head.  When the consumer owns more heads than the producer (D TP < P TP),
    each producer page is written as one contiguous *piece* into the consumer
    page.  The consumer restores token-major order after all pieces arrive.
    """
    local_len = int(local_kv_block_len)
    remote_len = int(remote_kv_block_len)
    if summary:
        if local_len != remote_len:
            raise ValueError(
                "Step5 summary sidecar region length mismatch: "
                f"local={local_len}, remote={remote_len}."
            )
        return True, 0, 0, local_len

    local_range = kv_head_range(total_num_kv_heads, local_tp_size, local_tp_rank)
    remote_range = kv_head_range(total_num_kv_heads, remote_tp_size, remote_tp_rank)
    if local_range is None or remote_range is None:
        return None

    local_start, local_end = local_range
    remote_start, remote_end = remote_range
    start = max(local_start, remote_start)
    end = min(local_end, remote_end)
    if start >= end:
        return False, 0, 0, 0

    local_heads = local_end - local_start
    remote_heads = remote_end - remote_start
    if local_len % local_heads or remote_len % remote_heads:
        raise ValueError(
            "Step5 KV region is not divisible by its KV head count: "
            f"local_len={local_len}, local_heads={local_heads}, "
            f"remote_len={remote_len}, remote_heads={remote_heads}."
        )
    local_head_bytes = local_len // local_heads
    remote_head_bytes = remote_len // remote_heads
    if local_head_bytes != remote_head_bytes:
        raise ValueError(
            "Step5 KV head byte size mismatch: "
            f"local={local_head_bytes}, remote={remote_head_bytes}, "
            f"local_tp={local_tp_size}/{local_tp_rank}, "
            f"remote_tp={remote_tp_size}/{remote_tp_rank}, "
            f"total_heads={total_num_kv_heads}."
        )

    if head_major:
        return (
            True,
            (start - local_start) * local_head_bytes,
            (start - remote_start) * remote_head_bytes,
            (end - start) * local_head_bytes,
        )

    if local_heads < remote_heads:
        # D has more heads per rank than P (D_TP < P_TP).  The producer page
        # holds one contiguous head; write it as one piece of the consumer
        # page.  The consumer merges the pieces back into token-major order
        # after every producer rank has finished.
        if remote_heads % local_heads:
            raise ValueError(
                "Step5 split-head transfer requires the consumer head count "
                "to be a multiple of the producer head count; got "
                f"local_heads={local_heads}, remote_heads={remote_heads}."
            )
        pieces = remote_heads // local_heads
        if remote_len != pieces * local_len:
            raise ValueError(
                "Step5 split-head page size mismatch: "
                f"local_len={local_len}, remote_len={remote_len}, "
                f"pieces={pieces}."
            )
        if not (remote_start <= local_start and local_end <= remote_end):
            raise ValueError(
                "Step5 split-head producer head range is not contained in "
                "the consumer range: "
                f"local=[{local_start},{local_end}) "
                f"remote=[{remote_start},{remote_end})."
            )
        return True, 0, (local_start - remote_start) * local_head_bytes, local_len

    if local_heads != remote_heads and (local_heads > 1 or remote_heads > 1):
        # Step5 stores KV as (2, blocks, block_size, heads, head_dim), so a
        # head is contiguous only when the rank owns exactly one head.  With
        # more than one local head, a partial head slice is interleaved with
        # the other heads inside every token and cannot be emitted as one
        # contiguous descriptor.  Step5 DSA always has one local KV head, so
        # this only affects the dense Step5 backend.
        raise ValueError(
            "Step5 token-major KV cache supports heterogeneous TP partial "
            "head slices only when each rank owns one KV head, or when the "
            "consumer owns whole producer pieces; got "
            f"local_heads={local_heads}, remote_heads={remote_heads}, "
            f"local_tp={local_tp_size}/{local_tp_rank}, "
            f"remote_tp={remote_tp_size}/{remote_tp_rank}."
        )

    return (
        True,
        (start - local_start) * local_head_bytes,
        (start - remote_start) * remote_head_bytes,
        (end - start) * local_head_bytes,
    )


def plan_target_ranks(
    *,
    total_num_kv_heads: int,
    local_tp_size: int,
    local_tp_rank: int,
    remote_tp_size: int,
    dedup_remote_replicas: bool,
) -> list[int] | None:
    """Return remote TP ranks whose KV-head range intersects the local one.

    ``None`` means the head layout cannot be determined; the caller should
    fall back to the upstream TP-ratio pairing.

    When the local side is the consumer (``dedup_remote_replicas``), several
    producer ranks may hold replicas of the same head range.  The consumer
    only needs one of them, so duplicate remote head ranges are collapsed.
    The producer side must keep every consumer replica because each replica
    has a distinct destination buffer.
    """
    local_range = kv_head_range(total_num_kv_heads, local_tp_size, local_tp_rank)
    if local_range is None:
        return None
    local_start, local_end = local_range

    ranks: list[int] = []
    seen_remote_ranges: set[tuple[int, int]] = set()
    for remote_rank in range(int(remote_tp_size)):
        remote_range = kv_head_range(
            total_num_kv_heads,
            remote_tp_size,
            remote_rank,
        )
        if remote_range is None:
            return None
        remote_start, remote_end = remote_range
        if max(local_start, remote_start) >= min(local_end, remote_end):
            continue
        if dedup_remote_replicas:
            if remote_range in seen_remote_ranges:
                continue
            seen_remote_ranges.add(remote_range)
        ranks.append(remote_rank)
    return ranks


def align_regions_by_key(
    local_regions: Sequence[Any],
    remote_regions: Sequence[Any],
) -> tuple[list[Any], list[Any], str | None]:
    """Align transfer regions by ``(layer_name, occurrence)``.

    PP shards own different layer subsets and MTP adds consumer-only layers,
    so positional and KV-group-index matching are both invalid.  Occurrence
    order distinguishes repeated buffers of the same layer (Step5 registers
    K and V separately); the synthetic summary name is unique.

    ``layer_index`` must still agree, because a name/occurrence match with a
    different global layer index means the two sides disagree about the model
    layout.
    """
    local_keyed = _keyed_regions(local_regions)
    remote_by_key = dict(_keyed_regions(remote_regions))

    aligned_local: list[Any] = []
    aligned_remote: list[Any] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            return (
                [],
                [],
                "Mooncake producer registered layer has no matching "
                f"consumer occurrence: {key[0]} occurrence {key[1]}.",
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                "Mooncake registered layer index mismatch for "
                f"{local_region.layer_name}: producer="
                f"{local_region.layer_index}, consumer="
                f"{remote_region.layer_index}.",
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)
    return aligned_local, aligned_remote, None


def validate_region_lengths_step5(
    local_regions,
    remote_regions,
    local_tp_size: int,
    remote_tp_size: int,
    producer_cache_replicated: bool,
) -> str | None:
    """Step5 validation: per-head ranges are checked by the transfer plan.

    The upstream ``local = remote * tp_ratio`` rule is invalid for Step5's
    replicated consumer heads and PP layer subsets.  Region alignment already
    guarantees one local/remote pair per registered layer; ``plan_region_transfer``
    then checks the actual head intersection and byte slice.
    """
    del local_tp_size, remote_tp_size, producer_cache_replicated
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake Step5 transfer requires matching aligned region counts: "
            f"local={len(local_regions)}, remote={len(remote_regions)}."
        )
    return None


def _keyed_regions(regions: Sequence[Any]) -> list[tuple[tuple[str, int], Any]]:
    counts: dict[str, int] = defaultdict(int)
    keyed: list[tuple[tuple[str, int], Any]] = []
    for region in regions:
        name = str(region.layer_name)
        occurrence = counts[name]
        counts[name] += 1
        keyed.append(((name, occurrence), region))
    return keyed


def pair_prefix_blocks(
    producer: Sequence[int], consumer: Sequence[int], num_blocks: int
) -> tuple[list[int], list[int]]:
    """Pair live destination pages by logical index within the committed prefix."""
    if num_blocks <= 0 or min(len(producer), len(consumer)) < num_blocks:
        raise ValueError("Step5 transfer table does not cover the committed prefix")
    source, destination = [], []
    for src, dst in zip(producer[:num_blocks], consumer[:num_blocks], strict=False):
        if dst == 0:
            continue
        if src == 0:
            raise ValueError("Step5 live destination page has no producer page")
        source.append(src)
        destination.append(dst)
    return source, destination
