# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Token-wise sparse attention (MetaX portable).

Public entry points: ``sparse_attention_decode``, ``sparse_attention_prefill``.

The production decode hot path unpacks packed metadata into a
``block_table`` of region ids (one fused Triton kernel, not an Aten
bitwise/clamp/where/cumsum chain) and runs paged attention. BF16 uses
MetaX FlashAttention 2 varlen. FP8 uses FlashAttention 3 in batch form
(``[rows, 1, heads, dim]``, no ``cu_seqlens_q``, ``num_splits=0``) so the
split heuristic is not forced back to 1. Each query is ``seqlen_q=1``,
``causal=False``, ``page_size=8``. Empty / padded rows are applied after
FA in one scatter kernel.

Prefill packs the chunk as **one sequence** and launches the same tiled
kernel SWA uses: ``window=(-1, -1)``, ``max_seqlen_q=Q``, grid
``(H, ceil(Q/128), 1)``. ``causal=True`` when the union KV is at least
as long as Q. Union pages are the FA block table, so FA reads the page
cache directly and no K/V bytes move. Union pages come from a bitset
compact of packed words (not a flattened Q×topk unique). Empty rows, if
any, are masked from that compact — not a pre-FA ``zero_`` / post-FA
``where`` chain.

Semantics follow ``kernel.py`` / ``operator_parity.torch_ref``:

* each query has its own region list; no extra causal mask
* causality is in the packed metadata (prefill ``valid_tokens``, decode
  ``clamp(kv_seqlen - start_token, 0, 8)``)
* empty selection → zeros. Inference does not merge partial attention,
  so log-sum-exp is not returned
* selected regions must be distinct (duplicates would double-count)

Prefill uses tiled causal FA over the union of selected regions so
MetaX dispatches the SWA kernel.

Paged KV is logical ``[pages, 16, kv_heads, D]``. Hopper WGMMA / TMA /
mbarrier are not used. FA2 decode lets the wheel choose its split count.
FA3 decode asks for ``num_splits=0`` on the batch form. FlashInfer is not
used: MetaX mcflashinfer is not precision-viable at ``head_dim=192``.
"""

from __future__ import annotations

import inspect
import math
from importlib import import_module
from dataclasses import dataclass
from typing import Any, Optional
from collections.abc import Callable

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_metax.v1.attention.backends.fa_utils import (
    fa_version_unsupported_reason as _metax_fa_version_unsupported_reason,
    flash_attn_varlen_func as _metax_flash_attn_varlen,
    flash_attn_supports_kv_cache_dtype as _metax_supports_kv_cache_dtype,
)

import vllm_metax.models.step5.envs as step5_envs

logger = init_logger(__name__)

from . import _common
from .csa_paged import REGION_BLOCK_SIZE
from .decode_attn_out import scatter_decode_attn_out
from .q_quant_fp8 import quantize_query_fp8
from .prepare_fa_meta import (
    NormalizedDecodeFAMeta,
    NormalizedGroupedDecodeFAMeta,
    decode_paged_fa_prep,
    decode_paged_fa_seqused,
    prefill_paged_fa_prep,
    prefill_history_fa3,
)
from .union_bitset import (
    apply_empty_rows,
    copy_n_union_async,
    grouped_union_pages_from_packed,
    n_union_from_copy,
    union_pages_from_packed,
)

triton = _common.triton
tl = _common.tl

PAGE_SIZE = 16
DECODE_PHYS_SHIFT = 32
DECODE_LOW_MASK = (1 << DECODE_PHYS_SHIFT) - 1
# MetaX FA2 flash_fwd tile is <192, 128, 64, 4>. SWA prefill launches
# grid (H, ceil(Q/128), 1) only when seqlen_q is the chunk length.


def _softmax_scale(head_dim: int, scale: float | None) -> float:
    if scale is not None:
        return float(scale)
    return 1.0 / math.sqrt(float(head_dim))


def _slice_descale(descale: torch.Tensor | None, group: int) -> torch.Tensor | None:
    """Slice a per-(row, kv_head) descale for one GQA group."""
    if descale is None or descale.ndim < 2:
        return descale
    return descale[:, group : group + 1]


def _descale_rows(descale: torch.Tensor | None, rows: slice) -> torch.Tensor | None:
    """Keep one KV head's rows of a per-(row, kv_head) descale."""
    if descale is None or descale.ndim < 2:
        return descale
    return descale[rows]


def _quantize_query_for_fp8_kv(
    query: torch.Tensor,
    fp8: Fp8KvCacheScales | None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pair an FP8 KV cache with an FP8 query.

    MetaX FA3 asserts that ``query`` and ``key`` share a dtype, so the FP8
    cache path quantizes the query with the attention layer's ``QuantFP8``
    exactly like ``Attention.forward`` does.  Returns ``(query, out, q_descale)``
    where ``out`` is the activation-dtype destination buffer FA3 must write
    into; the extras are ``None`` for fp16/bf16 caches.

    ``out`` is the caller's final buffer. Handing it to FA3 is what removes the
    temporary this function used to allocate: the destination stays one
    buffer end to end, so :func:`flash_attn_launch` returns it without a copy.

    The FP8 query itself comes from :func:`_quantize_fp8_query`.
    """
    if fp8 is None or fp8.q_quant is None or fp8.q_scale is None:
        return query, None, None
    q_fp8 = _quantize_fp8_query(query, fp8)
    dest = out
    out_dtype = _fa3_out_dtype(query)
    if dest is None or dest.shape != query.shape or dest.dtype != out_dtype:
        dest = torch.empty(query.shape, dtype=out_dtype, device=query.device)
    return q_fp8, dest, fp8.q_descale


_QUANT_ROW_VEC = 4096  # re-exported by q_quant_fp8; kept for importers


def _quantize_fp8_query(query: torch.Tensor, fp8: Fp8KvCacheScales) -> torch.Tensor:
    """FP8 query for FA3 via :func:`q_quant_fp8.quantize_query_fp8`.

    That helper keeps the arithmetic of ``QuantFP8.forward_native`` (fp32
    multiply by the reciprocal of the per-tensor ``q_scale``, saturating
    round-to-nearest-even cast) and picks mcoplib's
    ``torch.ops._C.static_scaled_fp8_quant`` for small shapes and a Triton
    kernel for large ones -- the two differ only in launch cost:
    0.36 ms -> 0.07 ms per call at the prefill shape, identical bytes.
    ``agent_workspace/qquant_probe/`` has the crossover measurements and the
    byte-equality gate.

    ``query`` must be contiguous -- every call site feeds ``query.contiguous()``.
    """
    if query.dtype == torch.float8_e4m3fn:
        return query
    if fp8.q_scale is None:
        raise ValueError("Step5 FP8 query quantization requires q_scale")
    if fp8.q_scale.numel() != 1:
        raise NotImplementedError(
            "Step5 FP8 query quantization needs the layer's per-tensor q_scale, "
            f"got {fp8.q_scale.numel()} elements"
        )
    from vllm.platforms import current_platform

    out = torch.empty(
        query.shape, dtype=current_platform.fp8_dtype(), device=query.device
    )
    return quantize_query_fp8(query, fp8.q_scale, out)


def _require_paged_kv(key_cache: torch.Tensor, value_cache: torch.Tensor) -> None:
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "sparse attention requires paged KV [pages, page_size, kv_heads, D], "
            f"got key {tuple(key_cache.shape)} value {tuple(value_cache.shape)}"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError(
            f"key/value cache shape mismatch: {tuple(key_cache.shape)} vs "
            f"{tuple(value_cache.shape)}"
        )


def _as_region_pages(cache: torch.Tensor, region_size: int) -> torch.Tensor:
    """Expose region-sized FA pages, including inter-layer gaps, without copying."""
    block, tokens, heads, dim = cache.shape
    if tokens % region_size:
        raise ValueError(
            f"Cannot subdivide {tokens} tokens into regions of {region_size}"
        )
    if tokens == region_size:
        return cache
    if cache.is_contiguous():
        # Default layout (VLLM_METAX_STEP5_BLNHC_TRIAL=0): one layer owns a
        # dense span, so the original reshape is a view and already yields the
        # strides the general path below derives (pitch == region_stride).
        # Kept as its own path so enabling the packed option cannot perturb it;
        # test_step5_blnhc_dense_equivalence pins the two against each other.
        return cache.reshape(-1, region_size, heads, dim)
    region_stride = region_size * cache.stride(1)
    pitch = math.gcd(cache.stride(0), region_stride)
    last_start = (block - 1) * cache.stride(0) + (
        tokens // region_size - 1
    ) * region_stride
    count = last_start // pitch + 1
    if count > torch.iinfo(torch.int32).max:
        raise ValueError("Physical FA page IDs exceed the int32 block-table range")
    return cache.as_strided(
        (count, region_size, heads, dim), (pitch, *cache.stride()[1:])
    )


@triton.jit
def _region_table_map_kernel(
    src_ptr,
    dst_ptr,
    numel,
    SHIFT: tl.constexpr,  # type: ignore[name-defined]
    MASK: tl.constexpr,  # type: ignore[name-defined]
    C1: tl.constexpr,  # type: ignore[name-defined]
    C2: tl.constexpr,  # type: ignore[name-defined]
    BLOCK: tl.constexpr,  # type: ignore[name-defined]
):
    """``physical = (id >> SHIFT) * C1 + (id & MASK) * C2``, padding kept.

    The aten form of this map is seven elementwise passes (floor-div, mul,
    remainder, mul, add, compare, where), each reading and writing the whole
    table: 234.16 us per call at the prefill table ``[8192, 513]`` int32,
    which is 517.0 ms over the 2208 sparse-attention calls one rank makes in
    the 65536/1 BS32 run -- matching the 509.4 ms this chain costs in the
    11-24 A/B trace. One fused pass is 29.21 us (8.02x), and is still the
    fastest form down at the decode table ``[32, 513]`` (18.71 vs 51.81 us),
    so there is no size threshold to switch on.

    ``regions`` is a power of two (``block_size`` / ``REGION_BLOCK_SIZE``,
    both powers of two), so an arithmetic right shift is the floor division
    aten's ``//`` performs -- including for the negative padding slots, which
    the final ``where`` restores anyway. Keeping those slots negative is what
    stops FA from reading a real page for an invalid slot. ``C2`` is a
    constexpr (1 whenever the page pitch is a multiple of the region stride),
    so its multiply folds away at compile time; the aten chain paid a real
    kernel for it. Bitwise parity against the aten chain is a machine gate,
    not an assumption: see bench_fa_region_table.py --check.

    Unlike ``_common``'s copy kernels this one does *not* mark ``numel``
    do_not_specialize: letting Triton see that the prefill table's element
    count is a multiple of 16 is worth 1.71x (58.36 -> 34.18 us, 576 ->
    984 GB/s), and the variant count stays bounded because the only
    specialization on an int argument is its 16-divisibility. ``BLOCK`` is
    1024 rather than the 4096 that measured marginally better on the prefill
    table, because 4096 launches too few programs at the small decode tables
    (24.40 vs 18.34 us at ``[256, 513]``) while the prefill-side difference
    sits inside run-to-run spread.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    t = tl.load(src_ptr + offs, mask=m, other=0)
    phys = ((t >> SHIFT) * C1) + ((t & MASK) * C2)
    tl.store(dst_ptr + offs, tl.where(t >= 0, phys, t), mask=m)


def _fused_region_table(table, regions, c1, c2):
    """One Triton pass for the region map, or ``None`` to use the aten chain."""
    if not step5_envs.VLLM_METAX_STEP5_FUSED_REGION_TABLE:
        return None
    # The kernel indexes flat and shifts instead of dividing.
    if regions & (regions - 1):
        return None
    if not table.is_cuda or table.dtype != torch.int32 or not table.is_contiguous():
        return None
    numel = table.numel()
    if numel == 0:
        return table
    out = torch.empty_like(table)
    BLOCK = 1024
    _region_table_map_kernel[(triton.cdiv(numel, BLOCK),)](
        table,
        out,
        numel,
        SHIFT=regions.bit_length() - 1,
        MASK=regions - 1,
        C1=c1,
        C2=c2,
        BLOCK=BLOCK,
    )
    return out


def _fa_region_table(table, cache, region_size):
    """Translate logical region IDs after selection; Summary keeps logical IDs."""
    regions = cache.shape[1] // region_size
    region_stride = region_size * cache.stride(1)
    if regions == 1 or cache.stride(0) == regions * region_stride:
        return table
    pitch = math.gcd(cache.stride(0), region_stride)
    c1 = cache.stride(0) // pitch
    c2 = region_stride // pitch
    fused = _fused_region_table(table, regions, c1, c2)
    if fused is not None:
        return fused
    physical = (table // regions) * c1 + (table % regions) * c2
    return torch.where(table >= 0, physical, table)


def _as_grouped_fa_pages(cache: torch.Tensor) -> torch.Tensor:
    """Expose each interleaved KV head as a virtual page without moving K/V."""
    pages, region_size, groups, dim = cache.shape
    # A page ID p * region_size * groups + g starts at cache[p, 0, g].
    # Leave gaps in the page IDs so the original token stride still advances
    # within the same head. Preserve the storage offset of each K/V plane.
    virtual_pages = (pages - 1) * region_size * groups + groups
    return cache.as_strided(
        (virtual_pages, region_size, 1, dim),
        (dim, groups * dim, dim, 1),
    )


@dataclass(frozen=True)
class Fp8KvCacheScales:
    """FP8 KV-cache context for one sparse-attention call.

    MetaX FA3's ``fa3_fwd`` asserts that ``query`` and ``key`` share a dtype,
    so an FP8 KV cache also requires an FP8 query -- which is why vLLM
    quantizes the query in the attention layer whenever the cache is FP8.
    ``q_quant``/``q_scale`` are that layer's ``QuantFP8`` module and its
    static per-tensor scale; ``q_descale``/``k_descale``/``v_descale`` undo
    the query quantization and the ``reshape_and_cache_flash`` write scaling.

    All descales are ``(rows, kv_heads)`` tensors.  ``fp16``/``bf16`` layers
    pass ``None`` instead of an instance.
    """

    q_quant: Any = None
    q_scale: torch.Tensor | None = None
    q_descale: torch.Tensor | None = None
    k_descale: torch.Tensor | None = None
    v_descale: torch.Tensor | None = None


def _fp8_with_descales(
    fp8: Fp8KvCacheScales | None,
    *,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
) -> Fp8KvCacheScales | None:
    if fp8 is None:
        return None
    return Fp8KvCacheScales(
        q_quant=fp8.q_quant,
        q_scale=fp8.q_scale,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )


def _descale_matrix(scale: torch.Tensor | None) -> torch.Tensor | None:
    if scale is None:
        return None
    if scale.ndim == 0:
        return scale.reshape(1, 1)
    if scale.ndim == 1:
        return scale.reshape(1, -1)
    return scale


def _fp8_repeat_rows(
    fp8: Fp8KvCacheScales | None, rows: int
) -> Fp8KvCacheScales | None:
    """Repeat per-tensor or per-head descales across ``rows`` sequences."""
    if fp8 is None:
        return None

    def fit(scale: torch.Tensor | None) -> torch.Tensor | None:
        matrix = _descale_matrix(scale)
        if matrix is None:
            return None
        if int(matrix.shape[0]) == rows:
            return matrix
        return matrix[:1].expand(rows, int(matrix.shape[1]))

    return _fp8_with_descales(
        fp8,
        q_descale=fit(fp8.q_descale),
        k_descale=fit(fp8.k_descale),
        v_descale=fit(fp8.v_descale),
    )


def _fp8_one_kv_head(
    fp8: Fp8KvCacheScales | None,
    *,
    rows: int,
    groups: int,
    group_major: bool,
) -> Fp8KvCacheScales | None:
    """Map ``(*, groups)`` descales onto ``(rows, 1)`` for one KV head.

    Token-major order is ``t * groups + g``. Group-major order is
    ``g * (rows / groups) + t``. A single source row is repeated. Scales are
    per-tensor or per-KV-head, so rows of one head share one value.
    """
    if fp8 is None:
        return None
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")

    def fold(scale: torch.Tensor | None) -> torch.Tensor | None:
        matrix = _descale_matrix(scale)
        if matrix is None:
            return None
        heads = int(matrix.shape[-1])
        if heads == 1:
            if int(matrix.shape[0]) == rows:
                return matrix
            return matrix[:1].expand(rows, 1)
        if heads != groups:
            raise ValueError(
                f"FP8 descale heads {heads} do not match KV groups {groups}"
            )
        if rows % groups != 0:
            raise ValueError(
                f"FP8 row count {rows} is not divisible by KV groups {groups}"
            )
        per_group_rows = rows // groups
        if int(matrix.shape[0]) == 1:
            matrix = matrix.expand(per_group_rows, groups)
        elif int(matrix.shape[0]) != per_group_rows:
            matrix = matrix[:1].expand(per_group_rows, groups)
        if group_major:
            return matrix.transpose(0, 1).reshape(rows, 1)
        return matrix.reshape(per_group_rows, groups).reshape(rows, 1)

    return _fp8_with_descales(
        fp8,
        q_descale=fold(fp8.q_descale),
        k_descale=fold(fp8.k_descale),
        v_descale=fold(fp8.v_descale),
    )


# ---------------------------------------------------------------------------
# FA launch
# ---------------------------------------------------------------------------
#
# One entry picks the vendor API: an FP8 KV cache is FA3, everything else is
# FA2. Each version then owns "write into the caller's buffer, or copy once",
# so a caller never chooses a version or a direct write. FA3 decode, including
# SWA when every query has the same length, uses batch form and
# ``num_splits=0``. A mixed prefill stays varlen, where FA3 forces 1.
#
# The cache dtype is the only version switch, which is why ``fa_version`` is
# no longer threaded into the launch: ``sparse_attention.py`` resolves the same
# pair at layer init (``3 if self._fp8_kv_cache else 2``).

# One flag per version: an FA2 wheel says nothing about FA3's ``out_``.
_FA2_DIRECT_OUT_OFF = False
_FA3_DIRECT_OUT_OFF = False


def _flash_attn_off_direct(version: int, reason: str) -> None:
    """Turn one version's direct write off for the rest of the process.

    A rejected call is cheap -- the wheel validates ``out`` before it launches
    anything -- but the retry is not: every later layer would pay the
    validation and the fallback again, and a wheel that rejects one shape
    rejects them all. One warning and a process-wide switch keeps that cost
    out of the steady state.
    """
    global _FA2_DIRECT_OUT_OFF, _FA3_DIRECT_OUT_OFF
    if version == 2:
        if _FA2_DIRECT_OUT_OFF:
            return
        _FA2_DIRECT_OUT_OFF = True
    else:
        if _FA3_DIRECT_OUT_OFF:
            return
        _FA3_DIRECT_OUT_OFF = True
    # warning, not info: a ``vllm_metax.*`` logger's INFO records never surface
    # (vLLM only configures the ``vllm`` logger, so they fall through to
    # logging.lastResort at WARNING).
    logger.warning(
        "Step5 FA%d direct out disabled (%s); the public API plus one copy "
        "stays in use. Set VLLM_METAX_STEP5_FA_DIRECT_OUT=0 to silence this.",
        version,
        reason,
    )


# --- FA2 -------------------------------------------------------------------
#
# The MetaX FA2 wheel exposes a 23-argument ``varlen_fwd`` (not upstream FA2's
# ABI) and its public ``flash_attn_varlen_func`` accepts neither ``out`` nor
# ``seqused_k``. Both are handled here: ``flash_attn_direct_fa2`` calls the
# private entry with the caller's buffer, ``_flash_attn_fa2_wheel`` otherwise
# runs the public entry and copies once.

_FA2_RAW: Any = None
_FA2_SIGNATURE: Any = None
_FA2_ACCEPTED: frozenset[str] = frozenset()
_FA2_HAS_VAR_KW = True
_FA2_FORWARD: Any = None
_FA2_PROBED = False


def _fa2_wheel():
    """Resolve the raw MetaX FA2 ``flash_attn_varlen_func`` once.

    The wheel entry point is preferred over the ``fa_utils`` re-export: its
    signature advertises ``s_aux`` / ``return_max_logit``, which is what
    enables the direct write.
    """
    global _FA2_RAW
    if _FA2_RAW is not None:
        return _FA2_RAW
    try:
        from flash_attn import flash_attn_varlen_func as raw
    except Exception:
        from vllm_metax.v1.attention.backends.fa_utils import (
            flash_attn_varlen_func as raw,
        )

    _FA2_RAW = raw
    return _FA2_RAW


def _fa2_probe() -> tuple[Any, frozenset[str], bool]:
    """Signature of the FA2 wheel plus its private forward, once per process.

    ``inspect.signature`` costs ~34 us, so the answer is cached. A wheel
    without the ``s_aux`` ABI keeps its hard error: that is a build the user
    asked for and cannot have, not a shape to skip.
    """
    global _FA2_SIGNATURE, _FA2_ACCEPTED, _FA2_HAS_VAR_KW
    global _FA2_FORWARD, _FA2_PROBED
    if _FA2_PROBED:
        return _FA2_SIGNATURE, _FA2_ACCEPTED, _FA2_HAS_VAR_KW
    _FA2_PROBED = True
    raw = _fa2_wheel()
    try:
        params = inspect.signature(raw).parameters
        signature: Any = inspect.signature(raw)
        accepted = frozenset(params)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        signature, accepted, has_var_kw = None, frozenset(), True
    _FA2_SIGNATURE = signature
    _FA2_ACCEPTED = accepted
    _FA2_HAS_VAR_KW = has_var_kw
    if not step5_envs.VLLM_METAX_STEP5_FA_DIRECT_OUT:
        return _FA2_SIGNATURE, _FA2_ACCEPTED, _FA2_HAS_VAR_KW
    if signature is None or not {"s_aux", "return_max_logit"} <= accepted:
        raise RuntimeError("FA_DIRECT_OUT requires the MetaX FA2 s_aux API")
    try:
        from flash_attn import flash_attn_interface as fa

        _FA2_FORWARD = fa.flash_attn_cuda.varlen_fwd
    except (ImportError, AttributeError) as exc:
        # A wheel with the public API but no private entry: fall back instead
        # of taking the process down over a fast path.
        _flash_attn_off_direct(2, f"no private forward: {exc}")
        return _FA2_SIGNATURE, _FA2_ACCEPTED, _FA2_HAS_VAR_KW
    logger.warning_once(
        "Step5 FA2 direct out enabled: eligible calls use the MetaX "
        "23-argument varlen_fwd; the rest keep the public API plus one copy."
    )
    return _FA2_SIGNATURE, _FA2_ACCEPTED, _FA2_HAS_VAR_KW


def flash_attn_direct_fa2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None,
    *,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    block_table: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int] | None,
    alibi_slopes: torch.Tensor | None = None,
    softcap: float = 0.0,
    s_aux: torch.Tensor | None = None,
    return_max_logit: bool = False,
) -> torch.Tensor | None:
    """Write ``out`` through the MetaX 23-argument ``varlen_fwd``.

    ``None`` means "not eligible, use the public entry". The checks are the
    ones that keep this from bypassing autograd, the public API's
    head-dimension padding, or a caller that asked for extra outputs.

    A wheel that returns a different layout is a hard error, not a skip: the
    public API cannot be trusted to have run, and the alternative is a silent
    wrong-buffer write.
    """
    if _FA2_DIRECT_OUT_OFF or _FA2_FORWARD is None or out is None:
        return None
    if not step5_envs.VLLM_METAX_STEP5_FA_DIRECT_OUT:
        return None
    if (
        torch.is_grad_enabled()
        or return_max_logit
        or int(q.shape[-1]) % 8
        or int(k.shape[-1]) != int(q.shape[-1])
        or int(v.shape[-1]) != int(q.shape[-1])
        or out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or out.stride(-1) != 1
    ):
        return None
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    if softmax_scale is None:
        scale = float(q.shape[-1]) ** -0.5
    else:
        scale = float(softmax_scale)
    left, right = (-1, -1) if window_size is None else tuple(window_size)
    result = _FA2_FORWARD(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        None,
        block_table,
        alibi_slopes,
        int(max_seqlen_q),
        int(max_seqlen_k),
        0.0,
        scale,
        False,
        bool(causal),
        left,
        right,
        softcap,
        False,
        None,
        s_aux,
        False,
    )
    tensor = result[0]
    if (
        tensor.data_ptr() != out.data_ptr()
        or tensor.shape != out.shape
        or tensor.stride() != out.stride()
    ):
        raise RuntimeError(
            "MetaX varlen_fwd did not return the supplied output layout; "
            "restart with VLLM_METAX_STEP5_FA_DIRECT_OUT=0"
        )
    return out


def _flash_attn_fa2_wheel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    block_table: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int] | None,
) -> torch.Tensor:
    """Public FA2 entry plus one copy into ``out``."""
    raw = _fa2_wheel()
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": int(max_seqlen_q),
        "max_seqlen_k": int(max_seqlen_k),
        "dropout_p": 0.0,
        "softmax_scale": (
            float(q.shape[-1]) ** -0.5
            if softmax_scale is None
            else float(softmax_scale)
        ),
        "causal": bool(causal),
        "return_attn_probs": False,
    }
    if block_table is not None:
        kwargs["block_table"] = block_table
    if window_size is not None:
        kwargs["window_size"] = list(window_size)
    _, accepted, has_var_kw = _fa2_probe()
    if accepted and not has_var_kw:
        kwargs = {key: val for key, val in kwargs.items() if key in accepted}
    result = raw(**kwargs)
    tensor = result[0] if isinstance(result, tuple) else result
    out.copy_(tensor)
    return out


_FA2: dict[str, Callable[..., torch.Tensor | None]] = {
    "direct": flash_attn_direct_fa2,
    "varlen": _flash_attn_fa2_wheel,
}


def flash_attn_fa2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int] | None,
    alibi_slopes: torch.Tensor | None = None,
    softcap: float = 0.0,
    s_aux: torch.Tensor | None = None,
    return_max_logit: bool = False,
) -> torch.Tensor:
    """FA2 launch: ``varlen_fwd`` into ``out`` when eligible, else public+copy.

    FA2 has no batch entry, so prefill and decode share this one call. The
    public API takes ``cu_seqlens_k``, not ``seqused_k``; decode's per-row
    length is turned into the cumulative form here.
    """
    # Resolve the wheel before the direct check: it is what fills
    # ``_FA2_FORWARD``, and a wheel the user asked to use directly but that
    # cannot be must fail here rather than quietly take the copy path.
    _fa2_probe()
    if cu_seqlens_k is None and seqused_k is not None:
        cu_seqlens_k = F.pad(seqused_k, (1, 0)).cumsum(dim=0, dtype=torch.int32)
    direct = _FA2["direct"](
        q,
        k,
        v,
        out,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        block_table=block_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        softcap=softcap,
        s_aux=s_aux,
        return_max_logit=return_max_logit,
    )
    if direct is not None:
        return direct
    return _FA2["varlen"](
        q,
        k,
        v,
        out,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        block_table=block_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


# --- FA3 -------------------------------------------------------------------

_FA3_FORWARD: Any = None
_FA3_FORWARD_PROBED = False


def _fa3_out_forward():
    """Resolve and validate FA3's private forward once per process.

    ``None`` means "not usable"; the caller then takes the public entry.
    """
    global _FA3_FORWARD, _FA3_FORWARD_PROBED
    if _FA3_FORWARD is not None:
        return _FA3_FORWARD
    if _FA3_FORWARD_PROBED:
        return None
    _FA3_FORWARD_PROBED = True
    try:
        module = import_module("flash_attn_3.flash_attn_interface")
        forward = module._flash_attn_forward
        params = inspect.signature(forward).parameters
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        _flash_attn_off_direct(3, f"no private forward: {exc}")
        return None
    wanted = ("out_", "pack_gqa", "page_table")
    missing = [name for name in wanted if name not in params]
    if missing:
        _flash_attn_off_direct(3, f"private forward lacks {missing}")
        return None
    _FA3_FORWARD = forward
    return forward


def _fa3_out_dtype(query: torch.Tensor) -> torch.dtype:
    """FA3 writes BF16 for an FP8 query and the query dtype otherwise."""
    if query.dtype == torch.float8_e4m3fn:
        return torch.bfloat16
    return query.dtype


def _fa3_decode_batch(
    q: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """View ``[rows, heads, dim]`` as ``[rows, 1, heads, dim]``.

    FA3 treats a ``cu_seqlens_q`` argument as varlen and then forces
    ``num_splits`` to 1. The size-1 sequence axis is the batch form, so
    ``num_splits=0`` reaches ``get_num_splits``.
    """
    if q.ndim == 3:
        q = q.unsqueeze(1)
    elif q.ndim != 4 or int(q.shape[1]) != 1:
        raise ValueError(
            "FA3 decode query must be [rows, heads, dim] or "
            f"[rows, 1, heads, dim], got {tuple(q.shape)}"
        )
    if out.ndim == 3:
        out = out.unsqueeze(1)
    elif out.ndim != 4 or int(out.shape[1]) != 1:
        raise ValueError(
            "FA3 decode out must be [rows, heads, dim] or "
            f"[rows, 1, heads, dim], got {tuple(out.shape)}"
        )
    return q, out


def flash_attn_direct_fa3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None,
    *,
    page_table: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int] | None,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    num_splits: int = 1,
) -> torch.Tensor | None:
    """Run FA3 with ``out`` as the destination; ``None`` means "fall back".

    Three guards, in the order they are cheap:

    1. eligibility -- the checks FA3 can make locally on ``out_``: the value
       head dim (``v.size(-1)``, which is not ``q.size(-1)`` for MLA-style
       layers), dtype, device, contiguous last dim, and not aliasing ``q``.
    2. capability -- one cached look at the private signature. A wheel without
       ``out_``/``pack_gqa`` turns the path off instead of failing per layer.
    3. failure -- a rejected call, or a returned tensor that is not ``out``
       (the wheel ignored ``out_`` and wrote its own buffer), disables the
       path for the process via :func:`_flash_attn_off_direct`.

    ``pack_gqa`` is left at ``None`` so FA3 keeps its automatic packing. The
    packing reorders work, not storage: the epilogue scatters each packed row
    back through ``o_head_stride``/``o_row_stride``, so the caller's buffer is
    still canonical and no unpack pass exists. Forcing it off costs 7x
    (measured 3.16 -> 12.80 ms at 512 KV tokens/sequence).
    """
    if _FA3_DIRECT_OUT_OFF or out is None:
        return None
    if not step5_envs.VLLM_METAX_STEP5_FA_DIRECT_OUT:
        return None
    # ``max_seqlen_q == 1`` is *not* a refusal on this wheel: step5's decode,
    # paged prefill and single-row union prefill all pass 1, and the wheel
    # writes the buffer bit-exactly (tests/p3_qlen1_direct_check.py pins it).
    # The old gate assumed the 06e10ee wheel, which auto-enabled ``pack_gqa``
    # and then validated ``out_`` against the packed head count.
    #
    # FA3 checks [*q.shape[:-1], v.size(-1)]: the value head dim, not the
    # query's, which differ for MLA-style layers. Aliasing ``q`` in place is
    # also refused -- the kernel reads q while it writes out.
    if (
        out.shape != (*q.shape[:-1], int(v.shape[-1]))
        or out.dtype != _fa3_out_dtype(q)
        or out.device != q.device
        or out.stride(-1) != 1
        or out.data_ptr() == q.data_ptr()
    ):
        return None
    forward = _fa3_out_forward()
    if forward is None:
        return None
    left, right = (-1, -1) if window_size is None else tuple(window_size)
    # Paged calls carry the per-row length; a dense varlen the cumulative form.
    paged = page_table is not None
    try:
        result = forward(
            q=q,
            k=k,
            v=v,
            out_=out,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=None if paged else cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=None if paged else max_seqlen_k,
            page_table=page_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            softmax_scale=softmax_scale,
            causal=bool(causal),
            window_size_left=left,
            window_size_right=right,
            pack_gqa=None,
            num_splits=int(num_splits),
        )
    except Exception as exc:
        _flash_attn_off_direct(3, f"wheel rejected out_: {str(exc).strip()[:160]}")
        return None
    tensor = result[0] if isinstance(result, tuple) else result
    if (
        tensor is None
        or tensor.data_ptr() != out.data_ptr()
        or tensor.shape != out.shape
    ):
        _flash_attn_off_direct(3, "wheel returned its own buffer")
        return None
    return out


def _flash_attn_fa3_wheel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    page_table: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int] | None,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    num_splits: int = 1,
) -> torch.Tensor:
    """vLLM-style FA3; ``fa_interface`` copies the result into ``out``.

    Paged calls go to ``flash_attn_with_kvcache``. Leaving ``cu_seqlens_q``
    empty is what lets ``num_splits`` through; a varlen query is clamped to 1
    inside ``flash_api_fwd.cpp``.
    """
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": int(max_seqlen_q),
        "max_seqlen_k": int(max_seqlen_k),
        "dropout_p": 0.0,
        "softmax_scale": float(softmax_scale),
        "causal": bool(causal),
        "return_attn_probs": False,
        "fa_version": 3,
        "out": out,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "num_splits": int(num_splits),
    }
    if page_table is not None:
        kwargs["block_table"] = page_table
    if seqused_k is not None:
        kwargs["seqused_k"] = seqused_k
    if window_size is not None:
        kwargs["window_size"] = list(window_size)
    return _metax_flash_attn_varlen(**kwargs)


_FA3 = {"direct": flash_attn_direct_fa3, "varlen": _flash_attn_fa3_wheel}


def flash_attn_fa3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    mode: str,
    page_table: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_size: tuple[int, int] | None,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
) -> torch.Tensor:
    """FA3 launch. Returns the caller's ``out``.

    Prefill stays varlen. ``flash_api_fwd.cpp`` forces ``num_splits`` to 1
    whenever ``cu_seqlens_q`` is set, so decode is reshaped to batch sequences
    of length 1 and launched with ``num_splits=0``. That is the value
    ``get_num_splits`` reads. The direct write and the public kv-cache
    fallback share that count. ``pack_gqa`` stays ``None``.
    """
    q_call = q
    out_call = out
    cu_q = cu_seqlens_q
    num_splits = 1
    if mode == "decode":
        if page_table is None or seqused_k is None:
            raise ValueError("FA3 decode requires a page table and seqused_k")
        q_call, out_call = _fa3_decode_batch(q, out)
        cu_q = None
        num_splits = 0
    launch: dict[str, Any] = dict(
        page_table=page_table,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits=num_splits,
    )
    direct = _FA3["direct"](q_call, k, v, out_call, **launch)
    if direct is not None:
        # ``out_call`` is a view of ``out`` when decode added the seqlen axis.
        return out
    _FA3["varlen"](q_call, k, v, out_call, **launch)
    return out


# --- entry -----------------------------------------------------------------

_FA3_SUPPORTED: bool | None = None


def _fp8_kv_cache_supported() -> bool:
    """Whether MetaX FA3 can take an FP8 K/V cache on this device."""
    global _FA3_SUPPORTED
    if _FA3_SUPPORTED is None:
        _FA3_SUPPORTED = bool(_metax_supports_kv_cache_dtype("fp8_e4m3"))
    return _FA3_SUPPORTED


def flash_attn_launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    mode: str,
    page_table: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int] | None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    fp8_kv: bool = False,
) -> torch.Tensor:
    """The only FA launch. Returns ``out``, whatever path it took.

    ``mode`` is ``"prefill"`` or ``"decode"``. A caller never selects the FA
    version: the cache dtype does. An FP8 cache is only legal on FA3, so a
    layer that could not run FA3 fails at startup
    (``Step5DSAAttentionImpl``) and this check is the backstop for an entry
    that reaches the kernel directly.

    ``fp8_kv`` says the cache is FP8; the descales alone cannot, because a
    per-tensor FP8 layer may carry no descale tensor at all.
    """
    if out is None:
        raise ValueError("flash_attn_launch needs the destination buffer")
    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")
    if not fp8_kv:
        return flash_attn_fa2(
            q,
            k,
            v,
            out,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            block_table=page_table,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    if not _fp8_kv_cache_supported():
        raise NotImplementedError(
            "an FP8 KV cache needs MetaX FA3, which is unavailable here: "
            f"{_metax_fa_version_unsupported_reason(3)}"
        )
    return flash_attn_fa3(
        q,
        k,
        v,
        out,
        mode=mode,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=_softmax_scale(int(q.shape[-1]), softmax_scale),
        causal=causal,
        window_size=window_size,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )


def _call_flash_varlen(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    block_table: torch.Tensor | None,
    *,
    mode: str,
    causal: bool = False,
    window_size: tuple[int, int] | None = None,
    seqused_k: torch.Tensor | None = None,
    fp8: Fp8KvCacheScales | None = None,
    out: torch.Tensor | None = None,
    prepared_query: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Run FA into ``out``; GQA first, then per-KV-head if the wheel rejects it.

    ``keys``/``values`` are paged ``[pages, page_size, Hkv, D]`` when
    ``block_table`` is set, or contiguous ``[seq, Hkv, D]`` when it is
    ``None``. Do not pass ``block_table=None`` through to FA2.

    ``mode`` is handed to :func:`flash_attn_launch`, which owns the FA2/FA3 and
    direct/wheel decision; nothing here selects a version. An FP8 KV cache is
    described by ``fp8`` and is only legal on FA3, whose paged form needs
    ``seqused_k`` (per-row cache length) instead of the cumulative
    ``cu_seqlens_k`` FA2 consumes.

    ``out`` is the destination and is returned. ``_quantize_query_for_fp8_kv``
    reuses it for the FP8 query's output, so an FP8 call allocates no
    temporary.

    ``prepared_query`` is ``(fp8_query, q_descale)`` for this head slice when
    the caller already cast the query itself -- the grouped decode path casts
    the whole query once instead of once per KV head. It replaces both the
    contiguity copy and the cast, and requires ``out`` to be the final
    activation-dtype buffer of the query's shape.

    ``return_attn_probs`` stays false: inference does not consume LSE.
    """
    nq, num_heads, _ = (int(v) for v in query.shape)
    # 4D paged: [pages, page_size, Hkv, D]; 3D contiguous: [seq, Hkv, D].
    kv_head_dim = 2 if keys.ndim >= 4 else 1
    kv_heads = int(keys.shape[kv_head_dim])
    k_descale = None if fp8 is None else fp8.k_descale
    v_descale = None if fp8 is None else fp8.v_descale
    # FA only requires the last dimension to be contiguous. Preserve per-head
    # paged views to avoid copying the entire cache for each KV head.
    k = keys if keys.stride(-1) == 1 else keys.contiguous()
    v = values if values.stride(-1) == 1 else values.contiguous()
    if prepared_query is None:
        q = query.contiguous()
        if out is None:
            out = torch.empty_like(q, dtype=_fa3_out_dtype(q))
        q_arg, q_out, q_descale = _quantize_query_for_fp8_kv(q, fp8, out)
        if q_out is None:
            q_out = out
    else:
        if (
            out is None
            or out.shape != query.shape
            or out.dtype != _fa3_out_dtype(query)
        ):
            raise ValueError(
                "prepared_query needs the final activation-dtype destination "
                f"of shape {tuple(query.shape)}/{_fa3_out_dtype(query)}"
            )
        q_arg, q_descale = prepared_query
        q_out = out

    def _run(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dest: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return flash_attn_launch(
            q,
            k,
            v,
            dest,
            mode=mode,
            page_table=block_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
            softmax_scale=_softmax_scale(int(q.shape[-1]), softmax_scale),
            causal=bool(causal),
            window_size=window_size,
            q_descale=q_scale,
            k_descale=k_scale,
            v_descale=v_scale,
            fp8_kv=fp8 is not None,
        )

    try:
        attn = _run(q_arg, k, v, q_out, k_descale, v_descale, q_descale)
        if int(attn.shape[0]) != nq or int(attn.shape[1]) != num_heads:
            raise RuntimeError(
                f"flash varlen out {tuple(attn.shape)} != query "
                f"{(nq, num_heads, int(query.shape[-1]))}"
            )
    except RuntimeError as exc:
        # A broken direct write or a wheel the user asked for and cannot have
        # is not a GQA rejection; retrying it per head only hides the error.
        if "output layout" in str(exc) or "FA_DIRECT_OUT" in str(exc):
            raise
        if kv_heads <= 1 or num_heads % kv_heads:
            raise
        heads_per = num_heads // kv_heads
        for group in range(kv_heads):
            head = slice(group * heads_per, (group + 1) * heads_per)
            if k.ndim >= 4:
                k_g = k[:, :, group : group + 1]
                v_g = v[:, :, group : group + 1]
            else:
                k_g = k[:, group : group + 1]
                v_g = v[:, group : group + 1]
            _run(
                q_arg[:, head],
                k_g,
                v_g,
                q_out[:, head],
                _slice_descale(k_descale, group),
                _slice_descale(v_descale, group),
                _slice_descale(q_descale, group),
            )
        attn = q_out
    if attn is not out:
        out.copy_(attn)
    return out


def prefill_from_history(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    history: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    owners: torch.Tensor,
    *,
    softmax_scale: float,
    region_size: int,
    out: torch.Tensor,
    fp8: Fp8KvCacheScales,
) -> torch.Tensor:
    """Single KV head, paged FA3 with one sequence per query."""
    _require_paged_kv(k_cache, v_cache)
    k_view = _as_region_pages(k_cache, region_size)
    v_view = _as_region_pages(v_cache, region_size)
    regions = k_cache.shape[1] // region_size
    pitch = k_view.stride(0)
    layout = (
        regions,
        k_cache.stride(0) // pitch,
        region_size * k_cache.stride(1) // pitch,
    )
    table, cu_q, used, empty = prefill_history_fa3(
        history,
        positions,
        block_table,
        owners,
        region_size=region_size,
        regions_per_page=PAGE_SIZE // region_size,
        num_pages=k_cache.shape[0] * regions,
        page_layout=layout,
    )
    _call_flash_varlen(
        query,
        k_view,
        v_view,
        cu_q,
        None,
        1,
        table.shape[1] * region_size,
        softmax_scale,
        table,
        mode="prefill",
        causal=False,
        seqused_k=used,
        fp8=_fp8_repeat_rows(fp8, query.shape[0]),
        out=out,
    )
    apply_empty_rows(out, empty)
    return out


def _flash_gqa_paged_per_query(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    softmax_scale: float,
    region_size: int,
    out: torch.Tensor,
    fp8: Fp8KvCacheScales | None = None,
) -> torch.Tensor:
    """Per-query paged FA for prefill.

    Prefill packed words carry each query's own selected region list.  A
    shared union across query rows is only valid when every row selects the
    same pages; for the general case each row must get its own FA sequence.
    ``prefill_paged_fa_prep`` turns ``phys | valid << 24`` directly into the
    paged ``block_table``: full region pages first, the unique partial page
    last, one dummy token for empty rows.  The word already holds ``valid``,
    so nothing here re-encodes it into the decode layout first.
    """
    k_view = _as_region_pages(k_cache, region_size)
    v_view = _as_region_pages(v_cache, region_size)
    batch = int(query.shape[0])
    packed = packed_regions
    if packed.ndim != 2:
        packed = packed.reshape(batch, -1)
    width = int(packed.shape[1])
    table, cu_q, cu_k, empty = prefill_paged_fa_prep(
        packed,
        region_counts.reshape(-1)[:batch],
        region_size=int(region_size),
        num_region_pages=(k_cache.shape[0] * (k_cache.shape[1] // region_size)),
    )
    seqused_k = None
    if fp8 is not None:
        seqused_k = cu_k[1:] - cu_k[:-1]
    _call_flash_varlen(
        query,
        k_view,
        v_view,
        cu_q,
        cu_k,
        1,
        width * int(region_size),
        softmax_scale,
        _fa_region_table(table, k_cache, region_size),
        mode="prefill",
        causal=False,
        seqused_k=seqused_k,
        fp8=_fp8_repeat_rows(fp8, batch),
        out=out,
    )
    apply_empty_rows(out, empty)
    return out


def _flash_gqa_tiled_from_packed(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    softmax_scale: float,
    region_size: int,
    block_table: torch.Tensor | None = None,
    regions_per_page: int | None = None,
    max_union_regions: int | None = None,
    request_start_loc: torch.Tensor | None = None,
    row_owners: torch.Tensor | None = None,
    num_requests: int | None = None,
    out: torch.Tensor | None = None,
    fp8: Fp8KvCacheScales | None = None,
) -> torch.Tensor:
    """Prefill FA over packed live region pages.

    Batch==1 uses the tiled union path below. Batch>1 must preserve each
    query's own region list and is routed to ``_flash_gqa_paged_per_query``
    before the union logic.

    Bitset-compacts packed ``phys|valid<<24`` into a sorted page list and
    hands that list to FA as its block table: the kernel reads the page cache
    directly, so no K/V bytes are copied, and the actual union length stays on
    device in ``cu_k``. The compact empty-row mask is applied after FA.

    When ``max_union_regions`` is supplied, it must be a host-proven upper
    bound for the union and doubles as the launch bound, so no count crosses
    back to the host. Without it the compact count is copied once to size the
    launch and to detect an all-empty tile.

    ``request_start_loc`` / ``row_owners`` / ``num_requests`` are accepted for
    API compatibility; this function handles one request (``batch == 1``) and
    the grouped path lives in ``_sparse_attention_prefill_groups``.
    """
    batch = int(query.shape[0])
    if out is None:
        out = torch.empty_like(query, dtype=_fa3_out_dtype(query))
    if batch == 0:
        return out
    k_view = _as_region_pages(k_cache, int(region_size))
    v_view = _as_region_pages(v_cache, int(region_size))
    rs = int(region_size)
    if batch > 1:
        # Every prefill row has its own selected region list.  A shared
        # union cannot express that without a per-row mask, so take the
        # per-query paged FA path for multi-row calls.
        return _flash_gqa_paged_per_query(
            query,
            k_cache,
            v_cache,
            packed_regions,
            region_counts,
            softmax_scale=softmax_scale,
            region_size=rs,
            out=out,
            fp8=fp8,
        )
    num_pages = k_cache.shape[0] * (k_cache.shape[1] // region_size)
    width = int(packed_regions.shape[1]) if packed_regions.ndim == 2 else 0
    if width <= 0 or num_pages <= 0:
        # No live region anywhere: every row is an empty row.
        out.zero_()
        return out
    max_union = min(num_pages, batch * width)
    union_capacity = None if max_union_regions is None else int(max_union_regions)
    if union_capacity is not None:
        if union_capacity <= 0:
            raise ValueError(
                "max_union_regions must be positive when the device-count "
                f"path is enabled, got {union_capacity}"
            )
        max_union = min(max_union, union_capacity)
    host_u = None
    u_event = None
    # The union page list is the FA block table: FA reads the page cache
    # directly, so no K/V bytes move. Live pages sit at the front, and the
    # real length arrives as device ``cu_k`` (FA2) or ``seqused_k`` (FA3).
    union_buf, cu_q, cu_k, empty, n_union_t = union_pages_from_packed(
        packed_regions,
        region_counts,
        num_pages,
        region_size=rs,
        block_table=block_table,
        regions_per_page=regions_per_page,
    )
    if union_capacity is None:
        # No host-proven bound: the compact count is the only tight launch
        # bound, and it also tells us whether FA has anything to run.
        host_u, u_event = copy_n_union_async(n_union_t)
        assert host_u is not None
        n_union = n_union_from_copy(host_u, u_event)
        if n_union == 0:
            apply_empty_rows(out, empty)
            return out
        max_seqlen_k = n_union * rs
        causal = max_seqlen_k >= batch
    else:
        # prefill_sparse_meta appends every query's current region. Within each
        # request this guarantees actual K >= Q, so causal is static. FA reads
        # the actual K length from device ``cu_k``; this host value is only a
        # tight launch upper bound.
        max_seqlen_k = max_union * rs
        causal = True
    table = union_buf[:max_union].view(1, max_union)
    seqused_k = None
    if fp8 is not None:
        seqused_k = cu_k[1:] - cu_k[:-1]
    attn = _call_flash_varlen(
        query,
        k_view,
        v_view,
        cu_q,
        cu_k,
        batch,
        max_seqlen_k,
        softmax_scale,
        _fa_region_table(table, k_cache, region_size),
        mode="prefill",
        causal=causal,
        window_size=(-1, -1),
        seqused_k=seqused_k,
        # Paged K/V: FA3 reads the scales directly, FA2 rejects them.
        fp8=fp8,
        out=out,
    )
    apply_empty_rows(attn, empty)
    return out


def _paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    region_counts: torch.Tensor,
    region_packed_indices: torch.Tensor,
    kv_seqlens: torch.Tensor,
    softmax_scale: float,
    region_size: int = REGION_BLOCK_SIZE,
    fa_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    fp8: Fp8KvCacheScales | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = int(q.shape[0])
    if batch == 0:
        empty = torch.empty((0,), device=q.device, dtype=torch.int32)
        return q.clone(), empty
    width = int(region_packed_indices.shape[-1])
    packed = region_packed_indices
    if packed.ndim == 3:
        packed = packed[:, 0, :]
    counts = region_counts
    if counts.ndim == 2:
        counts = counts[:, 0]
    if packed.shape[0] != batch:
        raise ValueError(
            f"packed rows {int(packed.shape[0])} must match q rows {batch}"
        )
    k_view = _as_region_pages(k_cache, int(region_size))
    v_view = _as_region_pages(v_cache, int(region_size))
    if isinstance(fa_meta, NormalizedDecodeFAMeta):
        # The fused converter already emitted compacted full pages followed by
        # the partial page, and cleared the slots past the last live page.
        table, cu_q, cu_k, empty = fa_meta
    else:
        # Packed metadata is authoritative. Older precomputed FA tuples
        # preserve arbitrary slot order and cannot describe a non-terminal
        # partial page, so any other tuple is rebuilt and validated here.
        table, cu_q, cu_k, empty = decode_paged_fa_prep(
            packed,
            counts[:batch],
            kv_seqlens[:batch],
            region_size=int(region_size),
            num_region_pages=(k_cache.shape[0] * (k_cache.shape[1] // region_size)),
        )
    # FA2 consumes the cumulative ``cu_seqlens_k``; FA3's paged API wants the
    # per-row cache length instead. ``cu_k`` already encodes both, and the
    # empty-row dummy length of 1 is part of the contract in
    # ``decode_paged_fa_prep``.
    seqused_k = None
    if fp8 is not None:
        seqused_k = cu_k[1:] - cu_k[:-1]
    if out is None:
        out = torch.empty_like(q, dtype=_fa3_out_dtype(q))
    _call_flash_varlen(
        q,
        k_view,
        v_view,
        cu_q,
        cu_k,
        1,
        width * int(region_size),
        softmax_scale,
        _fa_region_table(table, k_cache, region_size),
        mode="decode",
        causal=False,
        seqused_k=seqused_k,
        fp8=fp8,
        out=out,
    )
    return out, empty


def _virtual_request_cu(
    request_start_loc: torch.Tensor,
    *,
    groups: int,
    tokens: int,
    num_requests: int,
) -> torch.Tensor:
    """Query boundaries for segments ``(group, request)`` in group-major order.

    Segment ``g * num_requests + r`` starts at ``g * tokens + cu[r]``.
    """
    cu = request_start_loc[: num_requests + 1].to(dtype=torch.int32)
    g_ids = torch.arange(int(groups), device=cu.device, dtype=torch.int32)
    starts = (g_ids[:, None] * int(tokens) + cu[None, :-1]).reshape(-1)
    out = torch.empty(
        int(groups) * int(num_requests) + 1, device=cu.device, dtype=torch.int32
    )
    out[:-1] = starts
    # ``out[-1] = n`` is a pageable 4-byte H2D copy, and such a copy waits
    # for the whole stream: measured 160 ms of CPU stall behind a full prefill
    # queue. ``fill_`` passes the value as a kernel argument instead.
    out[-1:].fill_(int(groups) * int(tokens))
    return out


def can_merge_grouped_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    fp8: Fp8KvCacheScales | None,
    out: torch.Tensor,
    region_size: int,
) -> bool:
    """Check the geometry shared by the fused prep and FA3 consumer."""
    if not (
        step5_envs.VLLM_METAX_STEP5_FA_GROUPED_DECODE
        and fp8 is not None
        and fp8.q_quant is not None
        and fp8.q_scale is not None
        and int(key_cache.shape[2]) == 2
        and int(query.shape[0]) > 0
        and tuple(query.shape[1:]) == (32, 192)
        and region_size == REGION_BLOCK_SIZE
        and out.shape == query.shape
        and query.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    ):
        return False
    k_view = _as_region_pages(key_cache, region_size)
    v_view = _as_region_pages(value_cache, region_size)
    return (
        0 < int(k_view.shape[0]) * region_size * 2 <= (1 << 31)
        and k_view.dtype == v_view.dtype == torch.float8_e4m3fn
        and k_view.shape == v_view.shape
        and k_view.is_contiguous()
        and v_view.is_contiguous()
    )


def _sparse_attention_decode_groups(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    region_size: int,
    softmax_scale: float | None,
    out: torch.Tensor | None,
    valid_rows: torch.Tensor | None,
    fp8: Fp8KvCacheScales | None = None,
    fa_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
) -> torch.Tensor:
    """Paged FA for independent selected regions over rows ``t * G + g``.

    Batch two FP8 KV groups via virtual page IDs on the supported layout.
    The per-head path uses slices of the same page cache and output.
    """
    groups = int(key_cache.shape[2])
    tokens = int(query.shape[0])
    heads = int(query.shape[1])
    if heads % groups:
        raise ValueError(f"query heads {heads} do not divide into {groups} KV groups")
    if int(packed_regions.shape[0]) != tokens * groups:
        raise ValueError(
            "grouped decode packed rows must be tokens * groups, got "
            f"packed={int(packed_regions.shape[0])} tokens={tokens} groups={groups}"
        )
    hq = heads // groups
    dim = int(query.shape[-1])
    region_size = int(region_size)
    k_view = _as_region_pages(key_cache, region_size)
    v_view = _as_region_pages(value_cache, region_size)
    rows = tokens * groups
    width = int(packed_regions.shape[1])
    scale = _softmax_scale(dim, softmax_scale)
    keep_padded = out is not None
    if out is None:
        out = torch.empty_like(query, dtype=_fa3_out_dtype(query))
    merge_groups = width > 0 and can_merge_grouped_decode(
        query, k_view, v_view, fp8, out, region_size
    )
    if merge_groups and isinstance(fa_meta, NormalizedGroupedDecodeFAMeta):
        table, cu_q_all, seqused_all, empty = fa_meta
    else:
        kv = kv_seqlens.reshape(-1)
        if int(kv.numel()) == tokens:
            kv = kv.repeat_interleave(groups)
        table, cu_q_all, seqused_all, empty = decode_paged_fa_seqused(
            packed_regions,
            region_counts,
            kv,
            region_size=region_size,
            # Validate the selection against the logical page count. ``k_view``
            # counts physical pages, which the packed layout spreads over the
            # shared allocation's pitch; the two agree only while a layer's
            # pages are back to back. ``_fa_region_table`` below turns the
            # validated logical IDs into physical ones.
            num_region_pages=(
                int(key_cache.shape[0]) * (int(key_cache.shape[1]) // region_size)
            ),
            virtual_page_groups=groups if merge_groups else 1,
        )
    # No-op on the split layout (the pages are dense, so the map early-outs).
    table = _fa_region_table(table, key_cache, region_size)
    head_fp8_all = _fp8_one_kv_head(fp8, rows=rows, groups=groups, group_major=False)
    if merge_groups:
        _call_flash_varlen(
            query.contiguous().view(rows, hq, dim),
            _as_grouped_fa_pages(k_view),
            _as_grouped_fa_pages(v_view),
            cu_q_all,
            None,
            1,
            width * region_size,
            scale,
            table,
            mode="decode",
            causal=False,
            seqused_k=seqused_all,
            fp8=head_fp8_all,
            out=out.view(rows, hq, dim),
        )
    else:
        # The per-tensor cast gives the same bytes for each head slice while
        # sharing the contiguity copy and quantization across heads.
        q_fp8_all = None
        if (
            head_fp8_all is not None
            and head_fp8_all.q_quant is not None
            and head_fp8_all.q_scale is not None
            and step5_envs.VLLM_METAX_STEP5_FA_HOIST_Q_CAST
        ):
            q_fp8_all = _quantize_fp8_query(query.contiguous(), head_fp8_all)
        cu_q_one = cu_q_all[: tokens + 1]
        for head in range(groups):
            head_rows = slice(head, None, groups)
            head_slice = slice(head * hq, (head + 1) * hq)
            head_out = out[:, head_slice]
            head_fp8 = head_fp8_all
            prepared = None
            if head_fp8_all is not None:
                head_fp8 = _fp8_with_descales(
                    head_fp8_all,
                    q_descale=_descale_rows(head_fp8_all.q_descale, head_rows),
                    k_descale=_descale_rows(head_fp8_all.k_descale, head_rows),
                    v_descale=_descale_rows(head_fp8_all.v_descale, head_rows),
                )
                if q_fp8_all is not None:
                    assert head_fp8 is not None
                    prepared = (q_fp8_all[:, head_slice], head_fp8.q_descale)
            _call_flash_varlen(
                query[:, head_slice],
                k_view[:, :, head : head + 1],
                v_view[:, :, head : head + 1],
                cu_q_one,
                None,
                1,
                width * region_size,
                scale,
                table[head_rows],
                mode="decode",
                causal=False,
                seqused_k=seqused_all[head_rows],
                fp8=head_fp8,
                out=head_out,
                prepared_query=prepared,
            )
    # One scatter for every KV head: head ``g`` owns the ``g``-th slice of the
    # heads and the ``empty[t * groups + g]`` rows, which is exactly the
    # per-(token, group) row a single grouped launch walks. Same buffer in and
    # out, so this only zeroes the rows FA cannot own.
    scatter_decode_attn_out(
        out,
        out,
        empty,
        valid_rows=valid_rows,
        keep_padded=keep_padded,
        groups=groups,
    )
    return out


def _sparse_attention_prefill_groups(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    region_size: int,
    softmax_scale: float | None,
    max_union_regions: int | None,
    request_start_loc: torch.Tensor | None,
    row_owners: torch.Tensor | None,
    num_requests: int | None,
    out: torch.Tensor | None,
    fp8: Fp8KvCacheScales | None = None,
) -> torch.Tensor:
    """One paged FA call per KV head; packed rows are group-major ``g * tokens + t``.

    Each segment is one original request and one KV head, and its union page
    list is that head's block table, so FA reads the page cache directly. G=1
    never enters this path.
    """
    groups = int(key_cache.shape[2])
    tokens = int(query.shape[0])
    heads = int(query.shape[1])
    if heads % groups:
        raise ValueError(f"query heads {heads} do not divide into {groups} KV groups")
    if int(packed_regions.shape[0]) != tokens * groups:
        raise ValueError(
            "grouped prefill packed rows must be tokens * groups "
            f"(group-major), got {int(packed_regions.shape[0])}"
        )
    if (
        request_start_loc is None
        or row_owners is None
        or num_requests is None
        or max_union_regions is None
    ):
        missing = [
            name
            for name, value in (
                ("request_start_loc", request_start_loc),
                ("row_owners", row_owners),
                ("num_requests", num_requests),
                ("max_union_regions", max_union_regions),
            )
            if value is None
        ]
        raise ValueError(
            "grouped prefill requires request_start_loc, row_owners, "
            f"num_requests and max_union_regions; got {missing} as None "
            f"(heads={heads}, groups={groups})."
        )
    hq = heads // groups
    dim = int(query.shape[-1])
    rs = int(region_size)
    requests = int(num_requests)
    if requests <= 0:
        raise ValueError(f"num_requests must be positive, got {requests}")
    if (
        request_start_loc.ndim != 1
        or int(request_start_loc.numel()) != requests + 1
        or request_start_loc.dtype not in (torch.int32, torch.int64)
        or request_start_loc.device != query.device
    ):
        raise ValueError(
            "request_start_loc must be a 1D integer tensor with "
            f"{requests + 1} entries on {query.device}, got "
            f"shape={tuple(request_start_loc.shape)} "
            f"dtype={request_start_loc.dtype} device={request_start_loc.device}"
        )
    if (
        row_owners.ndim != 1
        or int(row_owners.numel()) < tokens
        or row_owners.dtype not in (torch.int32, torch.int64)
        or row_owners.device != query.device
    ):
        raise ValueError(
            "row_owners must be a 1D integer tensor with one entry per "
            f"query token on {query.device}, got "
            f"shape={tuple(row_owners.shape)} "
            f"dtype={row_owners.dtype} device={row_owners.device}"
        )
    owners = row_owners[:tokens].to(dtype=torch.int32)
    g_ids = torch.arange(groups, device=query.device, dtype=torch.int32)
    virtual_owners = (g_ids[:, None] * requests + owners[None, :]).reshape(-1)
    virtual_cu = _virtual_request_cu(
        request_start_loc,
        groups=groups,
        tokens=tokens,
        num_requests=requests,
    )
    k_view = _as_region_pages(key_cache, rs)
    v_view = _as_region_pages(value_cache, rs)
    num_pages = key_cache.shape[0] * (key_cache.shape[1] // region_size)
    union_cap = min(int(max_union_regions), num_pages)
    if union_cap <= 0:
        raise ValueError(
            f"grouped prefill union capacity must be positive, got "
            f"max_union_regions={int(max_union_regions)}, "
            f"num_requests={int(num_requests)}."
        )
    union_buf, cu_q, cu_k, empty, n_union_t = grouped_union_pages_from_packed(
        packed_regions,
        region_counts,
        virtual_owners,
        virtual_cu,
        num_pages,
        region_size=rs,
        union_capacity=union_cap,
    )
    if out is None:
        out = torch.empty_like(query, dtype=_fa3_out_dtype(query))
    scale = _softmax_scale(dim, softmax_scale)
    # One paged FA call per KV head. The union list is the block table, so FA
    # reads the page cache directly: no K/V bytes move, and each head writes
    # its own slice of the caller's buffer. ``union_buf`` is already
    # ``[groups * requests, union_cap]``, one row per (head, request).
    table_all = _fa_region_table(
        union_buf.view(groups * requests, union_cap), key_cache, rs
    )
    seqused_all = cu_k[1:] - cu_k[:-1]
    head_fp8_all = _fp8_one_kv_head(
        fp8, rows=groups * requests, groups=groups, group_major=True
    )
    for head in range(groups):
        requests_slice = slice(head * requests, (head + 1) * requests)
        tokens_slice = slice(head * tokens, (head + 1) * tokens)
        head_slice = slice(head * hq, (head + 1) * hq)
        head_fp8 = head_fp8_all
        if head_fp8_all is not None:
            head_fp8 = _fp8_with_descales(
                head_fp8_all,
                q_descale=_descale_rows(head_fp8_all.q_descale, requests_slice),
                k_descale=_descale_rows(head_fp8_all.k_descale, requests_slice),
                v_descale=_descale_rows(head_fp8_all.v_descale, requests_slice),
            )
        head_out = out[:, head_slice]
        # One FA sequence per request: its queries share the union K, and the
        # causal mask is the only thing ordering them.
        head_start = head * requests
        head_cu = virtual_cu[head_start : head_start + requests + 1]
        head_cu_q = head_cu - head_cu[:1]
        _call_flash_varlen(
            query[:, head_slice],
            k_view[:, :, head : head + 1],
            v_view[:, :, head : head + 1],
            head_cu_q,
            None,
            tokens,
            union_cap * rs,
            scale,
            table_all[requests_slice],
            mode="prefill",
            causal=True,
            window_size=(-1, -1),
            seqused_k=seqused_all[requests_slice],
            fp8=head_fp8,
            out=head_out,
        )
        apply_empty_rows(head_out, empty[tokens_slice])
    return out


def sparse_attention_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    region_size: int = REGION_BLOCK_SIZE,
    softmax_scale: float | None = None,
    out: Optional[torch.Tensor] = None,
    valid_rows: Optional[torch.Tensor] = None,
    fa_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    fa_version: int | None = None,
    fp8: Fp8KvCacheScales | None = None,
) -> torch.Tensor:
    """Paged GQA decode. ``key_cache`` is ``[pages, 16, kv_heads, D]``.

    ``key_cache``/``value_cache`` may hold FP8 data (``--kv-cache-dtype fp8``);
    ``fp8`` then carries the layer descales and the query quantizer, and the
    call runs on MetaX FA3.  BF16/FP16 caches pass ``fp8=None``.

    ``fa_version`` is accepted for API compatibility and ignored: the cache
    dtype decides (FP8 needs FA3, everything else is FA2).
    """
    _require_paged_kv(key_cache, value_cache)
    if int(key_cache.shape[2]) > 1:
        return _sparse_attention_decode_groups(
            query,
            key_cache,
            value_cache,
            packed_regions,
            region_counts,
            kv_seqlens,
            region_size=int(region_size),
            softmax_scale=softmax_scale,
            out=out,
            valid_rows=valid_rows,
            fp8=fp8,
            fa_meta=fa_meta,
        )
    scale = _softmax_scale(int(query.shape[-1]), softmax_scale)
    attn, empty = _paged_decode_attention(
        query,
        key_cache,
        value_cache,
        region_counts=region_counts,
        region_packed_indices=packed_regions,
        kv_seqlens=kv_seqlens,
        softmax_scale=scale,
        region_size=int(region_size),
        fa_meta=fa_meta,
        fp8=fp8,
        out=out,
    )
    if out is None:
        out = attn
    # One scatter. When FA wrote the caller's buffer (``out is attn``) the live
    # rows are already in place, so this only has to zero the rows FA cannot
    # own: empty rows and the padding past ``valid_rows``. That is what
    # ``keep_padded`` decides, and it used to be the caller's content only
    # because FA wrote somewhere else.
    scatter_decode_attn_out(
        out,
        attn,
        empty,
        valid_rows=valid_rows,
        keep_padded=out.data_ptr() != attn.data_ptr(),
    )
    return out


def sparse_attention_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    region_size: int = REGION_BLOCK_SIZE,
    softmax_scale: float | None = None,
    block_table: torch.Tensor | None = None,
    regions_per_page: int | None = None,
    max_union_regions: int | None = None,
    request_start_loc: torch.Tensor | None = None,
    row_owners: torch.Tensor | None = None,
    num_requests: int | None = None,
    out: Optional[torch.Tensor] = None,
    fa_version: int | None = None,
    fp8: Fp8KvCacheScales | None = None,
) -> torch.Tensor:
    """Packed prefill: ``phys | valid<<24``. Paged KV is GQA 4D.

    A single query row keeps the union-path implementation. Multi-row calls
    use per-query paged FA because every row has its own selected region set;
    a shared union would let a row attend to pages selected only by another
    row. ``max_union_regions`` and the request metadata remain accepted for
    API compatibility and for the single-row path.

    An FP8 cache stays FP8 through the union and per-query paged paths.
    ``fp8`` carries the layer descales into MetaX FA3. BF16/FP16 caches pass
    ``fp8=None``.

    ``fa_version`` is accepted for API compatibility and ignored: the cache
    dtype decides (FP8 needs FA3, everything else is FA2).
    """
    _require_paged_kv(key_cache, value_cache)
    if int(key_cache.shape[2]) > 1:
        return _sparse_attention_prefill_groups(
            query,
            key_cache,
            value_cache,
            packed_regions,
            region_counts,
            region_size=int(region_size),
            softmax_scale=softmax_scale,
            max_union_regions=max_union_regions,
            request_start_loc=request_start_loc,
            row_owners=row_owners,
            num_requests=num_requests,
            out=out,
            fp8=fp8,
        )
    scale = _softmax_scale(int(query.shape[-1]), softmax_scale)
    return _flash_gqa_tiled_from_packed(
        query,
        key_cache,
        value_cache,
        packed_regions,
        region_counts,
        softmax_scale=scale,
        region_size=int(region_size),
        block_table=block_table,
        regions_per_page=regions_per_page,
        max_union_regions=max_union_regions,
        request_start_loc=request_start_loc,
        row_owners=row_owners,
        num_requests=num_requests,
        out=out,
        fp8=fp8,
    )


# ---------------------------------------------------------------------------
# FP8 KV cache
# ---------------------------------------------------------------------------
#
# ``sparse_attention_decode`` / ``sparse_attention_prefill`` above take the
# FP8 cache directly: ``key_cache`` / ``value_cache`` are paged
# ``[pages, 16, kv_heads, D]`` tensors in ``current_platform.fp8_dtype()``
# (vLLM allocates FP8 KV caches as ``torch.uint8`` storage; the backend
# reinterprets and re-pages them, see
# ``Step5DSAAttentionImpl._sparse_gqa_kv_cache_for_kernel``) and
# ``k_scale`` / ``v_scale`` are the per-tensor layer descales
# (``layer._k_scale`` / ``layer._v_scale``) that undo the
# ``reshape_and_cache_flash`` write scaling.
#
# FA2 has no FP8 K/V input, so this path requires MetaX FA3: the step's FA
# version is resolved in the backend and handed to ``_call_flash_varlen``,
# which refuses descales on FA2 with an explicit error.  FA3 also asserts that
# query and key share a dtype, so the backend passes the layer's ``QuantFP8``
# module through ``Fp8KvCacheScales`` and the query is quantized right before
# the kernel call (see ``_quantize_query_for_fp8_kv``).
