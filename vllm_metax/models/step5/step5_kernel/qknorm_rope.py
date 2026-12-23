# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Packed QKV RMSNorm + NeoX partial RoPE.

Public contract matches ``kernel.py::fused_qknorm_rope`` and vLLM
``fused_qknorm_rope_forward_impl``. Production calls
``torch.ops._C.step5_fused_qk_norm_rope`` (``mcoplib._C``,
``USE_PRECOMPILED_KERNEL=1``) with preallocated ``q_out`` / ``k_out`` /
``v_out``.

* packed layout ``[Q heads, K heads, V heads]``
* Q/K: RMSNorm ``x / rms * (w + norm_weight_bias)`` then NeoX partial RoPE
* BF16 materialization between norm and RoPE
* V: bit-exact copy, no arithmetic; ``qkv`` is not written
* ``rotary_dim`` / ``rotary_pairs`` is the pair count (half-width)
* ``q_out`` / ``k_out`` / ``v_out`` are all given or all omitted

Step5 uses ``head_dim=192``, ``rotary_pairs=96`` on sliding layers and ``32``
on DSA full-attention layers (``partial_rotary_factor=1/3``).

This module is the computation. The ``torch.ops.vllm.maca_*`` registration that
makes it opaque to ``torch.compile`` (with the fake impls the tracer needs) lives
in ``norm_rope_ops.py``.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

HEAD_DIM = 192


def fused_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize and rotate packed TP-local Q/K heads, and copy V exactly."""
    if head_dim <= 0 or num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            "head_dim / num_q_heads / num_kv_heads must be positive; got "
            f"head_dim={head_dim}, num_q_heads={num_q_heads}, "
            f"num_kv_heads={num_kv_heads}."
        )
    if rotary_pairs < 0 or 2 * rotary_pairs > head_dim:
        raise ValueError(
            f"rotary_pairs must satisfy 0 <= 2*rotary_pairs <= head_dim, got "
            f"rotary_pairs={rotary_pairs}, head_dim={head_dim}"
        )
    packed_width = (num_q_heads + 2 * num_kv_heads) * head_dim
    if qkv.ndim != 2 or qkv.shape[-1] < packed_width:
        raise ValueError(
            f"qkv must have shape [tokens, >= {packed_width}], got {tuple(qkv.shape)}"
        )
    if qkv.stride(-1) != 1:
        raise ValueError(
            "qkv must be contiguous in its last dimension; got "
            f"shape={tuple(qkv.shape)} stride={tuple(qkv.stride())} "
            f"dtype={qkv.dtype} on {qkv.device}."
        )
    provided = (q_out is not None, k_out is not None, v_out is not None)
    if any(provided) and not all(provided):
        raise ValueError(
            "q_out, k_out, and v_out must be all given or all omitted; "
            f"got q_out={'given' if provided[0] else None}, "
            f"k_out={'given' if provided[1] else None}, "
            f"v_out={'given' if provided[2] else None}."
        )

    tokens = qkv.shape[0]
    q_width = num_q_heads * head_dim
    kv_width = num_kv_heads * head_dim
    if not all(provided):
        q_out = torch.empty((tokens, q_width), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((tokens, kv_width), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((tokens, kv_width), device=qkv.device, dtype=qkv.dtype)

    return torch.ops._C.step5_fused_qk_norm_rope(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_pairs,
        float(eps),
        float(norm_weight_bias),
        q_out,
        k_out,
        v_out,
    )


def fused_qknorm_rope_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_id: torch.Tensor,
    head_dim: int,
    num_q_head: int,
    num_kv_head: int,
    rotary_dim: int,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """vLLM / CuTe-DSL signature. ``rotary_dim`` is the pair count."""
    return fused_qknorm_rope(
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        pos_id,
        head_dim=head_dim,
        num_q_heads=num_q_head,
        num_kv_heads=num_kv_head,
        rotary_pairs=rotary_dim,
        eps=eps,
        norm_weight_bias=norm_weight_bias,
    )


def fused_qknorm_rope_cache_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_id: torch.Tensor,
    head_dim: int,
    num_q_head: int,
    num_kv_head: int,
    rotary_dim: int,
    layer_name: str,
    eps: float = 1e-5,
    norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Norm+RoPE, then write K/V into the attention layer cache when mapped.

    NVIDIA Optimus fuses the cache store into one native kernel. MetaX runs
    ``step5_fused_qk_norm_rope`` into preallocated Q/K/V and delegates the
    store to the backend. The dummy tensor preserves compile-time ordering
    with attention.
    """
    q, k, v = fused_qknorm_rope_forward_impl(
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        pos_id,
        head_dim,
        num_q_head,
        num_kv_head,
        rotary_dim,
        eps,
        norm_weight_bias,
    )
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, attn_layer, kv_cache, slot_mapping = get_attention_context(layer_name)
    if slot_mapping is not None:
        attn_layer.impl.do_kv_cache_update(
            attn_layer,
            k.view(-1, num_kv_head, head_dim),
            v.view(-1, num_kv_head, head_dim),
            kv_cache,
            slot_mapping,
        )
    dummy = torch.empty(0, device=qkv.device, dtype=qkv.dtype)
    return q, k, v, dummy


@triton.jit
def _store_fp8(x, scale, ptr, mask):
    scaled = x * (1.0 / tl.load(scale))
    fp8 = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(ptr, fp8, mask=mask)


@triton.jit
def _qknorm_rope_fp8_cache_kernel(
    qkv,
    q_weight,
    k_weight,
    cos,
    sin,
    positions,
    q_scale,
    k_scale,
    v_scale,
    q_out,
    slots,
    cache,
    tokens,
    qkv_stride,
    cos_stride,
    sin_stride,
    max_pos,
    slot_rows,
    max_slots,
    cache_kind_stride,
    cache_page_stride,
    cache_slot_stride,
    cache_head_stride,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    NORM_BIAS: tl.constexpr,
    WRITE_KV: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_STORE_TILES: tl.constexpr,
):
    heads: tl.constexpr = Q_HEADS + 2 * KV_HEADS if WRITE_KV else Q_HEADS
    unit = tl.program_id(0) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    row = unit // heads
    head = unit % heads
    live = row < tokens
    is_q = head < Q_HEADS
    is_v = head >= Q_HEADS + KV_HEADS
    col = tl.arange(0, BLOCK_D)
    base = qkv + row[:, None] * qkv_stride + head[:, None] * HEAD_DIM
    mask = live[:, None] & (col[None, :] < HEAD_DIM)
    x = tl.load(base + col[None, :], mask=mask, other=0).to(tl.float32)

    # Preserve BF16 rounding at both materialization boundaries of the
    # unfused norm / rope / quant path. V bypasses the norm and rotation.
    w_ptr = tl.where(is_q[:, None], q_weight + col[None, :], k_weight + col[None, :])
    w = tl.load(w_ptr, mask=mask & ~is_v[:, None], other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + EPS)
    y = (x * inv_rms[:, None] * (w + NORM_BIAS)).to(tl.bfloat16).to(tl.float32)

    pos = tl.load(positions + row, mask=live, other=0)
    rot = (col[None, :] < 2 * ROTARY_PAIRS) & ~is_v[:, None]
    rot_mask = mask & rot & (pos[:, None] >= 0) & (pos[:, None] < max_pos)
    partner = tl.where(col < ROTARY_PAIRS, col + ROTARY_PAIRS, col - ROTARY_PAIRS)
    partner_x = tl.load(base + partner[None, :], mask=rot_mask, other=0).to(tl.float32)
    partner_w_ptr = tl.where(
        is_q[:, None], q_weight + partner[None, :], k_weight + partner[None, :]
    )
    partner_w = tl.load(partner_w_ptr, mask=rot_mask, other=0).to(tl.float32)
    partner_y = partner_x * inv_rms[:, None] * (partner_w + NORM_BIAS)
    partner_y = partner_y.to(tl.bfloat16).to(tl.float32)
    rope_col = col % ROTARY_PAIRS
    c = tl.load(
        cos + pos[:, None] * cos_stride + rope_col[None, :], mask=rot_mask, other=1
    ).to(tl.float32)
    s = tl.load(
        sin + pos[:, None] * sin_stride + rope_col[None, :], mask=rot_mask, other=0
    ).to(tl.float32)
    sign = tl.where(col < ROTARY_PAIRS, -1.0, 1.0)
    rotated = y * c + sign[None, :] * partner_y * s
    qk = tl.where(rot, rotated, y).to(tl.bfloat16).to(tl.float32)

    if SPLIT_STORE_TILES:
        # When the Q and KV head boundaries align with the tile, the whole
        # CTA writes one kind of output. Skip the other output epilogue.
        is_q_tile = tl.program_id(0) % (heads // BLOCK_HEADS) < Q_HEADS // BLOCK_HEADS
    else:
        is_q_tile = False
    if not SPLIT_STORE_TILES or is_q_tile:
        q_ptr = (
            q_out + (row[:, None] * Q_HEADS + head[:, None]) * HEAD_DIM + col[None, :]
        )
        _store_fp8(qk, q_scale, q_ptr, mask & is_q[:, None])
    if WRITE_KV and not is_q_tile:
        slot = tl.load(slots + row, mask=live & ~is_q & (row < slot_rows), other=-1)
        kv_head = head - Q_HEADS - tl.where(is_v, KV_HEADS, 0)
        cache_offset = (
            slot // PAGE_SIZE * cache_page_stride
            + slot % PAGE_SIZE * cache_slot_stride
            + kv_head * cache_head_stride
        )
        kv_mask = (
            mask & ~is_q[:, None] & (slot[:, None] >= 0) & (slot[:, None] < max_slots)
        )
        kv_ptr = cache + cache_offset[:, None] + col[None, :]
        _store_fp8(qk, k_scale, kv_ptr, kv_mask & ~is_v[:, None])
        _store_fp8(x, v_scale, kv_ptr + cache_kind_stride, kv_mask & is_v[:, None])


def _paged_fp8_cache_geometry(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    block_kv_planes: bool,
) -> tuple[tuple[int, int, int, int], int, int] | None:
    """Element strides ``(kind, page, slot, head)``, block size and slot count.

    ``_qknorm_rope_fp8_cache_kernel`` addresses the paged store through those
    four strides and nothing else, so each Step5 KV layout is a host-side
    stride table rather than a kernel variant. The three layouts that reach
    here, each read back exactly the way its ``_split_kv_cache`` reads it:

    * split ``(2, B, N, H, D)`` -- K and V are separate planes of one
      allocation, so the four strides are the tensor's own.
    * packed BLNHC ``(B, H, N, 2D)`` (``VLLM_METAX_STEP5_BLNHC_TRIAL``) --
      ``FlashAttentionImpl._split_kv_cache`` reads it as
      ``transpose(1, 2).split(head_dim, -1)``, so V starts one ``head_dim``
      past K and every other axis keeps the tensor's stride.
    * DSA block-local K/V planes (additionally
      ``VLLM_METAX_STEP5_DSA_BLOCK_KV_PLANES``) -- the same tensor, which
      ``Step5DSAAttentionImpl._split_kv_cache`` reinterprets per block as
      ``[2, N, H, D]``. That ``view`` only holds when the block payload is
      internally contiguous, which is what the stride checks below assert.

    Returns ``None`` when the layout is none of these, which keeps the caller
    on the unfused norm / rope / quant / ``reshape_and_cache`` path.
    """
    if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return None
    if kv_cache.stride(-1) != 1:
        return None
    if kv_cache.ndim == 5:
        # ``_split_kv_cache`` early-outs to the split reader on any ndim != 4,
        # so the block-planes flag does not reach a five-dimensional cache.
        if int(kv_cache.shape[0]) != 2:
            return None
        if tuple(int(s) for s in kv_cache.shape[-2:]) != (num_kv_heads, head_dim):
            return None
        kind, page, slot, head = (int(s) for s in kv_cache.stride()[:-1])
        block_size = int(kv_cache.shape[2])
        return (kind, page, slot, head), block_size, int(kv_cache.shape[1]) * block_size
    if kv_cache.ndim != 4:
        return None
    blocks, heads, block_size, width = (int(s) for s in kv_cache.shape)
    if heads != num_kv_heads or width != 2 * head_dim:
        return None
    page, head_stride, slot = (int(kv_cache.stride(i)) for i in (0, 1, 2))
    if not block_kv_planes:
        return (head_dim, page, slot, head_stride), block_size, blocks * block_size
    if slot != heads * width or head_stride != width:
        return None
    kind = block_size * heads * head_dim
    return (kind, page, heads * head_dim, head_dim), block_size, blocks * block_size


def fused_qknorm_rope_fp8_cache_forward_impl(
    qkv: torch.Tensor,
    qnorm_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    layer_name: str,
    eps: float,
    norm_weight_bias: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize Q and insert paged K/V without separate BF16 Q/K/V tensors."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, layer, kv_cache, slots = get_attention_context(layer_name)
    q_scale, k_scale, v_scale = layer._q_scale, layer._k_scale, layer._v_scale
    write_kv = slots is not None and slots.numel() > 0
    geometry = (
        _paged_fp8_cache_geometry(
            kv_cache,
            num_kv_heads,
            head_dim,
            bool(getattr(layer.impl, "_block_kv_planes", False)),
        )
        if write_kv
        else None
    )
    supported_cache = not write_kv or (
        geometry is not None and slots.ndim == 1 and slots.stride(0) == 1
    )
    supported_layout = (
        qkv.dtype == torch.bfloat16
        and rotary_pairs > 0
        and qkv.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
        and qnorm_weight.is_contiguous()
        and knorm_weight.is_contiguous()
        and positions.is_contiguous()
        and positions.numel() == qkv.shape[0]
        and all(scale.numel() == 1 for scale in (q_scale, k_scale, v_scale))
    )
    dummy = qkv.new_empty((0,))
    if not (supported_cache and supported_layout):
        q, k, v = fused_qknorm_rope_forward_impl(
            qkv,
            qnorm_weight,
            knorm_weight,
            cos,
            sin,
            positions,
            head_dim,
            num_q_heads,
            num_kv_heads,
            rotary_pairs,
            eps,
            norm_weight_bias,
        )
        if write_kv:
            layer.impl.do_kv_cache_update(
                layer,
                k.view(-1, num_kv_heads, head_dim),
                v.view(-1, num_kv_heads, head_dim),
                kv_cache,
                slots,
            )
        return layer.query_quant(q, q_scale)[0], dummy

    tokens = qkv.shape[0]
    q_out = torch.empty(
        (tokens, num_q_heads * head_dim), device=qkv.device, dtype=torch.float8_e4m3fn
    )
    if not tokens:
        return q_out, dummy
    if write_kv:
        # Same element size, so the stride table carries over unchanged.
        cache = kv_cache.view(torch.float8_e4m3fn)
        assert geometry is not None
        cache_strides, block_size, max_slots = geometry
        slot_rows = int(slots.numel())
    else:
        cache = q_out
        cache_strides = (0, 0, 0, 0)
        block_size, slot_rows, max_slots = 1, 0, 0
        slots = positions
    block_heads = 4
    heads = num_q_heads + 2 * num_kv_heads if write_kv else num_q_heads
    # TP2 Step5 has eight four-head Q tiles and one four-head KV tile per row.
    # Keep the launch and reduction layout used by the existing FP8 kernel.
    split_store_tiles = (
        write_kv
        and tokens >= 8
        and (head_dim, num_q_heads, num_kv_heads) == (192, 32, 2)
    )
    _qknorm_rope_fp8_cache_kernel[(triton.cdiv(tokens * heads, block_heads),)](
        qkv,
        qnorm_weight,
        knorm_weight,
        cos,
        sin,
        positions,
        q_scale,
        k_scale,
        v_scale,
        q_out,
        slots,
        cache,
        tokens,
        qkv.stride(0),
        cos.stride(0),
        sin.stride(0),
        cos.shape[0],
        slot_rows,
        max_slots,
        *cache_strides,
        HEAD_DIM=head_dim,
        Q_HEADS=num_q_heads,
        KV_HEADS=num_kv_heads,
        ROTARY_PAIRS=rotary_pairs,
        PAGE_SIZE=block_size,
        EPS=eps,
        NORM_BIAS=norm_weight_bias,
        WRITE_KV=write_kv,
        BLOCK_HEADS=block_heads,
        BLOCK_D=triton.next_power_of_2(head_dim),
        SPLIT_STORE_TILES=split_store_tiles,
        num_warps=4,
    )
    return q_out, dummy
