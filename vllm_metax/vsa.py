# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Block-sparse BF16 attention over explicit per-head routing tables."""

import math

import torch

from vllm_metax import envs


def is_available(device: torch.device) -> bool:
    """Check the operand device and the source-built extension."""
    if device.type != "cuda" or envs.USE_PRECOMPILED_KERNEL:
        return False
    if not torch.cuda.is_available() or "C550" not in torch.cuda.get_device_name(
        device
    ):
        return False
    if not hasattr(torch.ops._C, "metax_vsa_forward"):
        try:
            import vllm_metax._C_stable_libtorch  # noqa: F401
        except ImportError:
            return False
    return hasattr(torch.ops._C, "metax_vsa_forward")


def validate_routes(indices, counts, num_blocks):
    """Check bounds and uniqueness once per routing table. Synchronizes the GPU."""
    capacity = indices.shape[-1]
    used = torch.arange(capacity, device=indices.device) < counts[..., None]
    invalid = ((indices < 0) | (indices >= num_blocks)) & used
    if ((counts < 0) | (counts > capacity)).any().item() or invalid.any().item():
        raise ValueError("invalid KV count or active KV block ID")
    ids = indices.masked_fill(~used, num_blocks).sort(dim=-1).values
    if ((ids[..., 1:] == ids[..., :-1]) & (ids[..., 1:] < num_blocks)).any().item():
        raise ValueError("duplicate active KV block ID")


def vsa_forward(
    q, k, v, indices, counts, block_size, *, scale=None, out=None, check=True
):
    """Return BF16 output and FP32 natural-log LSE, without a backward pass.

    counts: int32 [..., N // block_size]. indices: int32 [..., N // block_size, K].
    Only indices[..., :count] are read in each row. Empty rows yield (0, -inf).
    Supply check=False only for previously validated, unchanged routing tables.
    An optional pair of preallocated outputs must have independent storage.
    """
    if block_size not in (64, 128):
        raise ValueError("block_size must be 64 or 128")
    if q.ndim not in (3, 4) or q.shape[-1] != 128 or not q.is_cuda:
        raise ValueError("expected BF16 [..., sequence, 128] on a MetaX GPU")
    n = q.shape[-2]
    if q.numel() == 0 or n % block_size or q.numel() >= 2**31:
        raise ValueError("use complete blocks and fewer than 2^31 tensor elements")
    if any(x.dtype != torch.bfloat16 or x.shape != q.shape for x in (q, k, v)):
        raise ValueError("Q/K/V must be BF16 with matching shapes")
    rows = n // block_size
    if counts.shape != (*q.shape[:-2], rows) or indices.shape[:-1] != counts.shape:
        raise ValueError("routing table shape mismatch")
    if counts.dtype != torch.int32 or indices.dtype != torch.int32:
        raise ValueError("indices and counts must be int32")
    if not 1 <= indices.shape[-1] <= rows or indices.numel() >= 2**31:
        raise ValueError("invalid routing table capacity")
    if not is_available(q.device):
        raise RuntimeError(
            "VSA requires the C550 source extension and USE_PRECOMPILED_KERNEL=0"
        )
    if out is None:
        out = (
            torch.empty_like(q),
            torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device),
        )
    o, lse = out
    if (
        o.shape != q.shape
        or o.dtype != q.dtype
        or lse.shape != q.shape[:-1]
        or lse.dtype != torch.float32
    ):
        raise ValueError("incorrect output shapes or dtypes")
    tensors = (q, k, v, indices, counts, o, lse)
    if any(x.device != q.device or not x.is_contiguous() for x in tensors):
        raise ValueError("use contiguous tensors on a single device")
    if any(x.data_ptr() % 16 for x in (q, k, v, o)):
        raise ValueError("Q, K, V and output must be 16-byte aligned")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise ValueError("inference-only. Disable autograd before calling")
    scale = 128**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    addrs = [x.untyped_storage().data_ptr() for x in tensors]
    if addrs[-1] in addrs[:-1] or addrs[-2] in addrs[:-2]:
        raise ValueError("output storage must not alias inputs or other outputs")
    if check:
        validate_routes(indices, counts, rows)

    heads = q.numel() // (n * 128)
    torch.ops._C.metax_vsa_forward(
        o.view(heads, n, 128),
        lse.view(heads, n),
        q.view(heads, n, 128),
        k.view(heads, n, 128),
        v.view(heads, n, 128),
        indices.view(heads, rows, -1),
        counts.view(heads, rows),
        block_size,
        scale,
    )
    return o, lse
