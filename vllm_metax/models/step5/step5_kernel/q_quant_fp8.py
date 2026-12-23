# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""FP8 quantization of the Step5 query: the kernel, and the two ways it is used.

Both Step5 attention paths need an FP8 query when the KV cache is FP8, and both
compute

    out = fp8(clamp(float(q) * (1 / q_scale), -448, 448))

with the layer's **per-tensor** ``q_scale``.  One implementation, two entry
points:

* the DSA path calls :func:`quantize_query_fp8` directly
  (``sparse_attn._quantize_fp8_query``);
* the SWA layers are quantized by vLLM inside ``Attention.forward``
  (``self.query_quant(query, self._q_scale)``), so this module also registers
  ``torch.ops.vllm.step5_q_quant_fp8`` and swaps that per-layer instance --
  see :func:`install` below.

Why one module: the math, the split policy and the takeover all move together.
The only piece that must be importable *without* the custom-op machinery is the
kernel itself, which is why ``sparse_attn`` imports this module and never the
other way round.

Byte equality is a machine gate, not a claim: ``agent_workspace/qquant_probe/``
(``probe_qquant.py``, ``gate_q_quant.py``, ``gate_swa_takeover.py``) compares it
against mcoplib's ``static_scaled_fp8_quant`` and vLLM's
``QuantFP8.forward_native`` over a scale sweep, exact zeros and the +-448
boundary, on the production shapes.

The mcoplib/Triton split exists because the two launch paths have different
fixed costs:

* ``torch.ops._C.static_scaled_fp8_quant`` (mcoplib) is a C++ op: ~18-20 us
  floor, but only ~150-210 GB/s of streaming bandwidth.
* the Triton kernel below is launched from Python: ~27 us floor, but ~1.1 TB/s.

Measured on C600-U (tokens x 3072, us per call): mcoplib wins up to ~512 tokens
(1.57M elements: 31.7 vs 32.7), the Triton kernel wins from ~1024 tokens on
(3.15M elements: 29.1 vs 56.1) and by 5.3x at the prefill shape
(67.9 vs 360.2 for 8192 tokens = 25.2M elements).  DSA decode runs this eagerly
(``step5_dsa_attention_with_output`` breaks capture), so the Python launch cost
is paid every step there and small sizes stay on mcoplib.

The SWA takeover exists because vLLM's own version, ``QuantFP8.forward_native``
(mul by reciprocal, clamp, cast), is fused by ``torch.compile`` into
``triton_poi_fused__to_copy_clamp_mul_reciprocal_2`` -- one kernel, but 119.9 us
per layer at 517 GB/s where ours is 68-77 us.  Swapping the *instance* keeps
vLLM's source untouched and leaves every other ``QuantFP8`` user (MoE input
quant, KV-cache quant) alone.  The call must be an opaque op: it runs inside a
compiled region, so a raw Triton launch there would graph-break -- the same
boundary ``norm_rope_ops`` draws for the Norm+RoPE kernels.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Row width mcoplib's kernel wants: one block per row, 256 threads sweeping
# 16-wide vectors.  Rows only stay full when the width is a multiple of it.
_QUANT_ROW_VEC = 4096

# Crossover measured between 1.57M and 3.15M elements; 2 MiB of bf16 input is
# comfortably on the Triton side and leaves the decode shapes on mcoplib.
_TRITON_MIN_ELEMS = 1 << 21

_TRITON_BLOCK = 4096
_TRITON_WARPS = 2

_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _q_quant_kernel(x_ptr, out_ptr, scale_ptr, numel, BLOCK: tl.constexpr):
    """``fp8(clamp(x * (1/scale)))`` -- mcoplib's kernel body, flat and masked."""
    inv = 1.0 / tl.load(scale_ptr)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = x * inv
    y = tl.minimum(tl.maximum(y, -_FP8_MAX), _FP8_MAX)
    tl.store(out_ptr + offs, y.to(tl.float8e4nv), mask=m)


def use_triton(numel: int, dtype: torch.dtype) -> bool:
    """Whether this shape takes the Triton kernel (also the gate's contract)."""
    return numel >= _TRITON_MIN_ELEMS and dtype == torch.float8_e4m3fn


def _quantize_mcoplib(
    query: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    row = int(query.shape[-2]) * int(query.shape[-1])
    numel = query.numel()
    width = _QUANT_ROW_VEC if numel % _QUANT_ROW_VEC == 0 else row
    torch.ops._C.static_scaled_fp8_quant(
        out.view(-1, width), query.view(-1, width), scale
    )


def _quantize_triton(
    query: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    numel = query.numel()
    _q_quant_kernel[(triton.cdiv(numel, _TRITON_BLOCK),)](
        query.reshape(-1),
        out.reshape(-1),
        scale,
        numel,
        BLOCK=_TRITON_BLOCK,
        num_warps=_TRITON_WARPS,
    )


def quantize_query_fp8(
    query: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP8 query: ``fp8(clamp(query * (1/scale)))``.

    ``scale`` is the layer's per-tensor ``q_scale`` (one element on device).
    ``query`` must be contiguous; every call site feeds ``query.contiguous()``.
    Large shapes take the Triton kernel, small ones mcoplib -- both produce the
    same bytes (see the module docstring for the measured crossover).
    """
    if scale.numel() != 1:
        raise ValueError(
            f"q quantization needs a per-tensor scale, got {scale.numel()} elements"
        )
    if not query.is_contiguous():
        raise ValueError(
            "q quantization needs a contiguous query, got "
            f"shape={tuple(query.shape)} stride={tuple(query.stride())}"
        )
    if out is None:
        from vllm.platforms import current_platform

        out = torch.empty(
            query.shape, dtype=current_platform.fp8_dtype(), device=query.device
        )
    if use_triton(query.numel(), out.dtype):
        _quantize_triton(query, scale, out)
    else:
        _quantize_mcoplib(query, scale, out)
    return out


# /---------------------- SWA takeover (torch.ops.vllm) --------------------/
#
# ``Attention.forward`` (vLLM ``model_executor/layers/attention/attention.py``)
# quantizes the query before FA when the cache is FP8:
#
#     if self.query_quant is not None:
#         if self.impl.supports_quant_query_input:
#             query, _ = self.query_quant(query, self._q_scale)     # :507
#
# ``self.query_quant`` is a per-layer ``QuantFP8(static=True, ...)``. Replacing
# that instance is the whole takeover: vLLM keeps working, and the math is the
# one below.

_OP_NAME = "step5_q_quant_fp8"
_QUANT_ATTR = "query_quant"
_ORIGINAL_ATTR = "_step5_original_query_quant"


def _q_quant(
    query: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``QuantFP8.forward_native``'s math, through the dispatched quantizer."""
    return quantize_query_fp8(query, scale), scale


def _q_quant_fake(
    query: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms import current_platform

    return (
        torch.empty(
            query.shape,
            dtype=current_platform.fp8_dtype(),
            device=query.device,
        ),
        scale,
    )


direct_register_custom_op(
    op_name=_OP_NAME,
    op_func=_q_quant,
    mutates_args=[],
    fake_impl=_q_quant_fake,
)


class Step5QueryQuant(torch.nn.Module):
    """Drop-in for a layer's ``QuantFP8``: same call contract, our kernel.

    Must be an ``nn.Module``: ``Attention.query_quant`` is a child module of the
    layer (``QuantFP8`` is a ``CustomOp``, which extends ``nn.Module``), and
    ``nn.Module.__setattr__`` refuses to replace it with a plain object.
    """

    def __init__(self, original) -> None:
        super().__init__()
        self.original = original
        # ``QuantFP8`` exposes these; keep them for anyone who inspects us.
        self.static = getattr(original, "static", True)
        self.group_shape = getattr(original, "group_shape", None)

    def forward(self, x, scale=None, scale_ub=None, use_triton=False):
        if x.dtype == torch.float8_e4m3fn and scale is not None:
            # The fused Step5 norm/rope/insert op already used this q_scale.
            return x, scale
        if scale is None or not torch.is_tensor(scale) or int(scale.numel()) != 1:
            # Per-head or dynamic: only vLLM's own instance can do it.
            return self.original(x, scale, scale_ub, use_triton)
        return torch.ops.vllm.step5_q_quant_fp8(x, scale)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return "Step5QueryQuant()"


def eligibility(module) -> tuple[bool, str]:
    """Whether this attention layer can be swapped, and why not when it cannot."""
    quant = getattr(module, _QUANT_ATTR, None)
    if quant is None:
        return False, "no query_quant"
    if isinstance(quant, Step5QueryQuant):
        return False, "already swapped"
    if not getattr(quant, "static", False):
        return False, "dynamic quantization"
    scale = getattr(module, "_q_scale", None)
    if not isinstance(scale, torch.Tensor):
        return False, "no tensor q_scale"
    count = int(scale.numel())
    if count != 1:
        return False, f"q_scale.numel()={count}"
    cache = str(getattr(module, "kv_cache_dtype", "") or "")
    if not cache.startswith("fp8"):
        return False, f"kv_cache_dtype={cache}"
    return True, ""


def _as_modules(modules) -> tuple:
    """Accept one layer or an iterable of them.

    ``Step5Attention.__init__`` swaps its own ``self.attn`` (a single
    ``Attention``), while model-level callers pass ``iter_attention_modules``.
    Accepting both keeps the call site readable and, more importantly, keeps a
    bare layer from being iterated (``TypeError: 'Attention' object is not
    iterable`` at model construction).
    """
    if isinstance(modules, torch.nn.Module) or not hasattr(modules, "__iter__"):
        return (modules,)
    return tuple(modules)


def install(modules, *, dry_run: bool = False) -> dict[str, int]:
    """Swap ``query_quant`` on every eligible module; returns a per-reason count."""
    report: dict[str, int] = {}
    for module in _as_modules(modules):
        ok, reason = eligibility(module)
        if not ok:
            report[reason] = report.get(reason, 0) + 1
            continue
        if not dry_run:
            setattr(module, _ORIGINAL_ATTR, module.query_quant)
            module.query_quant = Step5QueryQuant(module.query_quant)
        report["swapped"] = report.get("swapped", 0) + 1
    if report.get("swapped"):
        # ``vllm_metax.*`` INFO is filtered out; warning_once keys on the args,
        # so a run reports each distinct outcome exactly once.
        logger.warning_once(
            "step5 query quant takeover: %s",
            ", ".join(f"{k}={v}" for k, v in sorted(report.items())),
        )
    return report


def install_for_attention(layer) -> bool:
    """Swap one vLLM ``Attention`` layer; returns whether it was swapped."""
    return bool(install(layer).get("swapped"))


def uninstall(modules) -> int:
    """Restore the original ``query_quant`` objects; returns how many."""
    restored = 0
    for module in _as_modules(modules):
        original = getattr(module, _ORIGINAL_ATTR, None)
        if original is None:
            continue
        module.query_quant = original
        delattr(module, _ORIGINAL_ATTR)
        restored += 1
    return restored


def iter_attention_modules(model) -> list:
    """Modules that carry a ``query_quant`` attribute (vLLM ``Attention``)."""
    return [m for m in model.modules() if hasattr(m, _QUANT_ATTR)]
