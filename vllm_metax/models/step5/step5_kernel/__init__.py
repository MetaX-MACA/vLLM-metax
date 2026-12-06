# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Public surface of the MetaX Step5 kernel package.

This module only re-exports. Registration of the ``maca_*`` custom ops is an
import side effect owned by ``norm_rope_ops.py``, so importing this package
still installs them, but the mechanism lives in ``norm_rope_ops``.

Layering, from the bottom:

* ``_common`` -- byte-view / copy / gate-materialize primitives shared by every
  kernel module.
* ``qknorm_rope``, ``indexer_norm_rope`` -- Norm+RoPE kernels.
* ``q_quant_fp8`` -- the FP8 query quantization (mcoplib/Triton
  split) plus the ``step5_q_quant_fp8`` op and the SWA takeover
  that swaps ``Attention.query_quant``.
* ``norm_rope_ops`` -- their ``torch.ops.vllm.maca_*`` registration, with the
  fake impls ``torch.compile`` traces against.
* ``router_bias`` -- the Mcoplib biased-top-k operator, the only backdrop
  behind ``kernels.router_bias_func``.
* ``union_bitset``, ``decode_sparse_meta`` -- region selection primitives.
* ``topk`` -- region top-k: the decode selector, the prefill pack contract, and
  the Triton prefill backend that ``VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND``
  selects against DeepGEMM. The decode selector is ``topk.decode_sparse_meta``
  and is imported from ``topk`` directly: re-exporting it here would put the
  function and the ``decode_sparse_meta`` module on one package attribute, and
  the import system hands out whichever of the two was bound last.
* ``csa_paged`` -- the paged CSA summary cache: kernels, shared state, the
  per-layer update and the model-facing wiring.
* ``logits`` -- indexer logits.
* ``prepare_fa_meta`` -- paged-FA metadata prep (block_table / cu_seqlens /
  empty) for both the decode and the prefill word layouts; ``decode_attn_out``
  -- the decode-side post-FA output scatter.
* ``decode_summary_layout``, ``sparse_attn`` -- FA metadata and the MetaX FA
  adapter.

Deliberately outside this package, with what decides it:

* ``layernorm`` -- it carries ``Step5RMSNorm`` and
  ``Step5IndexerLayerNorm`` next to the norms, so it is a layer factory as
  much as a kernel.
* ``model_ops`` -- those custom ops wrap model behaviour (the attention
  entry, MoE dispatch, gate materialization), not an operator.
* ``dsa_sparse_gqa`` -- it holds the seven Triton kernels it launches, but
  also drives ``Step5SparseSummaryCache``; lifting it here would make this
  package depend on a model-layer class.

Semantics follow ``kernel.py``; Hopper WGMMA/TMA layouts are not used.

Known naming debt (deliberately not fixed yet -- see the rename discussion):

* ``decode_sparse_meta`` is honestly decode-only: it converts selected top-k
  region ids into the packed word format and can fill the FA metadata in the
  same launch. Its prefill counterpart is ``topk.prefill_sparse_meta``.
* The packed-word format is still defined in four modules --
  ``prepare_fa_meta`` (``DECODE_PHYS_SHIFT``/``PREFILL_VALID_SHIFT``),
  ``sparse_attn`` (``DECODE_PHYS_SHIFT`` again), ``topk``
  (``DECODE_PHYS_SHIFT`` and ``PREFILL_REGION_VALID_SHIFT``), and plain
  ``<< 32`` literals inside ``decode_sparse_meta``'s kernels. Two numbers,
  three names: a change to the layout has to find all five.
"""

from __future__ import annotations

from .csa_paged import (
    PROXY_DIM,
    REGION_BLOCK_SIZE,
    PagedCSALayerState,
    PagedCSAState,
    csa_paged_begin_step,
    ensure_summary_cache_reset_override,
    get_paged_state,
    paged_summary_update,
)
from .logits import (
    decode_paged_logits_q1,
    decode_paged_logits_q4,
    prefill_paged_logits_per_request,
)
from .qknorm_rope import HEAD_DIM
from .norm_rope_ops import (
    fused_indexer_norm_rope_forward_impl,
    fused_qknorm_rope_cache_forward_impl,
    fused_qknorm_rope_forward_impl,
)
from .sparse_attn import (
    Fp8KvCacheScales,
    PAGE_SIZE,
    sparse_attention_decode,
    sparse_attention_prefill,
)
from .q_quant_fp8 import install_for_attention as install_query_quant_takeover
from .topk import (
    candidate_capacity,
    prefill_sparse_meta,
    prefill_sparse_meta_all_regions,
    region_topk_ids,
    region_topk_pack,
)

__all__ = [
    "Fp8KvCacheScales",
    "candidate_capacity",
    "HEAD_DIM",
    "PAGE_SIZE",
    "PROXY_DIM",
    "REGION_BLOCK_SIZE",
    "PagedCSAState",
    "PagedCSALayerState",
    "csa_paged_begin_step",
    "get_paged_state",
    "paged_summary_update",
    "fused_indexer_norm_rope_forward_impl",
    "fused_qknorm_rope_cache_forward_impl",
    "fused_qknorm_rope_forward_impl",
    "ensure_summary_cache_reset_override",
    "install_query_quant_takeover",
    "sparse_attention_decode",
    "sparse_attention_prefill",
    "prefill_paged_logits_per_request",
    "prefill_sparse_meta",
    "prefill_sparse_meta_all_regions",
    "region_topk_ids",
    "region_topk_pack",
    "decode_paged_logits_q1",
    "decode_paged_logits_q4",
]
