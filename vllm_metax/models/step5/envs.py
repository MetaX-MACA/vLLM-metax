# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Step5 MetaX environment variables.

Set these switches before starting the serving process.
"""

import os
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT: bool = False
    VLLM_METAX_STEP5_SHARED_EXPERT_DISPATCH_OVERLAP: bool = False
    VLLM_METAX_STEP5_SHARED_EXPERT_OVERLAP_MIN_TOKENS: int = 256
    VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND: str = "deep_gemm"
    VLLM_METAX_STEP5_PREFILL_TOPK_TIES: str = "deep_gemm"
    VLLM_METAX_STEP5_PREFILL_SKIP_TOPK: bool = True
    VLLM_METAX_STEP5_MOE_FFN_BF16_ALL_REDUCE: bool = False
    VLLM_METAX_STEP5_FA_DIRECT_OUT: bool = True
    VLLM_METAX_STEP5_PREP_DEVICE_ASSERT: bool = False


def _prefill_topk_backend() -> str:
    backend = (
        os.getenv("VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND", "deep_gemm").strip().lower()
    )
    if backend not in ("deep_gemm", "triton"):
        raise ValueError(
            "VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND must be deep_gemm or triton, "
            f"got {backend!r}"
        )
    return backend


def _prefill_topk_ties() -> str:
    policy = (
        os.getenv("VLLM_METAX_STEP5_PREFILL_TOPK_TIES", "deep_gemm").strip().lower()
    )
    if policy not in ("logical_id", "atomic", "deep_gemm"):
        raise ValueError(
            "VLLM_METAX_STEP5_PREFILL_TOPK_TIES must be logical_id, atomic or deep_gemm, "
            f"got {policy!r}"
        )
    return policy


environment_variables: dict[str, Callable[[], Any]] = {
    # Opt in to overlapping the routed MoE down GEMM with DeepEP combine.
    "VLLM_STEP5_DSA_FORCE_STABLE_TOPK": lambda: bool(
        int(os.getenv("VLLM_STEP5_DSA_FORCE_STABLE_TOPK", "1"))
    ),
    "VLLM_STEP_CC_LEVEL": lambda: int(os.getenv("VLLM_STEP_CC_LEVEL", "0")),
    "VLLM_STEP5_DSA_INDEX_TP_SIZE": lambda: int(
        os.getenv("VLLM_STEP5_DSA_INDEX_TP_SIZE", "4")
    ),
    "VLLM_STEP5_ENABLE_QKVG_PROJ": lambda: bool(
        int(os.getenv("VLLM_STEP5_ENABLE_QKVG_PROJ", "0"))
    ),
    "VLLM_STEP5_FUSE_INDEXER_NORM": lambda: bool(
        int(os.getenv("VLLM_STEP5_FUSE_INDEXER_NORM", "1"))
    ),
    "VLLM_STEP5_O_PROJ_REDUCE_SCATTER": lambda: bool(
        int(os.getenv("VLLM_STEP5_O_PROJ_REDUCE_SCATTER", "0"))
    ),
    "VLLM_STEP5_SPARSE": lambda: bool(int(os.getenv("VLLM_STEP5_SPARSE", "0"))),
    "VLLM_STEP5_SPARSE_ATTENTION_IMPL": lambda: os.getenv(
        "VLLM_STEP5_SPARSE_ATTENTION_IMPL", "sparse_gqa"
    ),
    "VLLM_STEP5_SPARSE_DECODE_SPLIT_MAX": lambda: int(
        os.getenv("VLLM_STEP5_SPARSE_DECODE_SPLIT_MAX", "16")
    ),
    "VLLM_STEP5_SPARSE_INDEXER_ROPE_DIM": lambda: int(
        os.getenv("VLLM_STEP5_SPARSE_INDEXER_ROPE_DIM", "32")
    ),
    "VLLM_STEP5_SPARSE_PROXY_DIM": lambda: int(
        os.getenv("VLLM_STEP5_SPARSE_PROXY_DIM", "256")
    ),
    "VLLM_STEP5_SPARSE_REGION_BLOCK_SIZE": lambda: int(
        os.getenv("VLLM_STEP5_SPARSE_REGION_BLOCK_SIZE", "8")
    ),
    "VLLM_STEP5_SPARSE_TOPK": lambda: int(os.getenv("VLLM_STEP5_SPARSE_TOPK", "512")),
    # Replicate shared MLP weights across TP ranks and skip their TP reduction.
    # Bring-up path: DeepEP HT/LL, TP>1, no sequence parallelism only.
    # Read at model construction; changing this requires a server restart.
    "VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT": lambda: (
        os.environ.get("VLLM_METAX_STEP5_REPLICATE_SHARED_EXPERT", "0") == "1"
    ),
    # Overlap the shared expert with DeepEP dispatch on the aux stream.
    # Off unless set to 1. Token counts below the minimum stay on the serial
    # path, as do CUDA-graph captures.
    "VLLM_METAX_STEP5_SHARED_EXPERT_DISPATCH_OVERLAP": lambda: (
        os.environ.get("VLLM_METAX_STEP5_SHARED_EXPERT_DISPATCH_OVERLAP", "0") == "1"
    ),
    "VLLM_METAX_STEP5_SHARED_EXPERT_OVERLAP_MIN_TOKENS": lambda: int(
        os.environ.get("VLLM_METAX_STEP5_SHARED_EXPERT_OVERLAP_MIN_TOKENS", "256")
    ),
    # Prefill history selection. deep_gemm is the default; triton is the
    # sampled alternative. Set overrides before startup so profiling reserves
    # the chosen scratch.
    "VLLM_METAX_STEP5_PREFILL_TOPK_BACKEND": _prefill_topk_backend,
    # Tie policy for the Triton backend. deep_gemm is the default: it computes
    # a DeepGEMM reference and uses that history row when the kth score has
    # excess ties. atomic stays in Triton and admits cutoff ties inside one
    # row CTA. logical_id prefers smaller logical IDs. Ignored when the
    # backend itself is deep_gemm.
    "VLLM_METAX_STEP5_PREFILL_TOPK_TIES": _prefill_topk_ties,
    # Drop the prefill indexer entirely when no request in the step holds more
    # regions than ``topk``: top-k then keeps the whole history, so the scoring
    # GEMM, the selector and the pack cannot change the selection. Region top-k
    # is 512 regions of 8 tokens, so this covers prompts up to 4096 tokens.
    # Set 0 to keep scoring every prefill step (bisecting a mismatch).
    "VLLM_METAX_STEP5_PREFILL_SKIP_TOPK": lambda: (
        os.getenv("VLLM_METAX_STEP5_PREFILL_SKIP_TOPK", "1") == "1"
    ),
    # Reduce the MoE FFN output over TP in bfloat16 instead of fp32. Scoped to
    # the MoE branch of ``Step5DecoderLayer._forward_ffn``: the dense MLP and
    # the attention o_proj already reduce in bf16 and are unaffected. Under
    # ``fp32_residual_connection`` the promoted tensor is the *layer output*,
    # not the residual stream: the next fused add+rms-norm reads it in the
    # activation dtype anyway, so the fp32 ring transfer buys one rounding the
    # reduce is about to undo. On the T=8192 prefill shape the reduce drops
    # from 2.60ms to 1.33ms per layer (21 layers) and the two fp32 combine
    # casts go away. Numerics change: leave it off until an eval gate passes.
    "VLLM_METAX_STEP5_MOE_FFN_BF16_ALL_REDUCE": lambda: (
        os.getenv("VLLM_METAX_STEP5_MOE_FFN_BF16_ALL_REDUCE", "0") == "1"
    ),
    # Write the FA output straight into the caller buffer: FA2 through
    # ``varlen_fwd`` (read once when the wrapper is installed), FA3 through the
    # private ``_flash_attn_forward(out_=...)`` (needs a wheel whose out_ check
    # accepts the canonical [total_q, num_heads, dv] buffer with pack_gqa on,
    # i.e. after 9fe899c0). Set 0 to keep the copy path for both.
    "VLLM_METAX_STEP5_FA_DIRECT_OUT": lambda: (
        os.getenv("VLLM_METAX_STEP5_FA_DIRECT_OUT", "1") == "1"
    ),
    # Keep the device-side ``empty <= 1`` assertion in the paged-FA metadata
    # prep. It costs three extra launches per call (~40 us measured on
    # C600-U, which is over half of a decode prep), so it is off by default:
    # ``empty == 2`` still marks the rows paged FA cannot represent and the
    # post-FA scatter zeroes them. Turn it on to debug a metadata producer.
    "VLLM_METAX_STEP5_PREP_DEVICE_ASSERT": lambda: (
        os.getenv("VLLM_METAX_STEP5_PREP_DEVICE_ASSERT", "0") == "1"
    ),
    # Cast the grouped decode query to FP8 once for every KV head instead of
    # once per head. The cast is element-wise against the layer's single
    # per-tensor scale, so both forms write the same bytes, but the per-head
    # form also pays a contiguity copy and a launch per head; FA reads the
    # head slice through ``q_head_stride``, so the strided slice is legal.
    # Set 0 to go back to the per-head cast.
    "VLLM_METAX_STEP5_FA_HOIST_Q_CAST": lambda: (
        os.getenv("VLLM_METAX_STEP5_FA_HOIST_Q_CAST", "1") == "1"
    ),
}


def __getattr__(name: str):
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str) -> bool:
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
