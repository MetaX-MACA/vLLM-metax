# MiniMax-M3 MetaX specification

## 1. Identity and scope

- Registered architectures: `MiniMaxM3SparseForCausalLM`,
  `MiniMaxM3SparseForConditionalGeneration`, `MiniMaxM3MTP`,
  `DSparkMiniMaxDraftModel`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0` (
  `4ba787ec9959e566d3b587a796dff07673324da5`).
- `README.md` is a design note. This file is the canonical model spec.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| Main sparse attention | `common/sparse_attention.py` and `nvidia/model.py::MiniMaxM3SparseAttention` admit MSA/CUTLASS | On the MACA Triton route use model-dtype queries and reject NVFP4 main KV | `common/sparse_attention.py::select_main_backend_and_impl_cls`, `metax/model.py::MiniMaxM3SparseAttention` |
| Prefill/decode tiles | `common/ops/sparse_attn.py` can process whole 128-token blocks | Process 16-token tiles under MACA shared-memory and MMA limits while retaining online-softmax state, padding and causal masks | `common/ops/sparse_attn.py::_gqa_sparse_fwd_kernel`, `_gqa_sparse_decode_kernel`, `_merge_topk_attn_out_kernel` |
| Indexer score/top-k | `common/indexer.py` and `common/ops/index_topk.py` have CUDA/ROCm selectors and launch budgets | Default to BF16 index keys and Triton, use one pipeline stage and floor the query MMA tile at 16. Keep shape-static split-K score and top-k grid budgets of 512 and 64 respectively | `common/indexer.py::select_indexer_impl_cls`, `common/ops/index_topk.py::minimax_m3_index_score`, `minimax_m3_index_decode_score`, `minimax_m3_index_decode` |
| Vision tower | `common/vision_tower.py` selects the vision backend | Use the local vision helper while preserving MiniMax mRoPE | `common/vision_tower.py`, `../vision.py` |
| Gemma norm and TP | `nvidia/model.py` uses NVIDIA fused reduce/norm paths | Preserve a single deferred FFN reduction and Gemma FP32 residual accumulation | `metax/model.py::fused_allreduce_gemma_rms_norm`, `MiniMAXGemmaRMSNorm.forward` |
| Draft hidden-state taps | Target M3 captures auxiliary states for a draft | Reduce a copy at the tap when the previous FFN deferred TP reduction, then add its residual. The live stream still reduces at the next norm | `metax/model.py::MiniMaxM3Model._maybe_add_hidden_state` |
| DSpark | `common/dspark.py` uses the target DFlash lifecycle | Build the local MiniMax draft with its checkpoint and Gemma normalization | `metax/dspark.py::MiniMaxM3DSparkForCausalLM` |

The target ROCm context-parallel guard and NVIDIA MSA rejection are retained.
An SM100 capability alias never enables MSA on MACA.
Keep the local Triton changes until a target backend supports the same cache
layout and masking under MACA resource limits. Reassess the hidden-state tap
when the target accounts for the deferred FFN reduction in its own tap.

## 3. Local model dependencies

- The complete target `vllm/models/minimax_m3/` tree is mirrored locally. The
  upstream AMD implementation is removed and the complete `nvidia/` tree is
  renamed to local `metax/`.
- `common/` retains the complete non-vendor indexer, sparse attention, vision
  tower, multimodal preprocessing and encoder graph implementation. Local
  `metax/` contains the complete NVIDIA-derived model and backend paths.
- The registered standalone draft resolves directly to `metax/dspark.py`
  and inherits the local `../qwen3_dflash.py` and `../qwen3_dspark.py` bases.
  The target-derived `common/dspark.py` and its context-KV helper remain in
  the mirror. The former `../minimax_m3_dspark.py` is a compatibility export.

## 4. Weights and compute

- Preserve checkpoint expert/linear maps, destination-dependent scales,
  hybrid load sessions, Gemma accumulation, and TP reductions.
- `metax/weight_loading.py::resolve_weight_scale_name` checks the fused or
  expert destination before converting `weight_scale_inv` to `weight_scale`.
  Keep strict packed-shard coverage across the text, multimodal and MTP load
  paths in `metax/model.py` and `metax/mtp.py`. The mixed MXFP8 and group-16
  NVFP4 expert route uses `../../registry/quant_config/minimax_m3.py`.
- Gemma RMSNorm uses FlashInfer for supported unquantized inputs. The local
  Triton normalization handles BF16 rows and produces MXFP8 only for a
  compatible consumer. Its import does not initialize the CuTe indexer.
  The PyTorch fallback accumulates residuals in FP32.
- Preserve sigmoid routing, correction bias, shared experts, and dense/MoE
  layer selection. Import the SM100 CuTe MXFP8 dense fusion only on CUDA
  SM100. On MACA the dense path runs gate/up projection, clamped SwiGLU,
  and down projection with their selected linear kernels.
- C500 uses BF16 and supported INT8 experts. CUDA-only NVFP4/MSA paths are not
  selected.
- `expert_dtype: "fp4"` checkpoints select group-32 E2M1/E8M0 routed experts on
  the local W4A16 path. Packed weights remain uint8, E8M0 scales preserve their
  exponent bytes, and every local gate/up/down shard is validated before kernel
  preparation. The FP8 registry selects `../../registry/quant_config/minimax_m3_mxfp4.py`
  for this branch. It requires BF16 activations, group/shard alignment,
  non-interleaved SwiGLU-OAI and the native fused MoE provider. FP8 linears
  and shared experts remain on the FP8 path.

## 5. Attention and cache

- Main KV cache is `[blocks, num_kv_heads, block_size, 2 * 128]` with BF16
  storage on C500 and allocator-provided strides. K/V writers use token slot
  IDs; negative padding slots are skipped.
- The indexer key cache is key-only `[blocks, 1, block_size, 128]`, BF16 on
  C500. Index block size is 128 tokens and pages align with the main cache
  group.
- The fused Q/K normalization + RoPE + insert path writes main K/V and index K
  in one launch, then scores index rows and selects physical sparse blocks.
- The shared top-k buffer is
  `[round_up(max_num_batched_tokens, 4), num_index_heads / TP, topk_blocks]`
  `int32`. Token-major storage is transposed only for attention reads.
- Top-k block IDs are physical block IDs in stored-block units. Prefill,
  decode, mixed batches and speculative decode preserve split-K and causal
  sentinel handling.

- The fused cache-insert extension preserves in-place writes by default.
  The model-local wrapper checks the registered schema. Older mcoplib kernels
  implement the in-place branch and receive the arguments they expose. The
  optional write-elision path requires the newer kernel.
  `write_qkv=False` requires an FP8 Q destination without a separate `q_out`
  and skips packed QKV stores while still updating the cache.

## 6. Other execution contracts

- Sparse attention allocates model-dtype queries on the MACA Triton path
  and projects QKV once before cache insertion. The fused MXFP8 epilogue
  and FP8 query output remain gated to the CUDA backend.
- Preserve multimodal encoder graph state, mRoPE and video position paths.
- Bundled MTP constructs the local sparse/MoE `MiniMaxM3DecoderLayer` and
  preserves the parent model's cache position and selected block units.
  Standalone DSpark fills its draft context cache through the draft's own
  Gemma Q/K norms and projection.
- Dense MLP and shared-expert accumulation occur before the single required
  tensor-parallel reduction.

## 7. MACA porting recipe

Use the target MiniMax loader order and local sparse attention/indexer.
Preserve input aliases and the FP32 residual sum in Gemma RMSNorm. Use the
local Triton norm helper for eligible BF16 rows and select its MXFP8 output
only when the following GEMM accepts that format. Keep CuTe, MSA, NVFP4
indexer and grouped GEMMs behind their hardware checks and lazy imports.

Propagate `write_qkv` through `metax/attention_ops.py`, the stable Torch schema
and C++ declaration in `csrc/libtorch_stable/`, and the native cache-insert
kernel. The wrapper reads the registered native schema to select the
25-argument form with KV scales or the 26-argument form with `write_qkv`.
The 25-argument ABI supports default packed writes. Retire the compatibility
branch once the selected native providers implement the target schema. Test
dense and sparse insert, default writes, and FP8-Q-only output through the
actual provider before claiming coverage.

Keep the target DSpark implementation in `common/dspark.py` and use
`metax/dspark.py` for the registered draft. `rename_checkpoint_weights`
strips the standalone DSpark checkpoint prefix, flattens `.decoder_layer.`
and maps `final_norm` to `norm`. `map_draft_quant_config` aligns the
compressed-tensors regex exclusions before constructing layers and auxiliary
heads. For context KV, preserve each layer's registered QKV quantization,
slice K/V after its Q width, and apply the layer's Gemma K norm with
`weight + 1`. The registered wrapper starts the draft at the target layer
offset and preserves the draft vocabulary and Markov/confidence heads.

`../../patch/bugfix/minimax_m3_draft_config.py` selects the standalone draft
checkpoint and independent quantization. The 0.34 target recognizes
`DSparkMiniMaxDraftModel`. Before dropping the patch, verify the target also
discovers the standalone path and preserves independent draft quantization.
Compare the local config override, context fill and rollback positioning for
the actual drafter. The CUDA MSA/NVFP4 variants have separate index packing
and scratch layouts that require their own cache contracts.
