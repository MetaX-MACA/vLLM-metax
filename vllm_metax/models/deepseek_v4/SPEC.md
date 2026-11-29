# DeepSeek V4 MetaX specification

## 1. Identity and scope

- Registered architectures: `DeepseekV4ForCausalLM`,
  `DeepSeekV4MTPModel`, and `DSparkDraftModel`.
- Target: vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
- Prior base: vLLM `v0.33.0`,
  `4ba787ec9959e566d3b587a796dff07673324da5`.
- Copy `vllm/models/deepseek_v4/` into `vllm_metax/models/deepseek_v4/`,
  keeping shared files and mapping `nvidia/` to `metax/`. Exclude the AMD,
  XPU and CPU implementations.
- The package exports `DeepseekV4ForCausalLM` from `metax/model.py`,
  `DeepSeekV4MTP` from `metax/mtp.py` and `DSparkDeepseekV4ForCausalLM`
  from `metax/dspark.py` for the three plugin registrations.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation and reason |
| --- | --- | --- | --- |
| Main KV cache | Packed FP8 DS-MLA `uint8` records | Plain BF16 rows | `MacaDeepseekV4Attention`; C500 does not execute FP8 cache arithmetic |
| Sparse indexer cache | FP8 or MXFP4 packed rows | INT8 `uint8` rows with FP32 scales | `MacaDeepseekV4Indexer`, `fused_indexer_q_rope_int8_quant` |
| Compressor | CUDA CuTeDSL/Triton | BF16 or INT8 local Triton | `MacaDeepseekCompressor` |
| Sparse MLA | CUDA FlashMLA | MetaX FlashMLA wrapper and Triton gathering | `metax/flashmla.py` |
| Router GEMM | Target CUTLASS/CuteDSL tiers | FP32 `_C` router kernel plus `torch.mm` epilogue | `metax/gate_linear.py` |
| MegaMoE | SM100 DeepGEMM | Ordinary MoE only; unsupported MegaMoE rejects | `metax/model.py` |
| Decode indices | Request and block-table lookup | Clamp masked addresses before forming pointers and pack the valid slots | `common/ops/cache_utils.py:ComputeGlobalTopkIndicesAndLensKernel` |
| Decode heads | FlashMLA query preparation | Zero-pad to 64 or 128 local query heads | `metax/flashmla.py:MacaDeepseekV4FlashMLAAttention` |

Enable the packed FP8/FP4 implementations only with a chip and kernel
provider that support the exact cache record and arithmetic.

## 3. Local model dependencies

- Local `common/` is the complete non-vendor target mirror, including RoPE,
  partial-state storage, EPLB, multimodal preprocessing, sparse-MLA metadata,
  and common ops. MACA-only extensions live in `common/ops/*_metax` helpers.
- Main, MTP and DSpark are under `metax/`. Attention and compressor retain the
  model-root paths. `metax/compressor_base.py` owns the local compressor state
  and `sparse_mla_metax.py` provides the local sparse MLA backend.
- Public framework APIs under `vllm.model_executor.models.{utils,interfaces,
  registry,config,adapters}` and `vllm.models.common` remain upstream.
- Bind each plugin registration to its local package export. Retain the
  model-local vision helpers used by V4.1. The V4 draft imports use local
  `qwen3_dspark`, `deepseek_mtp` and `deepseek_v2` helpers.

## 4. Weights and compute

- Sample `DeepSeek-V4-Flash-0731-smq-w8a8` uses BF16 runtime dtype,
  compressed-tensors dynamic INT8 token activations, channel INT8 weights,
  seven transformer layers, 64 Q heads, one KV head, head dimension 512,
  256 routed experts, six active experts, and one shared expert.
- Checkpoints may contain BF16, FP8, or FP4 expert weights. C500 execution is
  BF16/INT8; checkpoint storage does not imply FP8 or FP4 compute support.
- DSpark maps checkpoint `mtp.<i>` quantization prefixes to draft
  layers at `num_hidden_layers + i` and maps `mtp.0.main_proj`
  separately, before constructing quantized projections. Preserve the
  `VLLM_METAX_USE_QUANT_MAIN_PROJ` gate on `main_proj` and the quantization
  config passed to the separate `context_wkv_proj`.
- Pass the `e_proj` and `h_proj` prefixes to the MTP quant selector. Slice
  checkpoint `attn_sink` on the TP head range before copying to the actual
  part of the padded parameter in the main, MTP and DSpark loaders. Keep draft
  expert finalization after weight loading.
- Preserve fused WQ-A/WKV projections, grouped `wo_a`, sharded `wo_b`, EPLB
  logical-to-physical maps, shared experts, indexed layer arrays, and TP/PP/
  EP/DCP collective ownership. Grouped inverse RoPE and output projection run
  after attention and before MoE ownership changes.

## 5. Attention and indexer cache

### Upstream CUDA packed caches

For `fp8_ds_mla`, upstream `attention.py` publishes a 584-byte state.
`common/ops/cache_utils.py` stores all 576-byte data rows before the
scale region in each page. Each data row has 448 E4M3 NoPE bytes and 64
BF16 RoPE values (128 bytes). The scale region gives each row seven UE8M0
scales covering 64 values each and a padding byte. The page stride may add
padding to a multiple of 576. The reader computes the data and scale offsets
from the physical page and stored-state ordinal.

The upstream indexer stores 128 FP8 key values with one FP32 scale or four
UE8M0 scales on the MX logits path. Its MXFP4 states have 64 packed value bytes
and four UE8M0 scales. The indexer cache spec declares the compressed state
ratio. Its CUDA backend and the main cache dtype determine page alignment.

### MACA main/SWA BF16 cache

- Shape is `[num_blocks, block_size, 512]`, BF16, one KV head.
- The last dimension is 448 NoPE plus 64 RoPE values; it is contiguous and
  has no packed scale bytes. A token row is 1024 bytes.
- The cache spec declares BF16 and alignment 512. The allocator may pad the
  physical page/block stride; producers and consumers use `stride(0)`.
- Compressed caches store `tokens_per_state == 1`, `4`, or `128` as selected
  by `compress_ratios`; compressed block size is the attention block size
  divided by the ratio. SWA-only layers reuse the shared SWA cache.

### Lightning-indexer INT8 cache

- The logical width is 132 bytes per stored state. The INT8 writer in
  `common/ops/fused_compress_quant_cache_metax/int8.py` places all value rows
  before all scales. For `n` stored states and state `i`, the value offset
  is `128 * i` and the FP32 scale offset is `128 * n + 4 * i`.
- The scale covers all 128 values. The packed cache is `uint8`, shape
  `[num_blocks, block_size / compress_ratio, 132]`; block size is in stored
  states, while slot and gather indices are also stored-state units.
- `fused_indexer_q_rope_int8_quant` applies interleaved GPT-J RoPE to the last
  64 dimensions, rounds RoPE through BF16, performs symmetric INT8
  round-half-away-from-zero quantization, and folds the Q scale into the
  index weights.
- The pool-owned indexer cache intentionally has no page alignment. The
  indexer page is a subpage of the shared physical block and retains the
  allocator-provided block/head extent.

Allocation, compressor write, gather, sparse top-k, prefill/decode split,
mixed batches, C4/C128 compression, SWA, and MTP/DSpark use these same
physical block and logical slot units. Top-k/gather workspace width is
`round_up(top_k + window_size + max_image_tokens, 128)` and is `int32`.

## 6. Other execution contracts

- Router shapes include `(256,5120)` through 48 tokens, `(352,4096)`,
  `(256,8192)`, and the retained MetaX `(256,6144)` path.
- DSpark block size in the baseline sample is five. MTP owns its draft block,
  inverse-RoPE/grouped projection state, and cache-position lifecycle across
  load and replay.
- Sequence-parallel gathers and reductions preserve the target order: MoE may
  consume local tokens and return local outputs; callers perform any required
  final gather or reduction exactly once.
- For opt-in source-packed W8A8 MoE, the shared `packed_moe_adapter.py` sets
  `_metax_source_packed_norm`. Keep the FFN input unnormalized at the mHC
  boundary and let the paired RMSNorm and INT8 packing path own normalization.
  The default path keeps normalization fused in mHC.
- Keep the `maca_fused_inv_rope_fp8_quant_kernel` name for the local CustomOp
  so its schema can coexist with upstream imports. Revisit the distinct
  name when activation guarantees a single schema registration.

## 7. MACA porting recipe

Use the target attention wrapper to configure `DeepseekV4GroupedWoA`. Keep
the group count per TP shard. The non-BF16 weight path calls `grouped_forward`
before flattening into `WoB`. The C500 BF16 path calls
`metax/ops/o_proj_metax.py:deep_gemm_bf16_o_proj` and keeps the inverse RoPE
output in BF16. That grouped einsum reads `wo_a.weight` directly, so exclude
`wo_a` from adapter targets until the local BF16 path applies its deltas.
Keep the FP8 path hardware-gated and keep fused RopeQuant disabled with LoRA.

Keep wkv/wgate merged and emit FP32 state via
`DeepseekV4CompressorKVScoreLinear`. Use the local fused Triton stores on MACA
and preserve the guard around CPU metadata checks during FULL graph capture.
Feed explicit token positions and allocator block spans through the SWA and
compressed cache paths. Short contexts must have valid top-k rows even when
all keys fit. Clamp addresses before masked loads and keep invalid slots `-1`,
with length zero on padded tokens. Verify inverse RoPE head packing and output
strides before replacing a backend.

Use the local qwen3_dspark helpers. Compute draft logits with `skip_gather=True`
for each TP rank and let the target `DraftLogitsCache` row mapping select the
logit rows. Allocate the pre-`hc_head` residual buffer only for drafters that
consume it. DSpark reads the auxiliary hidden states instead. A later decoder
layer can reuse the residual storage after attention has consumed it. The
first layer must treat the initial x alias as read-only.
