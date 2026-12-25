# Qwen4Exp MetaX specification

## 1. Identity and scope

- Registered architectures: `Qwen4ExpForCausalLM`,
  `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0` (
  `4ba787ec9959e566d3b587a796dff07673324da5`).
- Scope includes QSA attention/index selection, PLE and n-gram embedding,
  hyper-connections, GDN, text/vision state, and MTP.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| QSA selection | `nvidia/qsa_indexer.py::QSAIndexer.forward` consumes target metadata and paged selector kernels | Preserve the target metadata and dispatch local Triton selection and block expansion | `metax/qsa_indexer.py::QSAIndexer.forward`, `metax/ops/qsa_indexer.py` |
| Sparse attention launch | `nvidia/ops/qsa.py` uses NVIDIA architecture tables | Dispatch BF16 sparse attention to C500-tuned grouped-token FMA/MMA/FlashAttention-subpage kernels (`VLLM_METAX_QSA_C500_FAST_ATTN=1`, default) with FP32 sigmoid output gating; keep the capped `BLOCK_N<=16`, `BLOCK_M>=16`, `num_stages=1` split-K Triton fallback for FP8 caches or opt-out (`VLLM_METAX_QSA_C500_FAST_ATTN=0`) | `metax/ops/qsa.py`, `metax/ops/qsa_c500.py` |
| Hyper-connection | `nvidia/hyperconnection.py` can fuse the CuTe-DSL down projection and SiLU | Use separated projection and SiLU, with local CustomOps and corresponding fake implementations | `metax/hyperconnection.py::GatedResidual._down_and_inject`, `metax/ops/hc.py` |
| Low-latency GEMM | `nvidia/low_latency_gemm.py` can select NVIDIA CuTe-DSL | Disable this dispatch on MACA | `metax/low_latency_gemm.py::_runtime_ok`, `enable_qwen4_exp_low_latency_gemm` |

The target dtype-equality guard between Q and compressed K and 64-column
logits rounding remain active.

Retain the local kernel and launch changes until the target backend meets MACA
resource limits and preserves cache, token-position, and top-k contracts. Use
the target SP rule once before local hyper-connection reductions. Reassess
the separated CuTe-DSL routes when equivalent kernels are available on MACA.

## 3. Local model dependencies

- The complete target `vllm/models/qwen4_exp/` model tree is mirrored under
  `vllm_metax/models/qwen4_exp/`. The upstream `amd/` implementation is removed;
  the complete `nvidia/` tree is renamed to local `metax/` and all model-family
  imports are rewritten to this local mirror.
- `common/`, `common/ops/`, model entry/config code and the renamed `metax/`
  implementation are retained even where unchanged. Qwen3.5, Qwen3Next and
  Qwen3-VL resolve through local model modules outside the Qwen4Exp directory.
  Model construction, ordinary full attention and MTP use local entries.
- The registered attention imports `common/qsa.py`, `common/qsa_indexer.py`
  and `metax/qsa_indexer.py`. The older `common/qsa_cache.py`,
  `metax/indexer_qsa.py`, selector fallback and JIT warmup modules are inactive
  in this path. Their previous cache padding and warmup are historical behavior.
- The model constructs shared `QwenGatedDeltaNetAttention`. The local
  `metax/gdn.py::Qwen4ExpGatedDeltaNetAttention` graph-break subclass has no
  registered construction path.

## 4. Weights and compute

- Preserve hyper-connection sharding, GDN state, QSA projections, and MTP
  mappings, including the draft output head and state tensors. The combined
  hyper-connection projection loads down and injection as two logical shards.
  Pass alignment rows as `padding_size` so the loader zero-initializes them.
- The vision tower uses `vision_config.quantization_config`, or
  `vision_config.compression_config` when the first field is absent. An
  explicit `null` disables vision quantization. Checkpoints that omit both
  fields use the model-level configuration. For Flash-Next W8A8 checkpoints
  exported with BF16 vision weights and a global `Linear` target, set
  `--hf-overrides '{"vision_config":{"quantization_config":null}}'`.
- Target `nvidia/ngram_embedding.py::Qwen4ExpNGramEmbedding.load_weights`
  recognizes both packed NVFP4 `.weight` and `.weight_scale` shards. The
  local `metax/ngram_embedding.py` has the NVFP4 prefetch/decoding path but
  only handles `.weight` in its checkpoint-shard branch. Reconcile the source
  difference using both shard payloads, their dtype checks and loader ownership.
- C500 uses BF16 activations and supported W8A8 linears. NVFP4/FP8
  lookup requires the corresponding table backend.

## 5. Attention and cache

- `metax/qsa.py::Qwen4ExpQSAImpl` reads main K/V through the transposed
  `[blocks, states, kv_heads, 2 * head_dim]` view and splits K/V over the last
  dimension. BF16 is the C500 path. The source also has an e4m3 main KV route
  with `uint8` allocation and per-tensor scales. Validate compatible FP8
  storage/view and kernel dispatch before enabling it. The local sparse kernel
  lacks the target's raw `uint8` software decoder below CUDA capability 8.9.
- The main block size must be a multiple of 16. This backend rejects prefill
  and decode context parallelism, dual-chunk RoPE, and KV quantization schemes
  supplied through the quantization config.
- Raw QSA key rows are BF16 vectors of `indexer_head_dim=128`. When MRoPE is
  used, exact three-axis int64 positions follow the key at
  `round_up(128, 4)` BF16 offsets, consuming 12 BF16 positions.
- `common/qsa_indexer.py::QSARawKeyCache` sets ring capacity to
  `round_up(compress_ratio + num_speculative_tokens, compress_ratio)`. Capacity
  divides the attention block size and holds committed and speculative rows.
- `common/qsa_indexer.py::QSACompressedKeyCache` uses one row per completed
  group with no legacy 3072-byte per-layer padding. Its allocator derives the
  physical stride for BLNHC or BLHNC. `metax/qsa_indexer.py::QSAIndexer`
  defaults the compressed cache to BF16 and has a plain e4m3 option with no
  per-row scale payload. Raw ring keys remain BF16 in both cases.
- Producer/consumer units are: logical token position -> group boundary ->
  compressed row/block index -> physical page from block table -> key row.
  Prefill, decode, mixed batches and MTP use the same explicit positions.

## 6. Other execution contracts

- PLE gate operates on BF16/FP16 `key/value/hidden`; `hidden` contains
  `hyper_connection` repeated groups. It normalizes key/query, computes the
  signed square-root gate, applies the value, then normalizes the convolution
  output.
- Hyper-connection sequence-parallel gathers are applied exactly once before
  MoE/local ownership changes.
- N-gram embedding preserves target hash arithmetic and int64 overflow
  semantics.
- Target `nvidia/ple_layer.py::Qwen4ExpPLELayer` exports aligned prefill
  checkpoints through its cache spec and `_short_conv_dilated_dispatch`.
  Local `metax/ple_layer.py` omits that exporter and its spec overrides.
  Reconcile this divergence before using scheduler-managed PLE checkpoints.
- The local VL constructor uses `self.use_deepstack` for the non-first PP
  rank guard, where the target checks for presence of the config attribute.
  Reconcile empty and nonempty deepstack configurations when porting it.

## 7. MACA porting recipe

Carry Q and compressed K in the same dtype, preserve the int32 index units
and round the logits width to the target 64-column multiple. Use local
`qwen3_next.Qwen3NextAttention` for ordinary full attention and the projection
method QSA uses before cache preparation. Keep local Qwen3.5 and Qwen3-VL
model components for GDN and multimodal dispatch.

Build PLE/n-gram tables using the target sharding, hash and padding contracts.
Keep local lookup/normalization and use a stream only where the projection
ordering permits it. Apply the target SP rule once before the hyper-connection
reduction. Map the draft layer and output head to the corresponding local
Qwen4Exp MTP, preserving state tensors when switching target worker APIs.

## NIXL configuration and backend capability

`metax/model.py::Qwen4ExpModel.__init__` calls `metax/pd.py::validate_pd_config`
before checkpoint loading. The guard accepts the built-in `NixlConnector`
with GPU cache buffers, PP=1, hybrid cache management, and DS convolution
state layout. When MTP is configured, it requires the matching sequential draft.
The registered backend `metax/qsa.py::Qwen4ExpQSABackend` currently returns
`False` for connector capability. Any enablement must reconcile both gates
and preserve QSA circular storage, GDN recurrence, replicated PLE state, and
speculative scratch exclusion across producer and consumer.
