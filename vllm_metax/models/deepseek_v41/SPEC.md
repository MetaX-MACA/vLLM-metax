# DeepSeek V4.1 MetaX specification

## 1. Identity and scope

- Registered architectures: `DeepseekV41ForCausalLM`,
  `DSparkDeepseekV4ForCausalLM`, and `DSparkV41DraftModel`.
- Target: vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
- Prior base: vLLM `v0.33.0`,
  `4ba787ec9959e566d3b587a796dff07673324da5`.
- Copy `vllm/models/deepseek_v41/` into `vllm_metax/models/deepseek_v41/`,
  keeping shared files and mapping `nvidia/` to `metax/`. Exclude the AMD
  implementation.
- `__init__.py` exposes `metax/vl_model.py:DeepseekV41ForCausalLM` as the main
  entry. Both draft registry keys resolve to
  `metax/dspark.py:DSparkDeepseekV4ForCausalLM`.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation and reason |
| --- | --- | --- | --- |
| Compressed KV | FP8/MXFP8 or NVFP4 records | 576-byte INT8 states | `metax/ops/kv_cache_int8.py` |
| SWA KV | Packed target record | Same 576-byte INT8 state format | `attention.py` dispatch |
| Sparse MLA | FlashMLA sparse/mega-attention | Local wrappers and sparse metadata | `metax/flashmla.py` |
| Indexer Q and K | FP8/MXFP4 quantization | INT8 Q/K with one FP32 scale per key, and software MXFP4 packing on the separate MXFP4 path | `attention.py:DeepseekV4Indexer` and `metax/ops/kv_cache_int8.py` |
| PCP and replay | Target collectives/graph | Explicit cache position/slot gather and MetaX replay wrappers | `attention.py`, `decoder_replay_layers.py` |
| Engram | FP8 table and UE8M0 scales | INT8 rows with FP32 group scales for W4A8 | `metax/engram.py:MacaInt8EngramEmbedding` |
| DSpark context KV | Native fused insert | Select the local INT8 or BF16 writer by the bound dtype and keep the native packed branch | `metax/dspark.py:_insert_context_kv` |
| Grouped output projection | CUDA grouped projection | BF16 grouped inverse RoPE and a separate mctlass block-32 FP8 path | `metax/flashmla.py:_o_proj` and `metax/ops/o_proj.py` |

NVIDIA-only mega-attention modules are copied for source completeness and
capability-gated. They are not selected on MACA.

## 3. Local model dependencies

- `common/` is the complete non-vendor target mirror, including decoder replay,
  RoPE, layout, query-quant, indexer-store, Engram, multimodal and vision
  helpers. Model-family imports resolve to this local mirror.
- `metax/` contains the complete NVIDIA-derived model, draft, replay,
  specialized-decode, FlashMLA and helper implementation with MACA changes.
- `quant_config.py` remains a target mirror. The package exports the
  registry-owned `MacaDeepseekV41FP8Config` as `DeepseekV4FP8Config`. Its
  `[32, 32]` FP8 method, ignored-layer matching, MXFP4 method and NVFP4
  rejection belong to `vllm_metax/registry/quant_config/deepseek_fp8.py`.
- Shared public APIs remain under `vllm.model_executor.models` and
  `vllm.models.common`.
- Replace upstream encoder attention selection with the local vision
  selector in `vllm_metax.models.vision`. Pass the selected backend into the
  model-local encoder graph setup so capture and replay agree on the backend.

## 4. Weights and compute

- Preserve target fused/shared-expert mappings, indexed layer arrays,
  checkpoint sharding, inverse RoPE, grouped `wo_a`, and TP/PCP collective
  ownership.
- `shard_fused_wqa_wkv` uses one token shard per TP rank followed by an
  all-gather from 2048 tokens. Cache-position propagation remains explicit
  across PCP ranks.
- `metax/vl_model.py:DeepseekV41ForCausalLM` supplies class-level name and
  packed-module mappings before construction. Map checkpoint ignore paths to
  `language_model.model.*` for excluded `wo_a`, Engram WKV and compressor
  projections. The scale-name defaults are `weight_scale` on the INT8 branch
  and `weight_scale_inv` on the FP8 branch. `load_weights` sorts mapped names
  so the child sees one contiguous `language_model.` group before expert
  finalization. Keep these changes until the target handles exclusions before
  construction and finalizes after consuming the whole child weight group.
- For main and DSpark loading, slice `attn_sink` on the TP rank's head range
  before copying into the padded local parameter. Keep expert finalization
  after the weight stream, including the wrapper's fallback post-load hook
  for the dummy loader.
- Use BF16/INT8 on C500. Each FP8/MXFP8/NVFP4 checkpoint or cache branch
  requires a backend that supports its exact format.

## 5. Attention and indexer cache

### Upstream CUDA packed caches

In target `common/ops/cache_utils.py`, the model-specific widths select
the cache record. V4.1 MXFP8 stores 512 E4M3 bytes followed by sixteen
UE8M0 scales per row, one scale per 32 dimensions. The 528-byte rows
include the rotated RoPE values. V4.1 NVFP4 stores 256 packed E2M1 bytes with
the even value in the low nibble, followed by 32 E4M3 scales, one per 16
dimensions. This 288-byte format serves compressed KV. In both formats
each state's scales immediately follow its data, and the page uses the
allocator stride. The target's V4 compatibility record uses separate data
and scale regions as described in the [V4 recipe](../deepseek_v4/SPEC.md).

Target `attention.py` derives indexer widths independently. FP8 uses 128
E4M3 bytes with one FP32 scale or four UE8M0 scales on the MX logits path.
MXFP4 uses 64 packed bytes plus four UE8M0 scales. On MACA the indexer uses
symmetric INT8 in the 132-byte layout.

### MACA INT8 DS-MLA compressed and SWA cache

- A paged state has 576 bytes: 512 INT8 value bytes and 64 bytes of scales.
- Values occupy `[0, block_size * 512)`; scales occupy the following
  `block_size * 64` bytes. This is block-segregated, not interleaved by token.
- Values are 448 NoPE plus 64 RoPE dimensions. There are 16 FP32 scales per
  state: 14 for NoPE and two for RoPE; each scale covers 32 dimensions.
- Quantization is symmetric with `scale = max(abs(x)) / 127`, floor
  `2^-30`, round-half-away-from-zero, clamp `[-127,127]`.
- `stride(-1) == 1`, `stride(-2) == 576`; `stride(0)` may include allocator
  padding. Page alignment is 576 bytes. Block size is expressed in stored
  states.

### Indexer cache

- The logical width is 132 bytes per stored state. The writer in
  `metax/ops/kv_cache_int8.py` places all 128-byte value rows before the
  scales. In a block of `n` states, state `i` uses offsets `128 * i` and
  `128 * n + 4 * i` for values and its FP32 scale, respectively.
- The indexer shares the physical block with the main cache. Its spec
  chooses 576-byte page alignment for the V4 compatibility packed record
  and 512 bytes otherwise, with extra sparse-logit stride constraints.
  Index and block-table units are stored states.

### Execution

- SWA-only layers use ratio 0 and do not own a compressed cache.
- Ratio-1 and ratio-2 layers share the kv-source compressed cache and use
  block sizes `attention_block_size / 1` or `/ 2`.
- Prefill gathers use explicit `cache_slot_mapping` and `cache_positions`;
  decode and mixed batches share the same top-k, indexer and cache slot units.
- DSpark consumes these cache objects and explicit positions. Its separate
  BF16 context writer applies GPT-J RoPE, skips negative slots and follows
  both block and row strides. The INT8 and native packed writers retain
  their own storage contracts.

## 6. Other execution contracts

- Preserve target layer topology, dense/MoE transitions, shared experts,
  sequence-parallel padding, and pipeline boundaries.
- The decoder replay path must use the same local layer classes and cache
  positions as eager execution; replay must not rebind an upstream decoder.

- PP intermediate tensors carry `hidden_states`, `pre_mix` and INT64
  `input_ids`. Later stages restore token IDs before Engram hashing and
  token-aware expert routing. With sequence parallelism, gather the sharded
  hidden states and pre-mix across TP before transport and shard the pre-mix
  when the receiving stage consumes it.
- `supports_aux_hidden_states_over_pp=True` declares this intermediate-state
  contract.

## 7. MACA porting recipe

Start from the target V4.1 model, draft, replay and specialized-decode
entries as one unit. Select the INT8 KV dispatch in `attention.py` and let
`compressor.py` write to the same cache object that the local attention wrapper
reads. Pass logical cache positions and physical slot mappings separately
through PCP, the indexer and graph metadata. Write gathered PCP KV with
the matching gathered slots, then pass an empty slot slice to the rank-local
Q op. Keep ratio-1 and ratio-2 cache source sharing and preserve SWA-only
layers. Copy the target sparse metadata contracts before substituting the
INT8 layout. Keep sparse candidate-only logits gated on supported FP8 or
MXFP4 formats and preserve software E2M1 packing where MACA lacks the CUDA
conversion instruction.

Propagate `input_ids` across PP before Engram hash and token-aware expert
selection. Keep the W4A8 Engram table's FP32 scale per 32 INT8 columns and
the identity fill of `1.0` for offloaded dummy tables. When the optional
global rotation is present, pass the rotated prior output as `gate_input`.
Preserve the Engram fallback and host-table placement guards. Build replay
metadata from the same per-layer state as eager execution. Keep bounded replay
behind `_decoder_replay_supported`, which excludes SP, PCP and ubatching.
Allocate graph scratch and specialized workspace for the selected paths.

The target's CUDA specialized-decode code includes CuTe top-k, NVFP4/MXFP8
kernels, distributed mHC boundaries and fused collectors. Keep imports lazy in
the local mirror. The local INT8 cache, per-request metadata and MACA sparse
attention remain the C500 execution path. Confirm the backend gate for each
vendor kernel before using it on a different chip.
