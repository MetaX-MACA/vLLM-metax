# DeepSeek V2/V3, V3.2 and GLM MoE-DSA

## 1. Identity and scope

- Registered architectures: `DeepseekV2ForCausalLM`,
  `DeepseekV3ForCausalLM`, `DeepseekV32ForCausalLM`,
  `GlmMoeDsaForCausalLM`.
- Target vLLM `v0.33.0`,
  `4ba787ec9959e566d3b587a796dff07673324da5`; prior vLLM `v0.32.0`.
- Implementation is the complete local `deepseek_v2.py`.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| Sparse indexer | CUDA FP8 index cache/top-k | INT8 by default, explicitly selected BF16 or FP8 | local indexer and registry dispatch |
| MLA | CUDA sparse MLA | Local MLA backends | local `deepseek_v2.py` with framework MLA |
| MoE | Target CUDA methods | MetaX fused MoE dispatch | registry/MoE contracts |
| Draft/index sharing | Target semantics | Explicit local indexer lifetime | local decoder/MTP |

No upstream concrete model inheritance or construction is permitted.

## 3. Local model dependencies

- The local flat model imports public framework APIs and the local
  `vllm_metax.model_executor.models` Qwen/DeepSeek helpers.
- Import audit reports no prohibited concrete implementation or unresolved
  dynamic import.

## 4. Weights and compute

- Sample `GLM-5_2-W8A8-dummy-3layers` has hidden size 6144, three layers,
  64 Q/KV heads, QK 192 NoPE + 64 RoPE, V head 256, 256 routed experts, eight
  active experts, one shared expert, and `index_topk=2048`.
- Preserve target MLA, sparse indexer, DSA top-k, MoE/shared-expert mappings,
  PP/EP/TP ownership, and checkpoint loading.
- The C500 indexer paths use INT8 and BF16

## 5. Attention and indexer cache

- MLA K/V uses the runtime attention block size and config-derived 576
  semantic head dimensions where selected. Cache layouts remain framework
  `MLAAttentionSpec` layouts with allocator strides.
- The [shared indexer policy](AGENT.md) resolves `auto` to INT8.
  Explicit BF16 stores 128 values directly (256 bytes per token) with no
  scale. Explicit FP8 requires device and runtime FP8 support.
- For INT8 and FP8, each token occupies 132 bytes. Each physical page
  stores its 128-byte K vectors first and then its FP32 scales. The
  writer and readers use the allocator page stride.
- The local fused query path handles BF16 queries for the FP8 indexer
  cache on supported devices, with query head width 128 and RoPE width 64.
  The INT8 and BF16 cache formats use their separate query preparation.
- The INT8 indexer quantizes each rotated Q head and folds its FP32 scale
  into the scoring weights. The shared MACA indexer quantizes and inserts
  rotated K by slot, skipping padding slots, before the INT8 prefill
  gather or paged decode reads the values and scales.
- `index_topk=2048` and `index_head_dim=128` for the bound sample. The top-k
  buffer retains `int32` token IDs and is reused by MTP when index sharing is
  enabled.
- `index_topk_pattern="FFS"` and `index_topk_freq=4` determine which layers
  own an indexer. MTP never starts with a skipped/uninitialized top-k buffer.

## 6. Other execution contracts

- Preserve grouped top-k correction bias, shared experts, MLA inverse
  projection, and pipeline ownership.
- MTP index sharing reuses the parent indexer only after the target iteration
  state is available; it must not read an unwritten buffer.

## 7. Chip scope and validation

- Bound sample: `GLM-5_2-W8A8-dummy-3layers`, TP1 dummy smoke.
- The INT8 cache writer passed offline MACA compilation and Triton
  interpretation for strided pages, padding slots and FP32 scales.
  GPU write/gather and serving validation are pending.
- Final acceptance requires normal-entry prefill, two-token decode,
  concurrent batches, and `tools/batched_test --infer`.

## 8. Open obligations

- Final model evidence is recorded in validation.
- Validate the FP8 indexer on supported hardware.
