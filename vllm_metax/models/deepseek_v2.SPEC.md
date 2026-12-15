# DeepSeek V2/V3, V3.2 and GLM MoE-DSA

## 1. Identity and scope

- Registered architectures: `DeepseekV2ForCausalLM`,
  `DeepseekV3ForCausalLM`, `DeepseekV32ForCausalLM`,
  `GlmMoeDsaForCausalLM`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0` (
  `4ba787ec9959e566d3b587a796dff07673324da5`).
- `DeepseekV2ForCausalLM` and `DeepseekV3ForCausalLM` follow the upstream
  `vllm/model_executor/models/deepseek_v2.py` baseline in local
  [`deepseek_v2.py`](deepseek_v2.py). The plugin also registers V3.2 to the local
  V3 class and GLM MoE-DSA to the local GLM subclass. The upstream
  `vllm/models/deepseek_v32/__init__.py` dispatches both to
  `nvidia/model.py::DeepseekV32ForCausalLM` with `attention.py::DeepseekV32Attention`
  on CUDA. Use those paths when reviewing CUDA behavior for these two variants.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| Sparse indexer | Packed FP8 index cache/top-k | The local flat model allocates packed FP8 only for explicit `indexer_kv_dtype == "fp8"`. It uses BF16 keys and the unquantized Q path for the BF16 fallback. | `Indexer`, `DeepseekV32IndexerCache`, `MacaDeepseekV32IndexerBackend`, and the locally registered `MacaSparseAttnIndexer` |
| Quantized indexer WK | FP8 WK with scales loads into fused BF16 shard 0 | Keep INT8 WK checkpoint support, per-axis scale-group checks, E8M0 decoding, and the fused BF16 destination for both storage formats. | `_try_load_fp8_int8_indexer_wk` |
| MLA | CUDA sparse MLA | Local MLA backends | local `deepseek_v2.py` with framework MLA |
| MoE | Target CUDA methods | MetaX fused MoE dispatch | registry/MoE contracts |
| Low-latency QKV | `min_latency_fused_qkv_a_proj` | Use the distinct `mx_min_latency_fused_qkv_a_proj` registration to avoid collision when both model modules load. | `DeepSeekV2FusedQkvAProjLinear.forward` and its real/fake registrations |
| JoyAI draft routing | Layer index and MoE configuration determine routing | A 40-layer JoyAI backbone has a dense draft layer at index 40. Select it before checking sequence-parallel MoE. | `DeepseekV2DecoderLayer.__init__` and [draft config rewrite](../patch/bugfix/draft_config_overrides.py) |

No upstream concrete model inheritance or construction is permitted.

## 3. Local model dependencies

- The flat model owns the DSA indexer and decoder classes. It uses the shared
  vLLM layer, loader and interface APIs and the MetaX MLA/top-k layers. The
  [sparse indexer module](../registry/custom_ops/layers/sparse_attn_indexer/sparse_attn_indexer.py)
  registers the MetaX CustomOp and supplies the model's fused Q RoPE/FP8 helper.
- Preserve the checkpoint identity through the draft config rewrite. The decoder
  recognizes `joyai_llm_flash` or the retained `joyai_dense_mtp` flag.

## 4. Weights and compute

- Sample `GLM-5_2-W8A8-dummy-3layers` has hidden size 6144, three layers,
  64 Q/KV heads, QK 192 NoPE + 64 RoPE, V head 256, 256 routed experts, eight
  active experts, one shared expert, and `index_topk=2048`.
- Preserve target MLA, sparse indexer, DSA top-k, MoE/shared-expert mappings,
  PP/EP/TP ownership, and checkpoint loading.
- Use BF16/INT8 on C500. Packed low-precision paths require a backend that
  supports the selected cache dtype and the model's weight format.

## 5. Attention and indexer cache

- MLA K/V uses the runtime attention block size and config-derived 576
  semantic head dimensions where selected. Cache layouts remain framework
  `MLAAttentionSpec` layouts with allocator strides.
- `DeepseekV32IndexerCache` binds a block-major key-only view by squeezing the
  singleton head axis. At `index_head_dim=128` the BF16 row stores 256 payload
  bytes without a per-token scale. The FP8 row stores 128 payload bytes and four
  scale bytes before allocator padding. Keep Q dtype, scale folding, K insertion
  and top-k scoring on compatible paths. The shape/platform-gated fused Q helper
  produces FP8 and needs a matching cache and scoring path.
- `index_topk=2048` and `index_head_dim=128` for the GLM dummy sample. Backbone
  top-k buffers retain `int32` token IDs. [Draft iteration sharing](deepseek_mtp.SPEC.md)
  uses the draft layers' own buffers.
- `index_topk_pattern="FFS"` and `index_topk_freq=4` determine which layers
  own an indexer. MTP never starts with a skipped/uninitialized top-k buffer.

## 6. Other execution contracts

- Preserve grouped top-k correction bias, shared experts, MLA inverse
  projection, and pipeline ownership.
- Preserve the main model's FF/S layer ownership and start draft iteration sharing
  only after the first step has filled its top-k buffers.

## 7. MACA porting recipe

Port the target loader and keep the local DSA/MLA backend selection used by the
`GlmMoeDsaForCausalLM` alias. Use target `get_fused_shared_expert_layers` with
the actual EPLB setting. The loader uses membership in this set to choose
between a separate shared projection and an appended fused expert slot.
The live MoE layers determine whether their backend enables fusion. For W8A8, pass the model
activation dtype to KV-B projection so the MACA linear method performs dynamic
activation quantization. Select indexer dtypes from the implemented Q/K paths
and verified backend capabilities. Reassess the separate CUDA V3.2/GLM decoder
and attention path, including its fused norms, sequence-parallel flow, and
GLM low-latency GEMM selection, when aligning the flat registration.
