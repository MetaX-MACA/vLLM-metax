<!--
SPDX-License-Identifier: Apache-2.0
2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
-->

# Step5 MetaX port: vLLM 0.33 source reconciliation

## Identity and scope

- Target plugin branch: `step5-033-dev`. The initial migration starts at `e2631b73` and targets vLLM 0.33 `4ba787ec9959e566d3b587a796dff07673324da5`. Shared-path checks use the container build at that vLLM revision.
- Prior MetaX source: `vllm-metax-step4` branch `mx/v0.27.0-dev` at `d1ef06934835aa2bb73438d61535eb2af85b49f2`. Every file here except the documented adaptations below is byte-identical to that Step5 implementation.
- Local registrations: `Step5ForCausalLM` and `Step5MTP` in `models/__init__.py`. The Step5 tool parser and reasoning parser are not registered by the plugin because vLLM 0.33 already ships both (see below). The model, private kernels, and Step5 KV transfer packages remain a v0.27-shaped implementation, not a mirror of `vllm/models/step5`; checkpoint, multimodal and runtime coverage are unverified.

## Difference matrix and dependencies

| Contract | Current MetaX source | vLLM 0.33 integration consequence |
| --- | --- | --- |
| Main attention KV | `model.py` builds the attention layer and Step5 DSA implementation. | Must use the target attention spec, cache layout and block IDs. |
| CSA summary KV | A private paged sidecar binds to the owner attention's kernel KV view. Each kernel page holds one FP8 summary and one FP32 scale per eight tokens. | CSA uses the owner's kernel block table and slot mapping. The summary has no scheduler KV group. |
| Summary memory accounting | The MetaX cache builder charges the sidecar payload and scale bytes per owner manager block. | Fixed PD raw-tail slots remain outside the page budget. |
| Page lifecycle | Both runners mirror scheduler zeroing and copy-on-write on the owner's summary pages. | Manager IDs expand to kernel pages when the owner allocation uses virtual blocks. |
| P/D transfer | Step5 NIXL and Mooncake code exports summary pages; the NIXL raw-tail path registers a separate request-slot slab. NIXL registration checks that its KV owner exists and each slot has the exact byte width derived from the configured raw-tail row count. NIXL receive planning matches pools by owner layer, rejects duplicate/invalid remote pool declarations, and keeps PP stage subsets distinct. For P_TP > D_TP, split local handles now keep the request-slot descriptors whole between attention and any SSM descriptors, so they are not divided by the SSM shard count. | Reconcile with the final cache ownership model; avoid transferring a summary page twice through both managed KV and private sidecar registration. Handshake, transfer, and restore remain unverified on 0.33. |
| DeepGEMM Python entry points | `step5_kernel/region_deep_gemm.py` owns the Step5 region-indexer decode/prefill and region top-k wrappers, including the paged scorer capability check and FP8 MMA probe. These are called by `step5_kernel/logits.py` and `step5_kernel/topk.py`. | Import compatibility is restored in source. The installed DeepGEMM build must still provide the underlying native functions; their numerical behavior is unverified. |
| Native package boundary | Verified on the **0.27 Step5 image** (python 3.12, torch `2.10.0+metax3.9.0.5.c600ul`, MACA `3.9.0.17`): `mcoplib 0.4.16+gfe896ce` exports all seven Step5 `torch.ops._C` operators plus `mcoplib.op.indexer_norm_rope` and `router_bias_topk`; `deep_gemm 0.6.0` exports `bf16_csa_compress_region` with `return_summary_fp32`/`summary_fp32_offsets`/`summary_fp8_offsets`, `fp8_paged_region_indexer_logits`, `fp8_region_indexer_logits` and `fp32_indexer_topk_selector_region_pack`. `vllm_metax/models/step5/tools/native_probe.py` reproduces the check. | The **0.33 line** runs torch `2.13.0+metax3.10.1.3` / MACA `3.10.1.3`, so those 0.27-line builds do not load there and `requirements/maca_private.txt` must not pin them: a 0.27-line `mcoplib` pin would downgrade torch to 2.10. The 0.33 image supplies builds from its own torch/MACA line; gate every image with `vllm_metax/models/step5/tools/native_probe.py --assert`. `torch.ops._C` belongs to the last-loaded extension named `_C`, so the probe imports `vllm_metax._custom_ops` first; without it every operator reads as missing. |
| Shared expert fused weights | `shared_expert_grouped.py` combines routed and shared FP8 weights in one allocation. It checks gate/up and down weight widths, 128x128 FP8 weight-scale geometry, routed token counts, activation block-scale shape/device, and input/output device consistency before mutation; then it constructs the external grouped GEMM and prepares all combined tensors before rebinding the original parameters. The unpack kernel writes routed groups to the original output and only the actual `T` rows of the final shared group to the shared output. | Invalid inputs, a missing GEMM implementation, or allocation failure leave the original weights intact. GPU numerical validation remains pending. |
| Router padding mask | `step5_kernel/router_bias.py` reads a one-dimensional boolean mask on the gating tensor's device using a nonnegative token offset. | Invalid mask layout, device, dtype, or offset now raises before launching the router operation. GPU routing results remain unverified. |
| RMSNorm output buffers | `layernorm.py` rejects an ordinary RMSNorm output buffer on another device. The fused residual path deliberately sends an FP32 norm result to the MoE router while the activation is BF16. | The native fused op's complete output-dtype contract and numerical behavior remain unverified. |
| Sparse indexer input packing | `step5_kernel/indexer_norm_rope.py` packs q/k/z and positions for one native indexer op. It now checks all four inputs have the same token count and device before the pack kernel reads them. | Shape and device mismatches fail before a GPU read; native numerical behavior remains unverified. |
| Sparse top-k inputs | `step5_kernel/topk.py` passes score rows and their valid lengths to the decode selector, and score rows, lengths, positions, request IDs and block table to the prefill selector. It now validates row counts and devices before either native selector is called. | Malformed metadata fails at the Python boundary; native top-k selection and packing remain numerically unverified. |
| Prefill union metadata | `step5_kernel/sparse_attn.py` validates the original request-boundary and row-owner tensors before constructing group-major virtual requests. `step5_kernel/union_bitset.py` then builds region-page unions and FA query/key boundaries, checking packed words, counts, virtual row owners, and boundaries for integer dtype and a common CUDA device. Empty-row writes check row count/device and use a contiguous mask. The optional single-request block-table reorder discards out-of-range physical region pages before lookup. | The active grouped prefill producer supplies int32 buffers on one device. The optional block-table reorder is not passed by the current Step5 production caller. FA output and page-order correctness still need GPU component evidence. |
| MTP model-private path | `mtp.py` constructs draft layers, rotates `spec_step_idx` across the configured MTP layers, loads draft weights, and exposes local MoE expert metadata. The EPLB update rejects a physical-expert count below the logical count before changing model state. Checkpoint `.transformer.` aliases are normalized before fused/expert mappings. The MTP loader applies the main model's shared-expert and FP8 KV-scale name mapping, loads both packed and separate per-expert MoE formats, and fills initial EPLB expert replicas. When completeness checking is enabled, it records successful shards for ordinary fused QKVG/QKV, gate/up weights and scales, expert W13 weights and scales; a direct full-parameter load also satisfies that parameter. The specialized fused QKV-indexer keeps its own load-state check, and sparse indexer projections must report a loaded checkpoint weight. | A single shard can no longer mark these packed mapped parameters complete. Per-expert coverage, actual quantized checkpoint layouts, draft output, and expert-map updates still require component/model evidence. `mtp_guard.py` patches vLLM runner/proposer functions and remains a separate framework compatibility review. |

The current local model directory is a copy of the earlier MetaX Step5 implementation, not yet a complete vLLM 0.33 upstream model mirror. The bundled static import audit, started from `model.py` and `mtp.py`, traversed 45 reachable local Python files and found zero prohibited upstream concrete-model imports and zero nonliteral dynamic imports. Its 66 public framework boundaries still require target API and runtime dispatch review. Private configuration, weight mapping, MoE, MTP, and multimodal coverage remain to be reconciled against the exact target checkout.

## v0.27 to v0.33 API reconciliation

Each row was checked against the v0.33 source; the framework's own Step5 code
under `vllm/models/step5/` supplies the target contract.

| Host API used by the 0.27 source | vLLM 0.33 | Local adaptation |
| --- | --- | --- |
| `vllm.model_executor.layers.batch_invariant.linear_batch_invariant` | moved to `vllm.model_executor.determinism.batch_invariant` | import updated in `model.py` |
| `vllm.utils.torch_utils.is_quantized_kv_cache` | moved to `vllm.v1.kv_cache_interface`, as the rest of the plugin already assumes | import updated in `sparse_attention.py` |
| `Attention.forward(..., kv_cache_dummy_dep=...)` | argument removed; the same ordering is expressed by passing no keys/values | `model.py` calls `attn(q, None, None)` when the fused preparation already wrote the cache |
| `Attention.calculate_kv_scales` and `torch.ops.vllm.maybe_calc_kv_scales` | both removed | guarded with `getattr(..., False)`; KV scales come from the load path |
| `ModelConfig.valid_vocab_size` / `get_valid_vocab_size()` | removed; the framework scores the full checkpoint vocabulary | `_require_resolved_valid_vocab_size()` falls back to `get_vocab_size()` |
| `LogitsProcessor(..., valid_vocab_size=...)` | keyword removed; `org_vocab_size` performs the padded-vocabulary trim | `model.py` and `mtp.py` pass `org_vocab_size=<valid vocab>` |
| `FusedMoE.is_internal_router` | removed with the router/runner split of `FusedMoE` | `getattr(self.experts, "is_internal_router", False)` in `model.py` |
| `vllm.v1.attention.backends.utils.get_kv_cache_layout()` | replaced by `get_kv_connector_cache_layout(vllm_config)` | `step5_nixl/base_worker.py`, `step5_mooncake/worker.py` |
| `kv_postprocess_layout_on_receive(cache, indices)` | folded into `kv_postprocess_blksize_and_layout_on_receive(cache, indices, block_size_ratio)` | the layout-only branch calls it with `block_size_ratio=1` |
| `Step3p5MTPProposer._prepare_packed_inputs` patched by `mtp_guard.py` | the 0.33 proposer no longer packs drafter inputs there | the guard skips with an INFO log instead of raising |
| `parsers/` plugin package | vLLM 0.33 already registers a `step5` tool parser and a `step5` DeepSeek-R1 reasoning parser; its `vllm/tool_parsers/step5_tool_parser.py` is byte-identical to the 0.27 plugin copy | not ported: re-registering would only shadow the framework's identical class, so the host parsers are used as-is |

`Step5MoE`'s `FusedMoEFactory` keywords were re-checked against 0.33: the 0.33
factory has no `sequence_parallel_rank` parameter, and Step5 only passes that
value to its own `router_bias_func`. Every local `torch.ops.vllm` name used by
the model is registered by this plugin except `maybe_calc_kv_scales`, which is
no longer called.

## v0.27 framework patches with no 0.33 host

- `patch/bugfix/step_mtp_mm_repair.py`: the 0.27 `Step3p5MTPProposer` exposed
  `validate_current_query_mm_repair`, `prepare_request_state`,
  `_prepare_packed_inputs` and `build_model_inputs_first_pass`. The 0.33
  proposer exposes none of them (`propose()` is the only entry), so the
  multimodal rejected-history repair must be re-derived before it can be
  carried over. Porting it unchanged would install an unreachable no-op.
- `patch/models/step5_handoff.py` attaches the Model Runner V2 batch layout
  to the paged-tail transfer after connector metadata is bound. The MetaX KV
  cache builder adds P-side sliding-window retention for replay. Updated Mooncake peers exchange the committed
  prefix boundary and pair pages by logical position. Update both peers
  together for the new Mooncake wire protocol.
- `models/step5/fake_prefill.py` keeps a 0.27-style `before_model_forward`
  method on its decode-bench connector; the 0.33 runner never calls it.

## Shared vLLM and MetaX boundaries

- Step5-only environment readers and compile factors live in the model package.
  The platform dispatches to the Step5 configuration by registered architecture.
  Inductor graph partitioning follows the vLLM default or explicit configuration.
  Other model configurations keep the existing platform setup and PP cache builder.
- STEP5_FLASH_ATTN uses the MetaX attention implementation with a local KV
  splitter and FA2/FA3 adapter. Step5 does not replace the upstream
  FlashAttention module or its cache-update method.
- The standard FP8 exclusion matcher applies to the main model. MTP copies the
  target quantization configuration and strips the VL prefix before allocating
  draft layers. The shared matcher and FP8 scale postprocessing are unmodified
  by Step5.
- DeepGEMM region indexers and grouped shared-expert numerics live in Step5.
  DeepEP down-combine attaches to explicitly opted-in Step5 experts. Pad-aware
  reduction is enabled through the Step5 forward context and its environment switch.
- Step5 cache planning uses its own builder for CSA budget, page zeroing and
  P/D replay retention. The common builder handles PP view filtering.

## Attention and indexer cache contract

The current CSA payload is uint8 FP8, with one 256-byte proxy summary per closed eight-token region and one global indexer K head for the supported configuration. `Step5SparseSummaryCacheConfig.max_region_fragments_per_block()` determines the physical summaries per page; `step5_sparse_summary_cache_bytes_per_block()` multiplies this by proxy width and K-head count. The source currently rejects region sizes other than eight tokens. The backing is a contiguous `[physical_blocks, bytes_per_page]` tensor; `_bind_summary_cache()` views its payload as `[physical_blocks, fragments_per_page, indexer_k_heads, proxy_dim]`. The producer writes summary pages, while the sparse selector reads them using the owner attention's physical block IDs. Exact target allocator padding, strides, and group assignment remain unverified.

The current implementation also allocates reverse-map and producer scratch state, and optionally a fixed request-slot raw-tail slab for P/D. The page payload is prefix-cache state; the raw tail follows request slots. Prefix hits, copy-on-write, zero/release, and connector restore therefore need separate lifecycle checks. Main attention KV physical layout and quantization, prefill/decode kernel selection, MTP behavior, and distributed shard mapping remain unverified against vLLM 0.33.

## Other execution contracts

The current source has Step5-specific fused MoE and shared-expert options, DSA kernels, sparse indexer, and optional P/D transfer. Their weight dtypes and scales, loader mapping, TP/PP/EP/DCP behavior, normalization, residual path, multimodal and LoRA support have not yet passed the complete target-source comparison or component checks.

### Shared expert weight path reviewed in source

`Step5ForCausalLM.hf_to_vllm_mapper` maps checkpoint names containing `.share_expert.` to `.moe.share_expert.`. The model loader maps separate `gate_proj` and `up_proj` weights into the two shards of `gate_up_proj`; `down_proj` remains a separate row-parallel projection. When grouped shared/routed fusion is enabled for an unquantized shared checkpoint, `Step5SharedExpertFp8LinearMethod.process_weights_after_loading()` replaces the loaded shared parameter with a plain parameter view before the base FP8 block quantizer creates the FP8 weight and `weight_scale_inv`. `SharedExpertGroupedState` then checks the FP8 weight and scale geometry and combines the shared group with routed groups for its two GEMMs. The exact native quantizer output layout and numerical equivalence require a component run; this source trace alone does not establish them.

With shared/routed grouped fusion disabled, `Step5MoE` calls the ordinary `Step5MLP` shared projections and its routed `FusedMoEFactory` backend, then `Step5DecoderLayer` combines their outputs. MTP constructs the same `Step5DecoderLayer` for each draft layer. The local `swiglustep_and_mul` wrapper accepts the output-first call used by `Step5MLP`; the Step5 region-indexer and top-k callers also match their local DeepGEMM Python wrapper signatures. No additional source-only change was identified in these calls. Backend selection, native symbols, quantized weights after loading, and output numerics still need runtime checks.

### MTP embedding and output-head names reviewed in source

`Step5MTP.load_weights()` maps checkpoint names containing `embed_tokens` to the single local `model.embed_tokens.weight` parameter. Its `shared_head.output` alias becomes `shared_head.head`, matching each `Step5MTPSharedHead.head` module. These paths have no additional source-only rename gap in the inspected loader. Actual checkpoint names, tensor shapes, and completeness remain unverified without a Step5 MTP checkpoint and a vLLM 0.33 environment.

For the old packed MoE checkpoint format, the MTP loader now uses the same initial physical-to-logical expert map as the main model. It copies each logical expert's weight and scales into every corresponding physical expert slot, including EPLB replicas. The no-replica path retains the original expert order. This remains a source-level correction; an EPLB MTP load has not been run.

For the separate per-expert checkpoint format (`.moe.experts.<id>.*`), the MTP loader now uses the main model's fused-MoE parameter mapping. It passes each expert weight or scale to the destination expert loader and records a parameter only when that loader accepts the shard. The old packed expert path remains separate. The available source establishes the name mapping, but no actual per-expert MTP checkpoint has been loaded in the target environment.

The returned loaded-parameter set is a parameter-level record. A successful per-expert shard can add its fused destination parameter to that set, as in the main model; the set alone does not prove that every expected expert and scale shard was present. This requires checkpoint-specific completeness evidence in the target environment.

The MTP loader also applies the main model's FP8 KV-scale checkpoint-name remapping before weight dispatch. Its packed expert weight, weight-scale, second weight-scale and input-scale names already match the main loader's source mapping, so no separate scale-name rewrite was added. When gate/up quantized scales arrive as separate shards, completeness checking requires both halves for `weight_scale`, `weight_scale_inv`, `weight_scale_2` and `input_scale`; packed expert W13 `weight_scale_inv` receives the same two-shard check. A directly loaded fused parameter remains valid. After loading, MTP checks the sparse indexer projection's `weight_loaded` state as the main model does; a skipped zero-initialized projection fails at load time. The checkpoint-specific scale layout and indexer load still require a target-environment run.

## Validation scope

The vLLM 0.33 container passed component checks for environment readers,
quantization registration, cache planning, CSA lifecycle, and P/D metadata.
The isolation checks compare the common and Step5 dispatch branches in one
process and verify the standard FP8 exclusion matcher with a real checkpoint
configuration. These checks do not execute full model loading, GPU attention
or MoE numerics, or a two-engine P/D serving run.

Native package availability is the one exception, and only for the 0.27 line: it was verified on the 0.27 Step5 serving image (python 3.12, torch `2.10.0+metax3.9.0.5.c600ul`, MACA `3.9.0.17`, mcoplib `0.4.16+gfe896ce`, deep_gemm `0.6.0`). The 0.33 line runs torch `2.13.0+metax3.10.1.3` / MACA `3.10.1.3`, so the same symbol check has to be repeated on the 0.33 image. Run `python -m vllm_metax.models.step5.tools.native_probe` in the target environment before a Step5 load; `--assert` turns it into a gate. `vllm_metax/models/step5/tools/bringup_check.py` runs the whole pre-flight (13 checks: native packages, plugin import, page geometry, model registration, framework MTP/connector capabilities) in one command and separates blocking failures from feature warnings.

## Open obligations

1. Summary-cache validation on 0.33. Verify long-context NIAH and the
   needle's top-512 rank after switching the sidecar to the owner geometry.
   Runtime coverage must include prefix-cache hits, block reuse and P/D restore.
2. P/D lifecycle. Verify the Model Runner V2 bridge, first resumed forward,
   producer sliding-window retention, and aligned Mooncake split-head
   transfers on real P/D peers. Run a separate case for the NIXL request-slot
   payload and consumer-local draft KV. The multimodal MTP
   repair looks unnecessary on 0.33: `SpecDecodeBaseProposer.prepare_inputs_padded`
   keeps every token as input, treats the rejected ones as padding and filters
   them with `token_indices_to_sample`, so drafter rows no longer shift against
   `is_mm_embed`; the 0.27 patch already refuses to install when
   `_prepare_packed_inputs` is absent. Close it after three checks: mask/input
   row equality, `supports_mm_inputs`, and multimodal output equality with
   speculation on and off.
3. L2 cache connectors. The deployed Step5 P/D configuration also loads
   `vllm_metax.distributed.kv_transfer.step5_l2cache.store_connector`
   (`Step5L2CacheConnector` on the prefill side, `Step5DecodeL2CacheConnector`
   on decode, configured through `l2_mode`, `l2_cache_prefix` and
   `l2_replay_tokens`). That package is absent from this tree and from every
   local branch of the 0.27 source it was ported from, because it is still
   under development. Port it once it is frozen, and adapt it to the same 0.33
   connector hooks as item 2.
4. Validation. No model load, generation, batched inference, component or
   accuracy test has run against vLLM 0.33; the previous test environment is
   vLLM 0.27 and cannot establish 0.33 behavior.
