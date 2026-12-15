# Runtime patch audit — 2026-10-28

Reviewed target: vLLM **0.30.0** (`ced6857afa0e`); tokenizer patches also
reviewed against Transformers **5.19.0**. Patch paths below are relative to
`vllm_metax/patch/`; upstream paths are relative to `vllm/`.

## Activation

`vllm_metax:register_out_of_tree` calls `_patch()` before `_out_of_tree()`.
`_patch()` imports `bugfix`, `enhancement` and `performance`, activating their
child modules; `_out_of_tree()` loads the ordinary registries used by migrated
implementations. Entries below are active unless marked removed or migrated.

## Bugfix patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `bugfix/bytes_to_unicode.py`: `transformers.models.gpt2.tokenization_gpt2.bytes_to_unicode` | **Retain.** Transformers 5.19 still lacks the GPT-2 export imported by affected remote tokenizers. Adds it only when absent, with caching. Remove when affected tokenizers stop importing the removed export. |
| `bugfix/tokenizer.py`: `LlamaTokenizerFast.convert_to_native_format` | **Retain.** Definition is inherited from `tokenization_utils_tokenizers.TokenizersBackend`, not removed. The 5.19 reconstruction branch says it preserves the decoder/pre-tokenizer, but does not actually return either in its kwargs. Select the full `tokenizer_object` branch only for an existing tokenizer.json; preserve native conversion otherwise. The branch-selection flag executes no remote code. Remove when the reconstruction preserves complete backend semantics. |
| `bugfix/rejection_sampler.py`: `_insert_resampled_kernel` | **Retain.** The patch bounds the resampled-token and flattened-state indices plus the selected argmax block before every load/store. These clamps preserve the upstream algorithm while preventing MACA illegal accesses on padded or out-of-range resample state. Remove when upstream supplies equivalent bounds or the MACA backend issue is resolved. |
| `bugfix/triton_support/rejection_sample.py`: `rejection_sample` in `rejection_sampler_utils` | **Retain (ported 2026-10-28 from v0.29.0, re-implemented against v0.30.0).** The upstream 1024-wide `_resample_kernel` launch intermittently causes device-side memory violations on MACA during MTP rejection sampling; the replacement matches the v0.30.0 implementation except for the 512-wide resample launch and activation log. Resolve `_insert_resampled_kernel` through the provider module at call time so the separate insertion bounds patch remains active; shared alias synchronization updates the caller import. Remove when MACA reliably runs the 1024-wide launch or upstream makes the block size platform-tunable. |
| `bugfix/kimi_k3_low_latency.py`: `_low_latency_table` in `vllm.models.kimi_k3.nvidia.low_latency_gemm` | **Retain.** MACA reports an SM90-compatible capability family, so official Kimi-K3 selects CUDA CuTe DSL and KDA skinny-GEMM plans. Those imports require `cuda.bindings`, which is absent on the MACA image, and fail before weight loading. Returning no table keeps the ordinary BF16/MoE implementation. Remove when upstream gates this dispatch on a real CUDA backend or equivalent MACA kernels are validated. |
| `bugfix/draft_config_overrides.py`: `SpeculativeConfig.compose_draft_hf_overrides`, `SpeculativeConfig.hf_config_override` | **Retain.** `config/speculative.py:1064` still deliberately leaves dictionary overrides target-only; callable overrides are composed upstream. MetaX adds picklable dictionary inheritance and nested `PretrainedConfig` updates; other cases delegate. `hf_config_override` additionally maps `joyai_llm_flash` to `deepseek_mtp` (ported 2026-10-15 from v0.29.0; upstream rewrites only deepseek_v3/v32 and glm_moe_dsa), replacing the platform.py hotfix that was removed with it. Remove when upstream provides dictionary inheritance for these checkpoints and recognizes JoyAI's dense MTP. |
| `bugfix/deepseek_v4/parallel_state.py`: `GroupCoordinator._should_use_all_gather` | **Retain.** `distributed/parallel_state.py:1053` still chooses the PP optimization by divisibility and optional overrides. MetaX disables it to avoid the recorded MACA trap. Remove only after suitable PP/TP hardware validation proves that path safe. |
| `bugfix/deepseek_v4/topk_global_indices_oob.py`: `ComputeGlobalTopkIndicesAndLensKernel.kernel` / launcher for `dev4` and the `dev4.1` wrapper | **Retain.** Both cache modules still gather block-table rows with `req_idx` and `block_indices` unchecked, which traps with Xnack/ATU on MACA when decode geometry changes. The patch installs row/column bounds through the kernel launcher and packs survivors to the front while retaining the registered kernel, compile keys, warmup inputs, and public wrapper. Remove once upstream merges the fix for vllm-project/vllm#55636 (#55692 / #55744). |
| `bugfix/routed_experts_fused_weight_fix.py`: `RoutedExperts.load_weights` | **Retain.** `model_executor/layers/fused_moe/routed_experts.py` still only transposes fused weights, so per-channel scales of transposed fused MoE checkpoints (Qwen3-VL-MoE W8A8) reach the loaders with the quantized axis in the middle. Normalize only destination parameters whose quant method is CHANNEL; native BLOCK scales remain unchanged. Remove when upstream normalizes these scales or the checkpoints are re-quantized. |
| `bugfix/int8_w8a8/int8_moe_config.py`: `int8_w8a8_moe_quant_config` | **Retain.** `model_executor/layers/fused_moe/config.py:634` still lacks SwiGLU alpha/beta/clamp forwarding in W8A8; W8A16 already forwards it. Only the W8A8 extension remains. Remove when upstream forwards these three fields. |
| `bugfix/int8_w8a8/mla_chunked_prefill.py`: `_get_kv_b_proj_input_dtype` | **Retain.** `model_executor/layers/attention/mla_attention.py:379` returns INT8 for INT8 weights; MetaX's linear method dynamically quantizes model-dtype input. Intercept only INT8 and delegate INT32, packed UINT8, ModelOpt, FP8 and ordinary types. Remove when upstream supports this input contract. |
| `bugfix/qwen/qwen3_5_moe_loading.py`: `AutoWeightsLoader.load_weights` | **Retain.** `model_executor/models/utils.py` preserves quantization mappers and reload support but does not dequantize the affected ignored MTP gates. The wrapper delegates to that decorated original and only transforms the exact Qwen3.5 MTP class's weights. Remove when checkpoints or upstream loading resolve this mismatch. |
| `bugfix/qwen/qwen4_exp.py`: Qwen4Exp config registry and `kernel_warmup` | **Retain.** Overrides only the two package-owned Qwen4 config entries to normalize MetaX `layer_types` and warms the MetaX QSA module after upstream warmup. The official Qwen4 warmup probes NVIDIA modules only. Remove when upstream accepts the MetaX config spelling and warms OOT QSA kernels. |
| `bugfix/telechat3/telechat3_yarn.py`: `_get_and_verify_max_len` | **Update.** `config/model.py:2393` treats YaRN lengths as already scaled and filters None entries for layers without RoPE. Keep temporary telechat3-yarn normalization, preserve nested None entries, and retain explicit length validation/encoder overrides. Remove when upstream directly recognizes telechat3-yarn. |
| `bugfix/triton_support/kda.py`: `kda_gate_fwd_kernel` | **Retain.** `third_party/flash_linear_attention/ops/kda.py` still includes 32 warps for non-AMD platforms. Body is unchanged; MACA autotune omits that unsupported count. Remove when upstream/MACA supports a safe native configuration. |
| `bugfix/triton_support/fused_moe_lora_shmem.py`: `get_max_shared_memory_bytes` in `lora/ops/triton_ops/fused_moe_lora_op` | **Retain (ported 2026-10-15 from v0.29.0, re-implemented).** `_run_fused_moe_lora_one_shot` keeps `num_stages=3` (98304 bytes) when the device reports the opt-in shared-memory attribute, while Triton validates the launch against 65536 bytes and `profile_run` fails with `triton.runtime.errors.OutOfResources` for LoRA on MoE experts. The replacement reads the regular `shared_memory_per_block` device property and falls back to 64 KiB only when unavailable; the v0.29.0 `current_platform` stand-in is dropped because MACA already reports `is_cuda_alike() == True`. Remove when upstream derives the pipeline depth from a limit Triton also honours on MACA. |
| `bugfix/triton_support/chunk_delta_h.py`: `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | **Retain.** Body/heuristics match `third_party/flash_linear_attention/ops/chunk_delta_h.py`; autotune is pinned to a single conservative launch (`BV=64, num_warps=4, num_stages=1`) so MACA does not sweep multiple configs in `do_bench`, which reports an illegal memory access. Remove when native launches fit MACA constraints and the runtime supports this autotune sweep. |
| `bugfix/minimax_m3/index_topk.py`: `minimax_m3_index_score`, `minimax_m3_index_decode_score` | **Update activation; retain launch adjustments.** `models/minimax_m3/common/ops/index_topk.py` still needs single-stage launches and the minimum 16-row MMA query tile on MetaX. Patch the defining exports once; the default installer synchronizes loaded `common.ops` and `common.indexer` aliases, while later imports bind the replacement normally. Remove when native launches satisfy MACA resource/tile constraints. |
| `bugfix/minimax_m3/sparse_attn.py`: `_gqa_sparse_fwd_kernel`, `_gqa_sparse_decode_kernel` | **Retain.** `models/minimax_m3/common/ops/sparse_attn.py` still loads 128-token K/V tiles. Keep SUB_K=16 and prefill head-tile floor; scale strides, causal masks, padded-row clamping, split-K empty-chunk handling and PDL behavior remain inherited. Remove when native tiling fits MACA or its limit is resolved. |
| `bugfix/minimax_m3/load_weights.py`: `MiniMaxM3Model.load_weights` | **Update.** `models/minimax_m3/nvidia/model.py` unconditionally renames inverse scales for MXFP8. Preserve inverse scales only if direct/fused/expert destination parameters expose that name; otherwise inherit the upstream rename. All other loading logic remains current. Remove when upstream chooses scale naming from actual destination parameters. |
| `bugfix/minimax_m3/video_processor_preprocess.py`: `MiniMaxM3VLVideoProcessor._preprocess` | **Retain (ported 2026-10-15 from v0.29.0).** Transformers 5.19 removes `do_convert_rgb` before invoking `_preprocess`, while the vLLM 0.30.0 vendored processor still declares it required. Supply the unused default and delegate to the original implementation. Remove when the vendored signature follows the newer Transformers contract. |

## Enhancement patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `enhancement/chores/bench_serve_args.py`: both `add_cli_args` exports | **Retain.** `benchmarks/serve.py` still defaults temperature to None; `entrypoints/cli/benchmark/serve.py` binds its alias. MetaX wrapper defaults to 0.0 while preserving explicit settings and the full argument set. Remove when benchmark policy adopts the upstream default. |
| `enhancement/chores/maca_visible_device.py`: `WorkerWrapperBase.update_environment_variables` | **Retain.** `v1/worker/worker_base.py` only installs supplied variables. Copy the selected RPC dictionary and mirror CUDA visibility only when supplied; explicit MACA values win. Remove when upstream propagates MACA visibility with these semantics. |
| `enhancement/chores/remove_error_log.py`: `get_flash_attn_version` and loaded aliases | **Update activation; retain FA selection.** `v1/attention/backends/fa_utils.py:74` probes NVIDIA versions and still has the same seven-argument interface. Rebind preloaded callers, including `model_executor/layers/attention/mm_encoder_attention.py`. Remove when the platform hook handles MetaX selection natively. |
| `enhancement/distributed/cuda_wrapper.py`: `cudaIpcMemHandle_t`, `CudaRTLibrary`, loaded class aliases | **Update activation; retain MACA bindings.** `distributed/device_communicators/cuda_wrapper.py` lacks MACA symbols and uses the NVIDIA IPC layout. `all_reduce_utils.py` bound the old class before patch activation; rebind it. Remove when native bindings support MACA and its 128-byte handle. |
| `enhancement/distributed/pynccl_wrapper.py`: both `NCCLLibrary` exports | **Retain.** Upstream `pynccl.py` and `pynccl_wrapper.py` still require replacements for MCCL symbols. Patch the defining `pynccl_wrapper` export once; default alias synchronization also updates loaded `pynccl` callers. Remove when upstream dispatches natively to MCCL. |
| `enhancement/distributed/utils_patch.py`: `find_nccl_library`, `import_pynvml`, loaded aliases | **Update activation; retain MCCL/MX-SMI discovery.** Upstream `utils/nccl.py` and `utils/import_utils.py` do not dispatch to these MetaX libraries; the loaded `pynccl_wrapper.find_nccl_library` previously remained stale. Remove when native discovery supports MetaX. |
| `enhancement/dbo.py`: `SMControlContextManager.__init__` | **Update.** `v1/worker/ubatch_utils.py` still only asserts CUDA/ROCm; keep the CUDA-like check, fix the erroneous call of its boolean return, and preserve resource checks/callback fields. Remove when upstream accepts CUDA-like OOT platforms. |
| `enhancement/engram_config.py`: `EngramConfig.verify_model_config` | **Retain.** `config/engram.py:65` still checks `current_platform.is_cuda()`, which excludes MACA despite CUDA-compatible Engram execution. Replace only that predicate with the CUDA-like check and preserve all field validation. Remove when upstream accepts CUDA-like OOT platforms. |
| `enhancement/joyai_support/joyai_transformer_config.py`: converter registry entry | **Retain.** `transformers_utils/model_arch_config_convertor.py` still omits `joyai_llm_flash` from MLA detection. Adds only that converter; inherited conversion behavior remains upstream. Remove when upstream recognizes the architecture. |
| `enhancement/quant_kernels/fp8_block_kernel.py`: OOT FP8-block candidate table | **Retain.** `model_executor/kernels/linear/__init__.py:1189` still has no public `fp8_block` registration type. Append only the MetaX candidate without replacing other platforms. Remove/migrate when the public API supports this table. |
| `enhancement/quant_kernels/mxfp8_kernel.py`: OOT MXFP8 candidate table | **Migrate.** The public `register_linear_kernel(..., "mxfp8")` branch exists in the target. Delete this private-table patch/import and register the same candidate in `registry/linear_kernels/mxfp8.py`, loaded by that registry's initializer. No monkey patch remains; registration is still necessary for OOT. |
| `enhancement/deepseek_v41_support.py`: package export `DeepseekV4FP8Config` | **Remove.** `model_executor/layers/quantization/__init__.py:124` reads the V4.1 package export only for CUDA/ROCm; MetaX is OOT and takes the V4 branch. Existing `platform.py` instead registers the MetaX V4.1 config via the supported quantization registry, whose overrides win at line 194. The package-only assignment did not update the defining module or already-imported classes. Remove the redundant activation import too. |
| `enhancement/utils.py`: `_int8_quantize` | **Retain.** `model_executor/layers/fused_moe/utils.py:249` still uses the Triton per-token quantizer. Substitute MetaX scaled INT8 quant only in that branch; intentionally ignore supplied static scale for dynamic per-token mode. Remove when native INT8 dispatch supports MetaX equivalently. |
| `enhancement/utils.py`: `FusedMoEQuantConfig.use_int4_w4a8` | **Retain.** The property is absent upstream and used by MetaX W4A8 experts. This intentionally added attribute is the only class target using `allow_missing=True`. Remove when the descriptor is supported upstream or no longer used. |
| `enhancement/utils.py`: `moe_kernel_quantize_input` / aliases | **Update shared alias installation; retain dtype extension.** Upstream handles `torch.int8` but lets string `"int8"` pass through unquantized. Keep the narrow string branch and delegate every other dtype/argument; rely on default identity-based alias synchronization without per-file helper calls, `allow_missing`, or swallowed installation failures. Remove when upstream supports the string descriptor and MetaX quantizer. |

## Performance patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `performance/grouped_topk_router.py`: `GroupedTopKRouter._compute_routing` / MetaX helpers | **Retain.** `model_executor/layers/fused_moe/router/grouped_topk_router.py` routing method matches outside MetaX dispatch; its fallback grouped algorithm matches scoring/bias/scaling/batch-invariance behavior. Keep native MetaX fused routing and SGL shape policy. Remove when native router dispatch supports these kernels. |
| `performance/gumbel_sample.py`: `Sampler.sample` | **Retain (ported 2026-10-15 from v0.29.0).** Official 0.30.0 still calls its Triton sampler for the same signature and has no MetaX kernel dispatch hook. Replace only the non-FlashInfer sampling branch with mcoplib's Gumbel kernel, including the all-greedy fast path; preserve sampling-parameter and FlashInfer selection logic. `tests/test_gumbel_sample.py` covers the selected path. Remove when vLLM provides an equivalent optimized sampler or OOT sampling-kernel hook. |
| `performance/mimo_v2_fa_diffkv.py`: `MiMoV2Attention.__init__` | **Retain (ported 2026-10-27 from v0.29.0).** Upstream resolves `FLASH_ATTN_DIFFKV` while constructing the layer, before the MetaX plugin registration would otherwise be installed; it consequently selects upstream FlashAttentionDiffKV or falls back to the slower Triton backend. Register the existing MetaX backends once before delegating to the unchanged upstream constructor. Remove when upstream resolves the registered OOT backend before model construction or exposes an extension point for DiffKV sinks. |
| `performance/speculative_decode_perf.py`: `GPUModelRunner._may_reorder_batch` / reorder helper | **Retain.** `v1/worker/gpu_model_runner.py:1138` delegates to the same four-region algorithm in `v1/attention/backends/utils.py:882`. MetaX additionally stably sorts completed-prefill decodes by query length when speculative decoding and backend grouping are enabled; ordinary paths delegate upstream. Remove when native reordering supports required decode buckets. |

## DeepEP and DeepGEMM integration

Upstream baseline for this review is vLLM v0.30.0 at
[`ced6857afa0e`](https://github.com/vllm-project/vllm/tree/ced6857afa0e).

| Area | Adaptation and removal condition |
| --- | --- |
| DeepEP LL and INT8 experts | Restore the receiver override independently of the target's MxMesh/DBO finalize implementation. Read clamp/alpha/beta from `activation_config`. Packed OAI SwiGLU uses mcoplib's `gemm1_limit` keyword; retain the dense activation fallback for unsupported fused variants. Remove the helpers when native modular experts accept this packed format directly. |
| Source-packed runner | Preserve both `input_ids` and `shared_experts_input`; bind pending carriers to their producing runner. Correct the MetaX V4 decoder path to `models.deepseek_v4.metax.model`. In V4 source-packed mode, disable MHC's fused FFN RMSNorm and invoke the packed RMSNorm exactly once. Keep ordinary MHC normalization when the mode is off. Source-packed mode requires DeepEP, TP1/EP, no SP/PCP, no DBO/LoRA, and no routed transforms; MxMesh is rejected for byte-carrier dispatch. Remove the adapter when the model/runner provides a native packed-input edge. |
| Mooncake early-ready | Fix the original indentation error and activate through lazy connector-factory hooks. Eagerly importing the native Mooncake engine during general plugin registration caused exit-time `double free` on the validation image; importing only when the factory selects Mooncake preserves ordinary plugin startup/teardown. Replace the removed DP-index helper with the target worker's `local_engines_only` / `data_parallel_rank_local` selection. Incomplete worker registration or notification failure closes sockets and backs off; malformed early messages leave regular metadata delivery usable. Preserve pending duplicate tracking at its capacity limit. Remove when upstream delivers ready events independently of scheduled model batches. |
| Modular output alias | Do not reintroduce `modular_moe_output_alias`: the reviewed upstream `_fused_experts` already aliases compatible output buffers on non-ROCm platforms. |

Defaults follow the final source commit: masked INT8 and Mooncake early-ready
are enabled; source-packed dispatch and native masked activation are disabled.
Set `VLLM_METAX_MASKED_INT8_MOE=0` or
`VLLM_METAX_MOONCAKE_EARLY_READY=0` to disable the respective optimization.
For source-packed V4 with clamped SiLU, set all three:
`VLLM_METAX_MASKED_INT8_MOE=1`, `VLLM_METAX_SOURCE_PACKED_MOE=1`, and
`VLLM_METAX_NATIVE_MASKED_ACT=1`.

The masked INT8 switch controls both INT8- and INT4-weight paths and defaults
to enabled for both. Set `VLLM_METAX_MASKED_INT8_MOE=0` to disable both paths.
The old W4A8 masked spelling is no longer read. Either old source-packing
activation input still enables the single shared adapter. New launch
configurations should use `VLLM_METAX_MASKED_INT8_MOE` and
`VLLM_METAX_SOURCE_PACKED_MOE` for both formats.
The former reference-comparison mode has been removed.

### Validation scope

The operator checks covered masked INT8 experts with and without activation
clamping, eager execution and graph replay. The two-node DeepEP check covered
ordinary and source-packed INT8 dispatch with and without a zero-token rank.
All eight rank and input combinations passed, with a maximum absolute error
of 0.03125. A separate environment failed during RDMA initialization before
dispatch. Confirm that DeepEP can initialize on the target deployment.

An older mcoplib build exposed a ten-argument router schema where vLLM
expected twelve. Standalone prefill checks used a temporary text-only
workaround and a Triton attention fallback. Their results do not establish
full-model accuracy, vision routing, transfer correctness or throughput with
the release dependencies. Repeat those checks with matching native libraries
before enabling source-packed inference in production.

## DeepSeek V4.1 pipeline token identities

`models/deepseek_v41/metax/model.py` carries `input_ids` alongside hidden
states and pre-mix tensors across pipeline boundaries. Later stages need the
original token identities for hash and vision-aware MoE routing, and for any
local Engram layers. The receive-buffer factory uses an explicit int64 token
buffer, and senders normalize token IDs to that dtype. Without this state,
the V2 model runner supplies no token IDs to non-first stages and model
warmup fails with `DeepSeek V4 vision MoE routing requires input_ids`.

The buffer shape/dtype and receive-prefix behavior have CPU checks in the
the validation suite. DSV4.1 eager TP4/PP2 producers completed
Mooncake PD requests with both TP4/PP2 and TP8/PP1 consumers on C550.
Each topology passed 13 deterministic completion comparisons and four
concurrent requests. Chinese streaming output consistency remains unresolved;
this is a partial functional result, not full correctness or performance approval.
`patch/enhancement/pp_kv_cache.py` now installs the empty-PP-group fix through
MetaX's runtime patch decorator: retain global group IDs while skipping tensor
views for groups with no local layers. It replaces
`vllm.v1.core.kv_cache_utils.get_kv_cache_config_from_groups` and synchronizes
same-name imports through the shared patch installer. The replacement mirrors
the tested upstream allocation function, including attention-free, HiSparse
and GLM5 special paths; the only allocation change is the empty-group guard.
The former direct upstream-core patch is retained as historical reference and
is no longer required when this MetaX patch is loaded. No vLLM source file is
written. This patch does not fix physical/logical block-size mapping in Mooncake
(issue #58362). Remove it after upstream handles empty local PP groups.
DeepGEMM is unchanged.

## DeepSeek V4.1 DP/EP without DeepEP

`models/deepseek_v41/metax/engram.py:gather_engram_hashes` makes per-layer
hash IDs contiguous before the node-local DP all-gather. The hash generator
can return strided column views, and an unpadded view reached the MACA
collective unchanged, failing with `Tensors must be contiguous`. Padded
inputs already became contiguous through concatenation. Remove this copy
when the hash producer guarantees the collective input layout.

`model_executor/layers/fused_moe/experts/triton_moe.py:TritonExperts` excludes
non-local expert assignments from both W4A8 alignment stages. The W4A8
MCTLASS entry point does not implement the `filter_expert` contract used by
other formats, so passing EP's -1 expert IDs causes a kernel memory violation.
Zero the first workspace for W4A8 EP because omitted routed slots are not
written; the second workspace already has EP zero-initialization. Other
quantization formats retain their previous assignment and filtering behavior.
Remove this workaround after the W4A8 native kernel safely handles and zeros
non-local expert blocks.

Validation uses an eager TP4/PP2 producer with EP4 and a two-node TP1/PP1,
DP16/EP16 consumer, with `allgather_reducescatter` on C550. Targeted checks
reproduce the old Engram layout failure and verify the corrected collective
input and native local-expert alignment. Real PD requests reach DP0 through
DP15, including a 16-request concurrent batch. Strict serial output parity
passes 19 of 29 cases. At prompt lengths 255 and 1023, all 16 consumer ranks
in standalone mode match the producer, but the saved PD outputs differ; this
PD-path discrepancy remains unresolved and prevents full correctness approval.
These changes do not modify DeepGEMM or enable DeepEP.

## Shared infrastructure

| Module | Purpose and repair reason | Removal condition |
| --- | --- | --- |
| `utils.py` | Installs module/class replacements, preserves descriptors and records originals. Updating a defining module alone leaves previously imported aliases stale, so module patches also synchronize same-name exports in loaded `vllm.*` modules by object identity. Automatic aliases may become explicit stacked targets once; repeated explicit or conflicting replacements are rejected. The alias-target lookup uses `set[str]` with a set fallback so `remove()` has a consistent type. Class patches update their shared owner without scanning bound-method copies. | All runtime patches migrate to native extension points or another installer. |
| `__init__.py` | Exposes the shared `patch` decorator; does not install patches itself. | No module imports this package-level export. |
| Child package `__init__.py` files | Activate their child patches by import. Removed and migrated implementations no longer appear in these imports. | Their child patches have all been removed or migrated. |
| `template/class_method.py`, `template/module_attr.py` | Inactive examples of descriptor-preserving and module-attribute patches, including default alias synchronization and Triton decorator order. | The runtime patch mechanism is no longer needed. |

Alias synchronization preserves MetaX's captured originals, unrelated objects
with the same name, renamed exports and references in local variables or
containers. Original metadata is recorded without recursively invoking
`patch()`. The installation flow and alias boundaries are documented in
[README.md](README.md).
