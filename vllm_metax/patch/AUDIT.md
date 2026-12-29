# Runtime patch audit — vLLM 0.35.0

Reviewed upstream target: **v0.35.0**
(`4cc0dd4cb95e7cbe783e2532778520cfda95b914`); prior reviewed base was v0.34.0
(`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`). Patch paths below are relative
to `vllm_metax/patch/`; upstream source paths are relative to `vllm/`.
Versioned compatibility entries retain the Transformers version at which the patch was introduced.

The active patch modules are listed by category below.
Shared infrastructure and removed or migrated entries are tracked separately.
Decisions describe the retained implementation or its migration/removal;
**they do not declare all v0.35.0 runtime obligations complete**. Earlier 0.30.0
checks and patch-header dates remain historical evidence, not current acceptance.
Environment approval, source fingerprints and individual check results are maintained
in the [v0.35.0 upgrade run](../../.metax-upgrade/release-upgrade/TODO.md).

## Activation

`vllm_metax:register_out_of_tree` calls `_ensure_global_patch()` before
`_out_of_tree()`. `register_attn_backends` uses the same once-per-process guard.
The guard imports `bugfix`, `enhancement`, then `models`; their package
initializers import the modules listed below. `enhancement` imports its
`performance` subpackage last, after allocator/communication/kernel setup.
`_out_of_tree()` then loads the ordinary registries used by migrated implementations. Import activation is distinct
from executing a patched branch or selecting its native kernel.

Entries in the four active tables are imported through this chain.
`enhancement/performance/gumbel_sample.py` installs its replacement only when the
optional MCOPLIB sampler is available. Removed/migrated entries have a separate table;
templates are not imported by the activation chain.

## Bugfix patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `bugfix/fused_moe_lora_expert_bounds.py`: `_fused_moe_lora_small_batch_kernel`, `_run_fused_moe_lora_small_batch` | **Retain missing upper bound.** Exact v0.35 checks negative expert IDs and adapter validity but still forms weight pointers for IDs beyond the local expert count. There is no extension hook for this kernel guard. Preserve both complete target functions, decorators, persistent/chunk work loops and rank masks; add the A-weight expert count and upper-bound predicate, and forward v0.35 `row_map` filtering to the small-batch kernel. Activate through `bugfix/__init__.py`; callers resolve the patched wrapper/kernel globals. Invalid and negative mapped rows preserve their existing output. Remove when the native kernel checks both expert bounds. Independent source-Triton component numerics cover valid/invalid IDs, adapter states, slices, routed weights and add/overwrite modes. |
| `bugfix/bytes_to_unicode.py`: `transformers.models.gpt2.tokenization_gpt2.bytes_to_unicode` | **Retain.** Restore the cached GPT-2 byte mapping only when the export is absent; affected remote tokenizers still import that legacy Transformers location. Remove when those tokenizers no longer require the removed export. Remote-tokenizer loading remains a separate validation obligation. |
| `bugfix/tokenizer.py`: `LlamaTokenizerFast.convert_to_native_format`, `AutoTokenizer.from_pretrained` | **Retain.** Select full serialized-backend loading when a real `tokenizer.json` is supplied; otherwise delegate native conversion. After normal loading of a local JoyAI checkpoint, restore its serialized backend while retaining added-token flags and checking token IDs. Remove each branch when Transformers/checkpoints preserve the same backend semantics without it. Llama and JoyAI round-trip behavior require separate checks. |
| `bugfix/draft_config_overrides.py`: `SpeculativeConfig.compose_draft_hf_overrides`, `SpeculativeConfig.hf_config_override` | **Update; retain only MetaX dictionary inheritance and JoyAI identity.** v0.35 natively implements MiniMax DSpark identity and rope-key dictionary inheritance. The replacement delegates all native rewrites and callable composition, applies the broader MetaX dictionary inheritance through a picklable object, and preserves JoyAI dense-MTP identity. Remove when upstream supports equivalent dictionary inheritance and recognizes JoyAI. |
| `bugfix/parallel_state.py`: `GroupCoordinator._should_use_all_gather` | **Retain.** Disable the PP send/recv all-gather optimization for the recorded MACA trap; target `distributed/parallel_state.py` still provides this optimization. Remove after MACA PP/TP validation demonstrates the native path is safe. This is a hardware workaround, not a general prohibition on all-gather. |
| `bugfix/int8_w8a8/int8_moe_config.py`: `int8_w8a8_moe_quant_config` | **Retain.** Target `model_executor/layers/fused_moe/config.py` still omits `gemm1_alpha`, `gemm1_beta` and `gemm1_clamp_limit` from the W8A8 constructor. Forward these SwiGLU parameters for affected models while preserving v0.35 `per_out_ch_quant`. Remove when the upstream W8A8 constructor forwards all three fields. |
| `bugfix/int8_w8a8/mla_chunked_prefill.py`: `_get_kv_b_proj_input_dtype` | **Retain.** For INT8 weights, preserve model-dtype activations because the MetaX linear method dynamically quantizes them. Delegate all other cases to target `model_executor/layers/attention/mla_attention.py`, including packed UINT8, INT32, ModelOpt and FP8 behavior. Remove when upstream supports this MetaX activation contract. |
| `bugfix/triton_support/rejection_sample.py`: `_insert_resampled_kernel`, `rejection_sample` | **Update; retain bounds and launch workarounds.** The v0.35 wrapper accepts `DraftLogitsCache`, forwards its row mapping to all draft-logit readers, forwards `skip_masked_vocab_blocks` to the resample kernel, and preserves the synthetic/FLy verification boundary. The insert uses one warp so the same request cannot observe its incremented sample count. MACA retains the 512-token resample block and the four insert clamps. Remove the clamps after equivalent upstream bounds or a verified fix, and remove the launch replacement after reliable 1024-token MACA execution or an upstream tuning hook. |
| `bugfix/routed_experts_fused_weight_fix.py`: `RoutedExperts.load_weights` | **Retain.** For transposed fused checkpoints, normalize only CHANNEL scale tensors whose singleton axis is in the middle, e.g. `[E, 1, N]` to `[E, N, 1]`. Resolve the destination parameter before normalization; leave BLOCK scales unchanged and delegate the complete upstream loader. Remove when upstream or re-quantized checkpoints provide the native per-channel layout. Verify gate/up splitting, down projection and reloads. |
| `bugfix/triton_support/kda.py`: `kda_gate_fwd_kernel` | **Update; retain MACA tuning.** Refresh the target masked-pointer implementation from the v0.35 `third_party/flash_linear_attention/ops/kda.py`, retaining the autotune restriction that excludes 32 warps. Remove when native tuning selects configurations supported on MACA. Body/launch contract checks do not establish native numerical correctness. |
| `bugfix/triton_support/chunk_delta_h.py`: `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | **Update; retain MACA tuning.** Refresh target masked-pointer behavior from `third_party/flash_linear_attention/ops/chunk_delta_h.py` and retain single-stage tuning for the recorded shared-memory limit. Remove when upstream tuning or the backend resolves that restriction. Variable-length tails and native numerics remain validation obligations. |
| `bugfix/triton_support/fused_moe_lora_shmem.py`: `get_max_shared_memory_bytes` | **Retain existing activation; inventory correction.** Target `lora/ops/triton_ops/fused_moe_lora_op.py` receives the regular per-block limit (64 KiB fallback) so the one-shot MoE-LoRA launch can choose its smaller pipeline. Remove when upstream uses the limit enforced by MACA Triton. Current LoRA numerics/resource behavior is outside this layout review. |

## Enhancement patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `enhancement/static_eplb/static_eplb.py` | **Retain on MRV2.** Wrap `vllm.v1.worker.gpu.model_runner.GPUModelRunner.load_model` and the shared `EplbState.start_async_loop` and `step` methods. `placement.py` owns the file contract and `recorder.py` owns attachment, native transfers and export. v0.35 moved map commits from module helpers to `EplbModelState._commit_eplb_maps`; the recorder uses that method. Preserve the runner signature, native routing tensor storage, validation of all model maps before moving weights, and the profile/dummy/serving distinction. Remove when native EPLB supplies equivalent static file I/O and synchronized export. |
| `enhancement/device_allocator.py`: submodule `vllm.device_allocator.cumem` | **Migrate activation.** Move the plugin-entry `sys.modules` redirect into an explicit `patch(..., replace_module=True)` installation. Update both the import cache and package attribute without executing the original CUDA allocator. Rebind preloaded same-name allocator class/function imports; renamed imports and existing allocations are outside the migration. Target `device_allocator/__init__.py:get_mem_allocator_instance` and GPU worker shutdown lazily import this submodule. Remove when native platform allocator dispatch covers both consumers. Fresh startup/import identity checks do not establish allocator sleep/wake numerical or lifecycle correctness. |
| `enhancement/chores/bench_serve_args.py`: `add_cli_args` | **Retain policy.** Wrap target `benchmarks/serve.py` argument registration and default temperature to 0.0, preserving explicit values and the full argument set. Same-name loaded CLI aliases are handled by the installer. Remove when MetaX benchmark policy adopts the native default. This is a benchmark policy, not a correctness fix. |
| `enhancement/chores/maca_visible_device.py`: `WorkerWrapperBase.update_environment_variables` | **Retain.** Copy the selected RPC environment dictionary and mirror CUDA visibility to MACA visibility only when supplied; explicit MACA values win. Target `v1/worker/worker_base.py` installs the supplied variables without this translation. Remove when native worker launch provides equivalent MetaX propagation. |
| `enhancement/chores/remove_error_log.py`: `get_flash_attn_version` | **Retain.** Redirect target `v1/attention/backends/fa_utils.py` selection to MetaX FA2 and synchronize loaded same-name callers, including vision attention imports. The wrapper accepts the target's selection arguments and currently forwards the MetaX subset; feature-specific compatibility still needs validation. Remove when a supported native platform hook selects MetaX FA without NVIDIA probing. |
| `enhancement/distributed/cuda_wrapper.py`: `cudaIpcMemHandle_t`, `CudaRTLibrary` | **Retain.** Replace target `distributed/device_communicators/cuda_wrapper.py` exports with MACA runtime bindings and the 128-byte IPC handle. Same-name loaded class aliases must also resolve to the replacement. Remove when upstream provides equivalent MACA symbols and ABI. Native IPC/host-memory behavior is separate from successful alias installation. |
| `enhancement/distributed/pynccl_wrapper.py`: `NCCLLibrary` | **Retain.** Bind the defining `distributed/device_communicators/pynccl_wrapper.py` export to `MCCLLibrary`; the installer also synchronizes loaded `pynccl` aliases. Remove when upstream dispatches to MCCL symbols natively. Actual collectives require distributed validation. |
| `enhancement/distributed/utils_patch.py`: `find_nccl_library`, `import_pynvml` | **Retain.** Redirect target `utils/nccl.py` and `utils/import_utils.py` discovery to MCCL and MX-SMI. Synchronize previously loaded same-name bindings such as `pynccl_wrapper.find_nccl_library`. Remove when native discovery supports MetaX libraries. |
| `enhancement/dbo.py`: `SMControlContextManager.__init__` | **Retain.** Accept the CUDA-like MetaX platform in target `v1/worker/ubatch_utils.py`, evaluating `is_cuda_alike()` as a boolean while retaining SM resource checks and callbacks. Remove when upstream accepts this OOT platform through the native path. DBO overlap and resource allocation still require native execution checks. |
| `enhancement/quant_kernels/fp8_block_kernel.py`: `_POSSIBLE_FP8_BLOCK_KERNELS[PlatformEnum.OOT]` | **Retain private registration.** Target `model_executor/kernels/linear/__init__.py` does not expose a `"fp8_block"` branch in `register_linear_kernel`. Append the MetaX candidate only to OOT, preserving other platforms. Migrate when the public API accepts this kernel type. Actual kernel selection and numerical behavior require separate checks. |
| `enhancement/utils.py`: `_int8_quantize` | **Retain.** Use MetaX scaled INT8 quantization for the per-token branch in `model_executor/layers/fused_moe/utils.py`. Preserve per-tensor static/dynamic and block quantization behavior; supplied static scale is intentionally not used in dynamic per-token mode. Remove when native INT8 dispatch implements the same MetaX contract. |
| `enhancement/utils.py`: `FusedMoEQuantConfig.use_int4_w4a8` | **Retain intentional attribute.** Add the property used by MetaX W4A8 experts for string descriptors `"int8"`/`"int4"`. Its absence upstream is intentional compatibility scope, so this target uses `allow_missing=True`. Remove when upstream provides the descriptor or MetaX no longer uses it. |
| `enhancement/utils.py`: `moe_kernel_quantize_input` | **Retain narrow extension.** Intercept string `"int8"`, reject unsupported emulation and delegate every other dtype/argument to the captured target implementation. The installer synchronizes loaded same-name aliases. Remove when upstream handles the MetaX string descriptor and quantizer equivalently. |
| `enhancement/MRV2/model_runner.py`: `AsyncOutput`, `GPUModelRunner.__init__` | **Update; conditional narrow wrapper.** When `VLLM_METAX_DISABLE_ASYNC_OUTPUT` is enabled, the replacement delegates the complete v0.35 `AsyncOutput` conversion and fault handling while supplying the main stream as the copy stream. It forwards the new draft/verified-token arrays and KV-transfer callback so those v0.35 outputs are not dropped. Remove after a native copy-stream option or resolution of the recorded output-copy issue. |
| `enhancement/indexer_kv_dtype.py`: `IndexerKVDType`, `AttentionConfig.indexer_kv_dtype` | **Retain existing activation; inventory correction.** Extend target `config/attention.py` with INT8 and rebuild Pydantic metadata. Remove when the native config accepts INT8. This layout review does not validate INT8 cache execution. |
| `enhancement/MRV2/graph_eager_sync.py`: `CudaGraphManager.run_fullgraph`, `dispatch_cg_and_sync_dp` | Keep a single dispatch hook for multi-node graph ordering and the scoped eager override during Step5 handoff. Remove the override when the runner accepts per-step eager requests directly. |

## Shared performance enhancements

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `enhancement/performance/pp_batch_balance.py`: `Scheduler.schedule` | **Retain bounded synchronous PP balancing.** The v0.34 scheduler has no equivalent cap and always uses Model Runner V2. Transform only the RUNNING/WAITING pre-allocation and post-scheduling sites, preserving admission/input budgets, KV-holding queues and upstream preemption. Enable for synchronous MRv2, FCFS, DP=1, PP>1 without speculation; unsupported modes delegate. No supported hook can skip only excess decode rows in both loops. Dynamic target includes in-flight requests; overdue requests bypass the soft cap after at most PP deferrals. Remove after equivalent native balancing passes arrivals/draining and concurrency 16/32/64 correctness/performance checks. |
| `enhancement/performance/grouped_topk_router.py`: `GroupedTopKRouter._compute_routing` | **Update; retain MetaX dispatch.** Preserve target `model_executor/layers/fused_moe/router/grouped_topk_router.py` scoring/bias/scaling behavior around the MACA fused/SGL/fallback routes. SGL requires precompiled kernels: `USE_PRECOMPILED_KERNEL=0` with the SGL preference enabled uses native grouped-topk, since source mode does not load `mcoplib.sgl_kernel`. Apply target skip-padding semantics when enabled: padding rows receive zero weights and expert IDs -1. Remove when native router extension points support these MetaX kernels. Source-mode sigmoid routing, bias, scaling, patch binding and graph replay have scoped GPU component diagnostics in `../../.metax-upgrade/setup-preview/csrc-upgrade/`; formal whole-tree acceptance remains pending concurrent model edits. Precompiled SGL numerics and full MoE model execution remain separate obligations. |
| `enhancement/performance/gumbel_sample.py`: `Sampler._sample_random` | **Update; conditional activation.** Forward v0.33's `has_topp_only_rows` argument to `apply_top_k_top_p`, preserving sequence-length and fused-sampler branches. MCOPLIB receives `all_greedy=True` only when all selected temperatures are zero. Only attempt the optional MCOPLIB import when `USE_PRECOMPILED_KERNEL=1`; source mode leaves the upstream sampler installed without loading MCOPLIB. If `mcoplib.triton_gumbel_sample` cannot be imported, leave the upstream sampler installed. Remove when native sampling supports the equivalent MetaX kernel. The approved source-mode component set lacks this optional MCOPLIB module; fallback execution is not optimized-sampler validation. |

### Single-client in-flight routing

`enhancement/performance/single_client_inflight_lb.py` replaces
`vllm.v1.engine.core_client.DPLBAsyncMPClient.get_core_engine_for_request(self,
request: EngineCoreRequest) -> EngineIdentity`. **Retain opt-in policy:** the
v0.33.0 implementation has exact `engine_inflight` tracking but no routing-policy
extension point. An older coordinator snapshot can mask a newly freed slot.
`performance/__init__.py` activates the class-method patch; callers resolve the
replacement on the shared class. The captured original handles disabled and
multi-client calls unchanged. The enabled single-client path changes only the
base score to `inflight`, preserving KV pressure, scan rotation, explicit ranks,
pooling and streaming affinity, waiting-count updates and request bookkeeping.
No module alias rebinding is required for this instance method. Remove when
upstream provides equivalent scoring or a supported policy hook.
`tests/patch/test_single_client_inflight_lb.py` checks the installed binding,
stale snapshots, delegation, KV penalties, affinity, ties and completion tracking.
These component checks do not establish serving throughput or model correctness.

`enhancement/performance/w8a8_lm_head.py` replaces
`vllm.model_executor.layers.logits_processor.LogitsProcessor._apply_head(self,
lm_head, hidden_states, embedding_bias)`. **Retain opt-in acceleration:**
large-vocabulary models (e.g., 248k-vocab Qwen4 with MTP-4) spend significant
decode time in BF16 `lm_head` projections and no upstream extension point exists
inside `LogitsProcessor._apply_head`. `performance/__init__.py` activates the
class-method patch; disabled calls (`VLLM_METAX_W8A8_LMHEAD != "1"`), small
vocabularies (`< 100,000`), unaligned dimensions, mismatched `head_dtype`, and
uncached CUDA graph capture calls delegate directly to the captured original.
When enabled, per-channel symmetric INT8 weights are cached once outside graph
capture and invalidated on in-place weight version changes, then executed via
`ops.scaled_int8_quant` and `mctlass_ops.cutlass_scaled_mm`. Remove when
upstream provides a quantized `lm_head` linear method or hook.
`tests/patch/test_w8a8_lm_head.py` checks binding, delegation, eligibility
guards, capture-time safety, cache invalidation, and numerical agreement against
BF16 `F.linear`.

## Model patches

Model ownership takes priority over bugfix/enhancement/performance intent.
These packages are imported eagerly; model directory placement does not scope
a replacement automatically. Shared wrappers remain in the shared categories.

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `models/joyai/joyai_transformer_config.py`: `MODEL_ARCH_CONFIG_CONVERTORS["joyai_llm_flash"]` | **Retain.** Add only the JoyAI converter entry in `transformers_utils/model_arch_config_convertor.py`; identify MLA from the checkpoint's compressed/non-compressed architecture fields and inherit other conversion behavior. Remove when upstream recognizes this architecture equivalently. |
| `models/kimi_k3/disable_low_latency.py`: `_low_latency_table` | **Retain against v0.33.** Return `None` from target `models/kimi_k3/nvidia/low_latency_gemm.py` so capability aliases cannot install NVIDIA projection plans or enable KDA projection overlap on MACA. Both `enable_kimi_k3_low_latency_gemm` (model/MTP weight loading) and `try_low_latency_gemm` (MLA) resolve this module global. Remove when native dispatch checks backend support or equivalent MACA kernels are validated. Import/fallback checks do not establish Kimi-K3 model numerics. |
| `models/kimi_k3/disable_gemm_rs_ar.py`: `models/kimi_k3/nvidia/model.py:maybe_init_gemm_rs_ar` | **Retain narrow initializer guard.** The exact v0.33 initializer imports CuTe DSL when GEMM-AR (enabled by default) or GEMM-RS is requested. MACA lacks the required NVIDIA kernels and multicast support. Return `False` before that import so callers keep their ordinary linear path. The existing low-latency table patch covers a different initializer. No registry hook gates this function. Activate through `models/kimi_k3/__init__.py`; remove when native backend gating or validated equivalent MACA kernels cover both modes. Fresh normal-plugin binding and both mode/flag cases are component evidence against v0.35, without a complete-model or speed claim. |
| `models/qwen/qwen3_5_moe_loading.py`: `AutoWeightsLoader.load_weights` | **Retain.** Dequantize ignored INT8 shared-expert gates only for the exact Qwen3.5 MTP class; pair weights/scales regardless of input order and reject incomplete pairs. Delegate to the original loader, retaining its mapper and reload behavior. Remove when affected checkpoints or upstream loading resolve the ignored-gate mismatch. Real MTP weight loading remains required. |
| `models/telechat3/telechat3_yarn.py`: `_get_and_verify_max_len` | **Retain.** Temporarily normalize TeleChat3's rotary name for target `config/model.py` validation, preserve nested `None` RoPE entries and restore caller-owned config afterward. An already-scaled maximum of 32768 with factor 4 remains 32768. Remove when upstream recognizes `telechat3-yarn` with these length semantics. |

## Step5 model patches

In v0.35.0 (`4cc0dd4cb95e`), resolving `Step5ForCausalLM` or `Step5MTP`
through `models/step5/__init__.py` imports `patch/models/step5.py` on demand.
The eager patch list does not import it. Once loaded, the wrappers are
process-wide. Check activation with `tests/patch/test_step5_patch_layout.py`
and verify non-Step5 delegation in the same process before runtime sign-off.

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `models/step5_handoff.py` | Retain the runner execution context, graph dispatch and connector pre-forward hooks for Step5 paged transfers and simulated prefill. Remove when the connector receives the reordered batch layout before forward. |
| `models/step5_side_storage_profile.py` | Retain the Step5 worker profiling wrapper to account for private DSA scratch before KV sizing. Remove when the runner accounts for that storage. |
| `models/step5_summary_cache.py` | Retain KV binding and request update hooks to bind, clear and copy Step5 summary storage. Remove when the cache manager supports owner-linked side storage. |

## Removed and migrated patches

These entries are absent from the active patch tree and its initializer imports.
Migration destinations identify existing extension points, not additional active
monkey patches.

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `bugfix/minimax_m3_draft_config.py`: `SpeculativeConfig.__post_init__` | **Remove.** v0.35 resolves the MiniMax-M3 `dspark/` checkpoint through `DSparkSpeculatorConfig.default_model`, keeps the draft quantization, and validates the standalone architecture in the native speculator configuration. The compatibility bridge and its activation import are absent; the native path is retained. |
| `enhancement/performance/speculative_decode_perf.py` | **Remove.** Its `GPUModelRunner._may_reorder_batch` target belonged to MRV1. v0.35 removes that runner. The remaining MRV2 runner owns its batch ordering. |
| `models/minimax_m3/index_topk.py` | **Migrate to `vllm_metax/models/minimax_m3/common/ops/index_topk.py`.** Keep one-stage launches and the 16-row minimum decode tile. Inherit the complete v0.32 masked-pointer, score-buffer and split-K ABI changes; no upstream module/kernel replacement remains. |
| `models/minimax_m3/sparse_attn.py` | **Migrate to `vllm_metax/models/minimax_m3/common/ops/sparse_attn.py`.** Retain SUB_K=16 and minimum head tiles alongside target sentinel/causal/scale handling. Fix the all-empty merge locally; both the old patch and v0.32 produced NaNs for padded rows. |
| `models/minimax_m3/load_weights.py` | **Migrate to native backbone/MTP loaders and `metax/weight_loading.py`.** Keep destination-dependent inverse scales and interleaved hybrid coverage. Retire patch decorators, captured-original metadata and activation imports; top-level native text/VL methods own their loading sessions. |
| `models/minimax_m3/runtime.py` | **Migrate to `metax/model.py`.** Retain FP32 Gemma residual accumulation and standard TP reduction, but retire the global replacement of `fused_allreduce_gemma_rms_norm`; only MiniMax now uses the local helper. |
| `models/minimax_m3/dspark.py`, `models/minimax_m3/__init__.py` | **Migrate hidden-state capture into the native model; remove model-patch package and activation.** The deferred-FFN tap still needs a clone reduction. Only pre-model config hooks remain, under `bugfix/minimax_m3_draft_config.py` and the existing shared draft override. The old standalone DSpark path is a compatibility export. |
| `models/deepseek_v4/topk_global_indices_oob.py` | **Migrate to the independent local model; remove patch and activation.** v0.33 binds DeepSeek V4 execution to the copied `vllm_metax/models/deepseek_v4` implementation, so replacing the upstream module never reached production. The request/block bounds and packed-prefix behavior now live directly in `vllm_metax/models/deepseek_v4/common/ops/cache_utils.py`; the old patch module and model-patch package are deleted. |
| `bugfix/qwen/qwen4_exp.py`: `kernel_warmup`; retired `_CONFIG_REGISTRY` override | **Migrate warmup; remove patch and activation import.** `models/qwen4_exp/metax/warmup.py` now implements an upstream `VllmJitKernel` provider. The MetaX QSA metadata builder records raw/aligned block-table widths; `Qwen4ExpQSAAttention.__init__` registers the layer while either runner activates `JitWarmupRegistry` during model loading. At warmup, the provider reads the now-bound cache and creates immutable shape/stride/dtype, query-head and selection-width keys. The default KV binding method is unchanged. The upstream warmup entry owns the JIT switch and `process_local_only` behavior; no model scan or global replacement remains. Equal layouts deduplicate through the registry. Compile-only meta tensors preserve real allocation strides without allocating another KV cache. The production fallback indexer retains on-demand JIT. Transformers continues to own config validation and normalization; the obsolete config override stays removed. Registration and real compile checks are recorded in [the migration report](../../.metax-upgrade/patch-review-20261103/QSA_REGISTRY.md); they do not establish checkpoint, graph or model numerical correctness. |
| `bugfix/minimax_m3/video_processor_preprocess.py`: `MiniMaxM3VLVideoProcessor._preprocess` | **Remove.** Target commit `b558f160a2c0abcb5902acc3c91a14c38a4af173` removes the required `do_convert_rgb` argument in `transformers_utils/processors/minimax_m3.py`. Transformers owns RGB conversion before this call. The shim's removal condition is met; its activation import is gone and callers use the upstream class method directly. The isolated retirement probe does not establish full video-model correctness. |
| `enhancement/engram_config.py`: `EngramConfig.verify_model_config` | **Remove.** Target `config/engram.py` no longer restricts model verification to CUDA/ROCm, so OOT acceptance needs no platform-check override. Preserve native model/parallel validation and shared-memory/THP configuration handling. The removal condition is met and the activation import is gone; this does not prove the separate Engram execution implementation. |
| `enhancement/quant_kernels/mxfp8_kernel.py`: OOT MXFP8 candidate registration | **Migrate.** Use target `register_linear_kernel(..., PlatformEnum.OOT, "mxfp8")` through `vllm_metax/registry/linear_kernels/mxfp8.py`, imported by the registry initializer after `_ensure_global_patch()`. The private-table patch/import is absent. OOT registration remains necessary; kernel correctness is a registry obligation. |
| `enhancement/deepseek_v41_support.py`: package export `DeepseekV4FP8Config` | **Remove redundant export patch.** Target `model_executor/layers/quantization/__init__.py` uses the V4.1 package branch only for CUDA/ROCm. MetaX registers its quantization implementation through the platform/quantization registry instead. The package assignment and activation import are absent; retain verification of the actual registered config in the registry's audit scope. |
| `enhancement/quant_kernels/moe_align_block_size.py`: prior run-only native ABI bridge | **Remove from the active inventory; current runtime disposition needs revalidation.** An earlier run introduced a seven-argument MCOPLIB/eight-argument upstream wrapper bridge. The current tree contains neither this module nor its activation import. Its historical component/model results cannot establish current ABI compatibility, and absence alone does not prove the underlying issue was fixed. Do not retain the old appended active-patch claim. |

## Shared infrastructure

| Module | Purpose and repair reason | Removal condition |
| --- | --- | --- |
| `utils.py` | Install module/class replacements, preserve descriptors and record captured originals. Explicit submodule mode redirects the import cache and parent package without executing the original leaf. Generic alias synchronization uses names starting with `vllm`, including MetaX modules; the separate submodule public-export scan uses `vllm.`. Promote an automatically synchronized alias to an explicit target once; reject repeated/conflicting explicit installation. Preserve the final Triton JIT/autotune object and shared class owner. | All runtime patches migrate to native extension points or another installer. |
| `__init__.py` | Expose the shared `patch` decorator without installing runtime patches itself. | No module imports this package-level export. |
| `bugfix/__init__.py`, `bugfix/int8_w8a8/__init__.py`, `bugfix/triton_support/__init__.py` | Activate shared correctness fixes, including global PP communication, fused-scale loading and rejection-sampler patches. | Their child patches have all been removed or migrated. |
| `models/__init__.py`, `models/deepseek_v4/__init__.py`, `models/joyai/__init__.py`, `models/kimi_k3/__init__.py`, `models/qwen/__init__.py`, `models/telechat3/__init__.py` | Activate model-owned patches, including the Kimi-K3 table guard. JoyAI uses the model key rather than the former `joyai_support` feature name. | Their child patches have all been removed or migrated. |
| `enhancement/__init__.py`, `enhancement/chores/__init__.py`, `enhancement/distributed/__init__.py`, `enhancement/MRV2/__init__.py`, `enhancement/quant_kernels/__init__.py` | Activate the current enhancement modules. Quantized-kernel activation now contains only the FP8-block patch; Engram, MXFP8 and the historical MoE ABI bridge are not imported here. | Their child patches have all been removed or migrated. |
| `enhancement/performance/__init__.py` | Import grouped routing and conditional Gumbel sampling. | Their child patches have all been removed or migrated. |
| `template/class_method.py`, `template/module_attr.py` | Inactive descriptor-preserving/class and module-attribute examples, including alias synchronization and Triton decorator order. | The runtime patch mechanism is no longer needed. |

Generic alias synchronization uses the string prefix `vllm`, including
`vllm_metax` and other matching module names. Same-name MetaX bindings to the
original are therefore eligible; renamed references such as `_original_target`
and unrelated objects with the same name are preserved. The separate public-export
scan during whole-submodule replacement uses `vllm.` only. References inside local
variables or containers are outside both scans. Class-attribute replacement affects
the shared owner; it does not scan previously bound methods/property getters.
Installation, marker metadata and scan boundaries are documented in [README.md](README.md).

## Validation status

- The v0.35 review covers staged changes and the final working-tree activation
  chain. Current environment and check records are in the
  [v0.35.0 upgrade run](../../.metax-upgrade/release-upgrade/TODO.md).
  Historical patch-run records remain historical evidence. No full-model
  numerical acceptance is implied by this audit alone.
- The inventory also accounts for three previously omitted existing modules:
  the MoE-LoRA shared-memory helper, MRV2 async-output option and INT8 indexer
  config extension. Their inclusion corrects documentation, not runtime support.
- Run artifacts under `.metax-upgrade/release-upgrade/` include target mappings,
  signature/activation checks and per-task evidence. Historical artifact coverage and
  pending paths must be read explicitly; archived commits are not all completed reviews.
- Kernel launch recorders, AST comparisons and CPU stubs establish only their stated
  contracts. Native numerical checks remain required for the active kernel patches;
  distributed, PP/TP, speculative and graph configurations need their own evidence.
- Source, component, environment or contract changes invalidate affected prior checks.
  Neither the historical 0.30.0 audit nor a normal-entry run of an unrelated model
  certifies every patch in this inventory for v0.35.0.

The historical MiniMax native-model migration record remains separate from this
patch inventory. The v0.35 native DSpark configuration path is now covered by the
current patch review; the [model adaptation record](../models/minimax_m3/README.md)
continues to own non-patch model and kernel validation limits.
