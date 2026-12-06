<!--
SPDX-License-Identifier: Apache-2.0
2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
-->

# Runtime patch audit — vLLM 0.33.0

Reviewed upstream target: **v0.33.0**
(`4ba787ec9959e566d3b587a796dff07673324da5`); prior reviewed base was v0.32.0
(`5df63a7203cdb9328d824a27b682e77c7b9928be`). Patch paths below are relative
to `vllm_metax/patch/`; upstream source paths are relative to `vllm/`.
Transformers compatibility entries refer to the approved **5.19.0** environment.

The active patch modules are listed by category below.
Shared infrastructure and removed or migrated entries are tracked separately.
Decisions describe the retained implementation or its migration/removal;
**they do not declare all v0.33.0 runtime obligations complete**. Earlier 0.30.0
checks and patch-header dates remain historical evidence, not current acceptance.
Environment approval, source fingerprints and individual check results are maintained
in the [v0.33.0 upgrade run](../../.metax-upgrade/v0.33.0-upgrade-r2/TODO.md).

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
| `bugfix/fused_moe_lora_expert_bounds.py`: `_fused_moe_lora_small_batch_kernel`, `_run_fused_moe_lora_small_batch` | **Retain missing upper bound.** Exact v0.33 checks negative expert IDs and adapter validity but still forms weight pointers for IDs beyond the local expert count. There is no extension hook for this kernel guard. Preserve both complete target functions, decorators, persistent/chunk work loops and rank masks; add only the A-weight expert count and upper-bound predicate. Activate through `bugfix/__init__.py`; callers resolve the patched wrapper/kernel globals. Invalid rows preserve their existing output. Remove when the native kernel checks both expert bounds. Independent source-Triton component numerics cover valid/invalid IDs, adapter states, slices, routed weights and add/overwrite modes. |
| `bugfix/bytes_to_unicode.py`: `transformers.models.gpt2.tokenization_gpt2.bytes_to_unicode` | **Retain.** Restore the cached GPT-2 byte mapping only when the export is absent; affected remote tokenizers still import that legacy Transformers location. Remove when those tokenizers no longer require the removed export. Remote-tokenizer loading remains a separate validation obligation. |
| `bugfix/tokenizer.py`: `LlamaTokenizerFast.convert_to_native_format`, `AutoTokenizer.from_pretrained` | **Retain.** Select full serialized-backend loading when a real `tokenizer.json` is supplied; otherwise delegate native conversion. After normal loading of a local JoyAI checkpoint, restore its serialized backend while retaining added-token flags and checking token IDs. Remove each branch when Transformers/checkpoints preserve the same backend semantics without it. Llama and JoyAI round-trip behavior require separate checks. |
| `bugfix/draft_config_overrides.py`: `SpeculativeConfig.compose_draft_hf_overrides`, `SpeculativeConfig.hf_config_override` | **Update; retain dictionary inheritance and MetaX draft identity.** v0.33 added `transformers_mtp_overrides`; the replacement accepts that argument, delegates Transformers MTP overrides unchanged, composes callable overrides through the target implementation, and applies MetaX dictionary inheritance plus JoyAI/MiniMax identity only afterward. Empty dictionary overrides remain a module-referenceable callable. Remove when upstream supports draft dictionary inheritance and preserves these identities. |
| `bugfix/minimax_m3_draft_config.py`: `SpeculativeConfig.__post_init__` | **Update; retain configuration-only bridge.** v0.33 still resolves implicit DSpark to the target checkpoint and rewrites unrecognized draft architectures to DeepSeek. For MiniMax text/VL targets with `method='dspark'`, resolve local `dspark/config.json` or use the explicit draft path, require `DSparkMiniMaxDraftModel`, retain independent draft quantization, and reuse the current draft-TP, max-position, max-length and parallel-config helpers. All other targets/methods delegate to v0.33. Remove when upstream supports this standalone draft selection. |
| `bugfix/pp_mtp_draft_tokens.py` | **Retain until upstream pairs synchronous PP drafts with their sampled batch.** Imported by `enhancement/MRV2` after the output hooks. MRV2 `GPUModelRunner.sample_tokens` carries the drafts on that batch's output, `EngineCore.post_step` skips the unpaired RPC in synchronous PP MTP, and `Scheduler.update_from_output` publishes the paired drafts after the request advances. The queue and worker PP cadence remain in use. |
| `bugfix/pp_kv_cache_layout.py` | **Backport upstream #61294.** Intersect differing PP-stage layout declarations before invoking the v0.33 resolver. Stages reporting the unconstrained preference do not vote. The original resolver retains cache-spec checks, explicit overrides and connector selection. Remove when the target includes upstream `edad8b03c5`. |
| `bugfix/parallel_state.py`: `GroupCoordinator._should_use_all_gather` | **Retain.** Disable the PP send/recv all-gather optimization for the recorded MACA trap; target `distributed/parallel_state.py` still provides this optimization. Remove after MACA PP/TP validation demonstrates the native path is safe. This is a hardware workaround, not a general prohibition on all-gather. |
| `bugfix/int8_w8a8/int8_moe_config.py`: `int8_w8a8_moe_quant_config` | **Retain.** Target `model_executor/layers/fused_moe/config.py` still omits `gemm1_alpha`, `gemm1_beta` and `gemm1_clamp_limit` from the W8A8 constructor. Forward these SwiGLU parameters for affected models. Remove when the upstream W8A8 constructor forwards all three fields. |
| `bugfix/int8_w8a8/mla_chunked_prefill.py`: `_get_kv_b_proj_input_dtype` | **Retain.** For INT8 weights, preserve model-dtype activations because the MetaX linear method dynamically quantizes them. Delegate all other cases to target `model_executor/layers/attention/mla_attention.py`, including packed UINT8, INT32, ModelOpt and FP8 behavior. Remove when upstream supports this MetaX activation contract. |
| `bugfix/triton_support/rejection_sample.py`: `_insert_resampled_kernel`, `rejection_sample` | **Update; retain bounds and launch workarounds.** The v0.33 function now carries Fly entropy/window arguments and changed local-stats arguments. Both stats kernels receive the total logit-row count. The replacement changes the MACA resample block size from 1024 to 512 plus the MC3-15766 clamps/packed insert behavior. Preserve watermark deduplication, block verification and draft-stride contracts. Remove the clamps after equivalent upstream bounds or a verified fix; remove the launch replacement after reliable 1024-token MACA execution or an upstream tuning hook. |
| `bugfix/routed_experts_fused_weight_fix.py`: `RoutedExperts.load_weights` | **Retain.** For transposed fused checkpoints, normalize only CHANNEL scale tensors whose singleton axis is in the middle, e.g. `[E, 1, N]` to `[E, N, 1]`. Resolve the destination parameter before normalization; leave BLOCK scales unchanged and delegate the complete upstream loader. Remove when upstream or re-quantized checkpoints provide the native per-channel layout. Verify gate/up splitting, down projection and reloads. |
| `bugfix/triton_support/kda.py`: `kda_gate_fwd_kernel` | **Update; retain MACA tuning.** Refresh the target masked-pointer implementation from `third_party/flash_linear_attention/ops/kda.py`, retaining the autotune restriction that excludes 32 warps. Remove when native tuning selects configurations supported on MACA. Body/launch contract checks do not establish native numerical correctness. |
| `bugfix/triton_support/chunk_delta_h.py`: `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | **Update; retain MACA tuning.** Refresh target masked-pointer behavior from `third_party/flash_linear_attention/ops/chunk_delta_h.py` and retain single-stage tuning for the recorded shared-memory limit. Remove when upstream tuning or the backend resolves that restriction. Variable-length tails and native numerics remain validation obligations. |
| `bugfix/triton_support/fused_moe_lora_shmem.py`: `get_max_shared_memory_bytes` | **Retain existing activation; inventory correction.** Target `lora/ops/triton_ops/fused_moe_lora_op.py` receives the regular per-block limit (64 KiB fallback) so the one-shot MoE-LoRA launch can choose its smaller pipeline. Remove when upstream uses the limit enforced by MACA Triton. Current LoRA numerics/resource behavior is outside this layout review. |

## Enhancement patches

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `enhancement/static_eplb/static_eplb.py`: both `GPUModelRunner.load_model` methods, `EplbState.start_async_loop`, `EplbState.step` | **Refactor; retain four opt-in lifecycle hooks.** v0.33 still has no static placement file import/export hook. `static_eplb/placement.py` owns file formats and pure validation; `StaticEplbRecorder` in `static_eplb/recorder.py` owns configuration, state attachment, all-model import, native weight transfers, load collection and export. The patch module only wraps both load boundaries and shared async/step methods. Use native transfer/policy/map-commit APIs, including the renamed `stream` parameter for mixed-layout transfers. Wrap both runner load methods, retaining arguments and signatures; intercept the shared state step so MRV2 controller suppression and ordinary runner guards remain upstream-owned. Forward the complete step interface to the recorder, which owns profile/dummy/serving dispatch and calls native `rearrange(is_profile=True)` for profile reservation without re-entering patched `step`. Discard profile/dummy load, advance synchronized dummy iterations, and suppress asynchronous rebalancing only in static mode. Preserve routing tensor storage through native map commits; validate all model maps before moving weights. Remove when native EPLB supplies equivalent static file I/O and synchronized export. The [hook analysis](enhancement/static_eplb/README.md) documents both native call chains, pre-attachment async suppression and why registration/forward/controller methods remain native. Source-kernel component evidence, scoped limitations and regression inputs live in the [static EPLB run](../../.metax-upgrade/static-eplb-v033/TODO.md); this entry makes no complete-model claim. |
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
| `enhancement/MRV2/model_runner.py`: `AsyncOutput`, `GPUModelRunner.__init__` | **Update; conditional narrow wrapper.** When `VLLM_METAX_DISABLE_ASYNC_OUTPUT` is enabled, the replacement delegates the complete v0.33 `AsyncOutput` conversion and fault handling while supplying the main stream as the copy stream. This removes the extra stream without freezing evolving output fields. Remove after a native copy-stream option or resolution of the recorded output-copy issue. |
| `enhancement/indexer_kv_dtype.py`: `IndexerKVDType`, `AttentionConfig.indexer_kv_dtype` | **Retain existing activation; inventory correction.** Extend target `config/attention.py` with INT8 and rebuild Pydantic metadata. Remove when the native config accepts INT8. This layout review does not validate INT8 cache execution. |

## Shared performance enhancements

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `enhancement/performance/pp_batch_balance.py`: `Scheduler.schedule` | **Retain bounded synchronous PP balancing.** Exact v0.33 has no equivalent cap. Transform only the RUNNING/WAITING pre-allocation and post-scheduling sites, preserving admission/input budgets, KV-holding queues and upstream preemption. Enable for synchronous MRv2, FCFS, DP=1, PP>1 without speculation; unsupported modes delegate. No supported hook can skip only excess decode rows in both loops. Dynamic target includes in-flight requests; overdue requests bypass the soft cap after at most PP deferrals. Remove after equivalent native balancing passes arrivals/draining and concurrency 16/32/64 correctness/performance checks. |
| `enhancement/performance/fp32_router_gemv.py`: `GateLinear.__init__` | **Retain a narrow MACA fallback adaptation.** The v0.33 generic OOT FP32 gate uses the provider's default linear path. Eligible plain gates install a linear method with runtime single-row dispatch. `GateLinear.forward` still owns dtype conversion, bias return and specialized routes. Remove when the default provider has equivalent single-row performance. |
| `enhancement/performance/grouped_topk_router.py`: `GroupedTopKRouter._compute_routing` | **Update; retain MetaX dispatch.** Preserve target `model_executor/layers/fused_moe/router/grouped_topk_router.py` scoring/bias/scaling behavior around the MACA fused/SGL/fallback routes. SGL requires precompiled kernels: `USE_PRECOMPILED_KERNEL=0` with the SGL preference enabled uses native grouped-topk, since source mode does not load `mcoplib.sgl_kernel`. Apply target skip-padding semantics when enabled: padding rows receive zero weights and expert IDs -1. Remove when native router extension points support these MetaX kernels. Source-mode sigmoid routing, bias, scaling, patch binding and graph replay have scoped GPU component diagnostics in `../../.metax-upgrade/setup-preview/csrc-upgrade/`; formal whole-tree acceptance remains pending concurrent model edits. Precompiled SGL numerics and full MoE model execution remain separate obligations. |
| `enhancement/performance/gumbel_sample.py`: `Sampler._sample_random` | **Update; conditional activation.** Forward v0.33's `has_topp_only_rows` argument to `apply_top_k_top_p`, preserving sequence-length and fused-sampler branches. MCOPLIB receives `all_greedy=True` only when all selected temperatures are zero. Only attempt the optional MCOPLIB import when `USE_PRECOMPILED_KERNEL=1`; source mode leaves the upstream sampler installed without loading MCOPLIB. If `mcoplib.triton_gumbel_sample` cannot be imported, leave the upstream sampler installed. Remove when native sampling supports the equivalent MetaX kernel. The approved source-mode component set lacks this optional MCOPLIB module; fallback execution is not optimized-sampler validation. |
| `enhancement/performance/speculative_decode_perf.py`: `GPUModelRunner._may_reorder_batch` | **Retain.** Delegate ordinary paths; when speculative decode/backend grouping is enabled, preserve the four request regions and stably bucket completed-prefill decodes by query length. Example: `[D:3, D:1, D:2, D:1, S:2, L:8, P:4]` becomes `[D:1, D:1, D:2, D:3, S:2, L:8, P:4]`. Keep request state aligned through swaps. Remove when native batch ordering provides the needed decode buckets; preserve each non-decode region's order without claiming upstream's subset sorting is globally stable. |

## Model patches

Step5's private CSA cache uses `models/step5_summary_cache.py`. It binds
after the owner attention cache and follows scheduler block zeroing and
copy-on-write in both runners. Remove the patch when the framework exposes
owner-linked side storage with the same lifecycle.

Step5 P/D uses `models/step5_handoff.py` with Model Runner V2. Its connector
wrapper runs the handoff after metadata binding and supplies the reordered
batch rows, CPU token counts and complete request block tables.
The wrappers activate through `models/__init__.py`, scope execution to Step5
P/D connectors with a registered handoff, and leave graph capture outside the
restore. Remove them when vLLM exposes the corresponding pre-forward connector
hook with batch layout.

Model ownership takes priority over bugfix/enhancement/performance intent.
These packages are imported eagerly; model directory placement does not scope
a replacement automatically. Shared wrappers remain in the shared categories.

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `models/joyai/joyai_transformer_config.py`: `MODEL_ARCH_CONFIG_CONVERTORS["joyai_llm_flash"]` | **Retain.** Add only the JoyAI converter entry in `transformers_utils/model_arch_config_convertor.py`; identify MLA from the checkpoint's compressed/non-compressed architecture fields and inherit other conversion behavior. Remove when upstream recognizes this architecture equivalently. |
| `models/kimi_k3/disable_low_latency.py`: `_low_latency_table` | **Retain against v0.33.** Return `None` from target `models/kimi_k3/nvidia/low_latency_gemm.py` so capability aliases cannot install NVIDIA projection plans or enable KDA projection overlap on MACA. Both `enable_kimi_k3_low_latency_gemm` (model/MTP weight loading) and `try_low_latency_gemm` (MLA) resolve this module global. Remove when native dispatch checks backend support or equivalent MACA kernels are validated. Import/fallback checks do not establish Kimi-K3 model numerics. |
| `models/kimi_k3/disable_gemm_rs_ar.py`: `models/kimi_k3/nvidia/model.py:maybe_init_gemm_rs_ar` | **Retain narrow initializer guard.** The exact v0.33 initializer imports CuTe DSL when GEMM-AR (enabled by default) or GEMM-RS is requested. MACA lacks the required NVIDIA kernels and multicast support. Return `False` before that import so callers keep their ordinary linear path. The existing low-latency table patch covers a different initializer. No registry hook gates this function. Activate through `models/kimi_k3/__init__.py`; remove when native backend gating or validated equivalent MACA kernels cover both modes. Fresh normal-plugin binding and both mode/flag cases are component evidence, without a complete-model or speed claim. |
| `models/qwen/qwen3_5_moe_loading.py`: `AutoWeightsLoader.load_weights` | **Retain.** Dequantize ignored INT8 shared-expert gates only for the exact Qwen3.5 MTP class; pair weights/scales regardless of input order and reject incomplete pairs. Delegate to the original loader, retaining its mapper and reload behavior. Remove when affected checkpoints or upstream loading resolve the ignored-gate mismatch. Real MTP weight loading remains required. |
| `models/telechat3/telechat3_yarn.py`: `_get_and_verify_max_len` | **Retain.** Temporarily normalize TeleChat3's rotary name for target `config/model.py` validation, preserve nested `None` RoPE entries and restore caller-owned config afterward. An already-scaled maximum of 32768 with factor 4 remains 32768. Remove when upstream recognizes `telechat3-yarn` with these length semantics. |

## Removed and migrated patches

These entries are absent from the active patch tree and its initializer imports.
Migration destinations identify existing extension points, not additional active
monkey patches.

| Module / target | Decision, repair reason and removal condition |
| --- | --- |
| `models/minimax_m3/index_topk.py` | **Migrate to `vllm_metax/models/minimax_m3/common/ops/index_topk.py`.** Keep one-stage launches and the 16-row minimum decode tile. Inherit the complete v0.32 masked-pointer, score-buffer and split-K ABI changes; no upstream module/kernel replacement remains. |
| `models/minimax_m3/sparse_attn.py` | **Migrate to `vllm_metax/models/minimax_m3/common/ops/sparse_attn.py`.** Retain SUB_K=16 and minimum head tiles alongside target sentinel/causal/scale handling. Fix the all-empty merge locally; both the old patch and v0.32 produced NaNs for padded rows. |
| `models/minimax_m3/load_weights.py` | **Migrate to native backbone/MTP loaders and `metax/weight_loading.py`.** Keep destination-dependent inverse scales and interleaved hybrid coverage. Retire patch decorators, captured-original metadata and activation imports; top-level native text/VL methods own their loading sessions. |
| `models/minimax_m3/runtime.py` | **Migrate to `metax/model.py`.** Retain FP32 Gemma residual accumulation and standard TP reduction, but retire the global replacement of `fused_allreduce_gemma_rms_norm`; only MiniMax now uses the local helper. |
| `models/minimax_m3/dspark.py`, `models/minimax_m3/__init__.py` | **Migrate hidden-state capture into the native model; remove model-patch package and activation.** The deferred-FFN tap still needs a clone reduction. Only pre-model config hooks remain, under `bugfix/minimax_m3_draft_config.py` and the existing shared draft override. The old standalone DSpark path is a compatibility export. |
| `models/deepseek_v4/topk_global_indices_oob.py` | **Migrate to the independent local model; remove patch and activation.** v0.33 binds DeepSeek V4 execution to the copied `vllm_metax/models/deepseek_v4` implementation, so replacing the upstream module never reached production. The request/block bounds and packed-prefix behavior now live directly in `vllm_metax/models/deepseek_v4/common/ops/cache_utils.py`; the old patch module and model-patch package are deleted. |
| `bugfix/qwen/qwen4_exp.py`: `kernel_warmup`; retired `_CONFIG_REGISTRY` override | **Migrate warmup; remove patch and activation import.** `models/qwen4_exp/metax/warmup.py` now implements an upstream `VllmJitKernel` provider. The MetaX QSA metadata builder records raw/aligned block-table widths; `Qwen4ExpQSAAttention.__init__` registers the layer while either runner activates `JitWarmupRegistry` during model loading. At warmup, the provider reads the now-bound cache and creates immutable shape/stride/dtype, query-head and selection-width keys. The default KV binding method is unchanged. The upstream warmup entry owns the JIT switch and `process_local_only` behavior; no model scan or global replacement remains. Equal layouts deduplicate through the registry. Compile-only meta tensors preserve real allocation strides without allocating another KV cache. The production fallback indexer retains on-demand JIT. Transformers continues to own config validation and normalization; the obsolete config override stays removed. Registration and real compile checks are recorded in [the migration report](../../.metax-upgrade/patch-review-20261103/QSA_REGISTRY.md); they do not establish checkpoint, graph or model numerical correctness. |
| `bugfix/minimax_m3/video_processor_preprocess.py`: `MiniMaxM3VLVideoProcessor._preprocess` | **Remove.** Target commit `b558f160a2c0abcb5902acc3c91a14c38a4af173` removes the required `do_convert_rgb` argument in `transformers_utils/processors/minimax_m3.py`. Transformers owns RGB conversion before this call. The shim's removal condition is met; its activation import is gone and callers use the upstream class method directly. The isolated retirement probe does not establish full video-model correctness. |
| `enhancement/engram_config.py`: `EngramConfig.verify_model_config` | **Remove.** Target `config/engram.py` no longer restricts model verification to CUDA/ROCm, so OOT acceptance needs no platform-check override. Preserve native model/parallel validation and shared-memory/THP configuration handling. The removal condition is met and the activation import is gone; this does not prove the separate Engram execution implementation. |
| Step5 runtime replacement of upstream FlashAttention | **Remove.** Step5's backend supplies its own KV splitter and FA adapter via the MetaX implementation. The common platform FA patch keeps its original behavior. |
| `bugfix/__init__.py`: process-wide FP8 scale inversion | **Remove.** Target v0.33 uses `weight_scale_inv` as the block-scale parameter name. The experiment scanned all floating-point parameters by suffix and changed their values across models. The activation and the duplicate quantization registry wrapper are removed. |
| `enhancement/quant_kernels/mxfp8_kernel.py`: OOT MXFP8 candidate registration | **Migrate.** Use target `register_linear_kernel(..., PlatformEnum.OOT, "mxfp8")` through `vllm_metax/registry/linear_kernels/mxfp8.py`, imported by the registry initializer after `_ensure_global_patch()`. The private-table patch/import is absent. OOT registration remains necessary; kernel correctness is a registry obligation. |
| `enhancement/deepseek_v41_support.py`: package export `DeepseekV4FP8Config` | **Remove redundant export patch.** Target `model_executor/layers/quantization/__init__.py` uses the V4.1 package branch only for CUDA/ROCm. MetaX registers its quantization implementation through the platform/quantization registry instead. The package assignment and activation import are absent; retain verification of the actual registered config in the registry's audit scope. |
| `enhancement/quant_kernels/moe_align_block_size.py`: prior run-only native ABI bridge | **Remove from the active inventory; current runtime disposition needs revalidation.** An earlier run introduced a seven-argument MCOPLIB/eight-argument upstream wrapper bridge. The current tree contains neither this module nor its activation import. Its historical component/model results cannot establish current ABI compatibility, and absence alone does not prove the underlying issue was fixed. Do not retain the old appended active-patch claim. |

## dev032 port sync (mx/v0.32.0-dev -> mx/v0.33.0-dev)

Source branch: `dev032` tip `87b1b9cd`; reference release line:
`origin/vLLM-metax-0.32.0_rel3.10.1`. The port review was completed against
v0.33.0 (`4ba787ec9959e566d3b587a796dff07673324da5`). This section records
the dev032 audit/port items that are still relevant to the v0.33.0 inventory,
after re-checking the current tree and the matching upstream vLLM release.

| Item | v0.33.0 status |
| --- | --- |
| `_custom_ops.gptq_gemm` new 7-argument schema | **Carried from dev032 and aligned with upstream v0.33 exllama caller.** The old MetaX wrapper with workspace arguments is incompatible with `vllm/model_executor/kernels/linear/mixed_precision/exllama.py` in v0.33.0. The new signature passes `use_exllama`, `use_v2_format` and `bit`. Remove when the native operator and fake-registration path expose the same schema without a MetaX wrapper. Runtime confirmation against the installed `torch.ops._C.gptq_gemm` ABI in the 3.10.1.3 / torch 2.13 wheel is still required before claiming GPTQ/Exllama model acceptance. |
| `patch/enhancement/pp_kv_cache.py` empty-PP-group guard | **Superseded by native code.** `vllm_metax/v1/core/kv_cache_config_builder.py` (`MacaKVCacheConfigBuilder`) now filters only non-local tensor views while preserving global group IDs/sizing. No patch module was carried. |
| `patch/enhancement/performance/int8_moe_eplb.py` | **Superseded by native registry method.** `CompressedTensorsW8A8Int8MoEMethod.supports_eplb` returns `True` in `vllm_metax/registry/quant_config/compressed_tensors_moe/compressed_tensors_moe_w8a8_int8.py`. No patch module was carried. |
| DeepEP / DeepGEMM / source-packed / Mooncake early-ready port | **Already represented in v0.33.0 tree by the native MoE/DeepEP, source-packed and Mooncake early-ready implementations.** No additional patch module was imported in this sync; audit decisions for those native paths remain in their owning native modules/registry entries. |
| DeepSeek V4.1 pipeline identities / DP-EP Engram contiguity | **Already present in v0.33.0 native model path (`models/deepseek_v41`, `models/deepseek_v4`); no patch module carried.** The historical dev032 validation log is retained as prior evidence, not as v0.33 runtime acceptance. |
| BF16 sparse MLA trailing graph-padding `decode_seq_lens` | **Not carried.** v0.33's `v1/attention/backends/mla/flashmla_sparse.py` already keeps `row_reqs`/`decode_seq_lens` aligned with `num_decode_tokens`; the dev032 defensive zero-padding no-op hunk was omitted. Reopen only if BF16 sparse MLA decode with FULL CUDA graph regresses. |
| post-capture warmup removal | **Not carried as a patch module.** Upstream v0.33 gates `warmup_kernels` behind `enable_jit_warmup`; the GLM4.6/7 MTP cudagraph path should be re-validated on MACA if the old illegal-access symptom appears. |
| `triton_support/deepencoder_log2e.py` (new from updated dev032: `5611607b3`) | **Carried.** v0.33 upstream `vllm.model_executor.models.deepencoder` still references `LOG2E` directly and does not wrap it with `tl.constexpr`; the dev032 kernel body matches the v0.33 kernel signature. The patch is active through `bugfix/triton_support/__init__.py`. Runtime compile/DeepEncoder execution on MACA remains a validation obligation. |
| qwen4_exp QSA MMA score kernels (new from updated dev032: `1d3a944d`) | **Not carried in this sync.** dev0330 already has a separate MMA-based QSA indexer (`models/qwen4_exp/metax/ops/qsa_indexer.py`); the dev032 change optimizes the memory-bounded fallback path (`qsa_indexer_fallback.py`) with opt-in `VLLM_METAX_QSA_MMA_SCORE` kernels. Decide explicitly whether the fallback path needs this performance port and validate it against the installed runtime before carrying. |

No extra bugfix/enhancement patch module was added to the active activation
chain for this sync; the only runtime diff is the `_custom_ops.gptq_gemm`
signature update. The v0.33.0 validation and environment records remain the
source of truth for runtime acceptance; this section only records the port
decision and does not claim full model numerical approval.

## Shared infrastructure

| Module | Purpose and repair reason | Removal condition |
| --- | --- | --- |
| `utils.py` | Install module/class replacements, preserve descriptors and record captured originals. Explicit submodule mode redirects the import cache and parent package without executing the original leaf. Generic alias synchronization uses names starting with `vllm`, including MetaX modules; the separate submodule public-export scan uses `vllm.`. Promote an automatically synchronized alias to an explicit target once; reject repeated/conflicting explicit installation. Preserve the final Triton JIT/autotune object and shared class owner. | All runtime patches migrate to native extension points or another installer. |
| `__init__.py` | Expose the shared `patch` decorator without installing runtime patches itself. | No module imports this package-level export. |
| `bugfix/__init__.py`, `bugfix/int8_w8a8/__init__.py`, `bugfix/triton_support/__init__.py` | Activate shared correctness fixes, including global PP communication, fused-scale loading and rejection-sampler patches. | Their child patches have all been removed or migrated. |
| `models/__init__.py`, `models/deepseek_v4/__init__.py`, `models/joyai/__init__.py`, `models/kimi_k3/__init__.py`, `models/qwen/__init__.py`, `models/telechat3/__init__.py` | Activate model-owned patches, including the Kimi-K3 table guard. JoyAI uses the model key rather than the former `joyai_support` feature name. | Their child patches have all been removed or migrated. |
| `enhancement/__init__.py`, `enhancement/chores/__init__.py`, `enhancement/distributed/__init__.py`, `enhancement/MRV2/__init__.py`, `enhancement/quant_kernels/__init__.py` | Activate the current enhancement modules. Quantized-kernel activation now contains only the FP8-block patch; Engram, MXFP8 and the historical MoE ABI bridge are not imported here. | Their child patches have all been removed or migrated. |
| `enhancement/performance/__init__.py` | Import grouped routing, speculative batch ordering and conditional Gumbel sampling. | Their child patches have all been removed or migrated. |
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

- The v0.33 review covers staged changes and the final working-tree
  activation chain. Its [environment and check records](../../.metax-upgrade/patch-review-20261104/TODO.md)
  distinguish index evidence from final repairs. The index is preserved; repairs
  remain unstaged. No full-model numerical acceptance is implied.
- The inventory also accounts for three previously omitted existing modules:
  the MoE-LoRA shared-memory helper, MRV2 async-output option and INT8 indexer
  config extension. Their inclusion corrects documentation, not runtime support.
- Run artifacts under `.metax-upgrade/v0.33.0-upgrade-r2/` include target mappings,
  signature/activation checks and per-task evidence. Historical artifact coverage and
  pending paths must be read explicitly; archived commits are not all completed reviews.
- Kernel launch recorders, AST comparisons and CPU stubs establish only their stated
  contracts. Native numerical checks remain required for the active kernel patches;
  distributed, PP/TP, speculative and graph configurations need their own evidence.
- Source, component, environment or contract changes invalidate affected prior checks.
  Neither the historical 0.30.0 audit nor a normal-entry run of an unrelated model
  certifies every patch in this inventory for v0.33.0.

The MiniMax native-model migration is reviewed against the same v0.33.0 NVIDIA
source, with its own [confirmed environment and current evidence](../../.metax-upgrade/minimax-m3-model-migration-20261104/TODO.md).
The [model adaptation record](../models/minimax_m3/README.md) details non-patch
contracts and validation limits; those model/kernel findings are outside this patch inventory.
