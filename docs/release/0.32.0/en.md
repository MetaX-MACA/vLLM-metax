# vLLM-MetaX v0.32.0 Release Notes

[中文](/release/0.32.0/zh.md){ .md-button }

Release date: December 2026

The [v0.32.0 plugin branch](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.32.0) pairs with [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0). The changes below are relative to v0.30.0.

## 1. Main changes

- **Sparse attention.** Sparse MLA rebuilds the request mapping for the second MTP draft token and reuses padding masks and masked top-k indices during decode. The plugin registers the `FLASH_ATTN_DIFFKV` backend for models with different key and value head sizes.
- **Distributed execution.** In multi-node data parallel runs, MRV2 waits for local full-graph replay to finish before submitting an uneven eager batch. Keep `VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER=1` on all nodes to use this default safeguard.
- **Expert routing.** Eligible single-token FP32 gates use a Triton matrix-vector kernel. Set `MACA_VLLM_ENABLE_FP32_ROUTER_GEMV=0` to restore the original GateLinear path.

## 2. Dependencies and images

For the Python 3.12 image, see the [download page](https://developer.metax-tech.com/softnova/docker?chip_name=MXC500&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=vllm-metax&frame_version=0.32.0&python_version=3.12). The following versions apply to source builds.

| Component | Version |
| --- | --- |
| vLLM | `0.32.0` |
| PyTorch | `2.10.0+metax3.10.1.3` |
| mcoplib | `0.4.16+g5610668.maca3.10.0.27.torch2.10` |
| DeepEP | `1.0.0+metax3.10.1.1torch2.10` |
| DeepGEMM | `0.5.0+maca3.10.1.1torch2.10` |
| Apache TVM FFI | `0.1.11+maca` |
| TileLang | `0.1.13+maca` |
| MIXL | `1.0.0+maca3.10.1.12` |
| Transformers | `>=5.16.1, <5.20.0` |

See the [requirements](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.32.0/requirements) for the complete list and the [deployment guide](/getting_started/deployment/en.md) for service checks.

## 3. Model and quantization changes

| Model | Changes |
| --- | --- |
| GLM-5.3-Flash | With `indexer_kv_dtype=auto`, the DSA indexer selects FP8 when the platform supports it and INT8 otherwise. Explicit settings take precedence. |
| Qwen3.8-Flash-Next | Updates sparse index selection and the prefill/decode split. Compatible MoE checkpoints can load MXFP4 routed experts while keeping FP8 linear layers. |
| MiniMax-M3 | Integrates text and vision-language implementations. MXFP4 routed experts require BF16 activations and expert dimensions divisible by 32 after sharding. Expert bias and LoRA are unsupported on this path. |
| DeepSeek-V4.1 | Updates sparse attention and retains W4A8 local-expert filtering and pipeline token forwarding. |

## 4. Upgrading from v0.30.0

1. For a source build, use Python 3.11 or 3.12. Check out `releases/v0.32.0` for the plugin and tag `v0.32.0` for vLLM. Follow the [installation guide](/getting_started/installation/en.md).
2. Move from mcoplib 0.4.15 to the 0.4.16 build above. Rebuild local extensions with the matching PyTorch and MACA libraries.
3. Update custom imports from `patch/performance` to `patch/enhancement/performance`. Source packing remains opt-in through `VLLM_METAX_SOURCE_PACKED_MOE=1` and requires masked INT8 MoE and compatible DeepEP settings.

## 5. Known issues

Of the 495 selected regression tests, 476 passed and 19 failed.

- **FlashAttention (15 failures).** The checks cover head dimensions, backend selection and page sizes. Avoid direct paged FA2 calls with QK/V head dimensions `128/192` or `192/112`. The generic selector accepts both pairs, but BF16 results differed from the FP32 reference. For unequal dimensions, use the dedicated DiffKV backend with `192/128`. It rejects both affected pairs. The generic checks also accept a zero block size, and the cache wrapper can pass a six-token page to the kernel without first rejecting it.
- **MRV2 warmup (4 failures).** The worker synchronizes once after graph capture. These tests still expect a second warmup pass and its failure handling.

- **DeepSeek-V4.1.** The v0.30.0 checks left streaming consistency and output parity with DP16/EP16 without DeepEP unresolved. Recheck your deployment on v0.32.0. For DeepSeek-V4, the tensor-parallel size must divide the checkpoint's `o_groups`.
- **Quantized experts.** The v0.30.0 source-packing checks covered selected operators. Full-model accuracy, disaggregated KV transfer and throughput still need validation on the target topology. Validate MiniMax-M3 MXFP4 with the intended weights before deployment.

## 6. Related documentation

- [Quickstart and version matrix](/getting_started/quickstart/en.md#releases)
- [Installation guide](/getting_started/installation/en.md)
- [Supported models](/models/supported_models.md)
- [Patch management](/developing/patches/README.md)
