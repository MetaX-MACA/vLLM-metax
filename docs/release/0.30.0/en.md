# vLLM-MetaX v0.30.0 Release Notes

[中文](/release/0.30.0/zh.md){ .md-button }

Release date: November 2026

vLLM-MetaX v0.30.0 aligns the plugin with vLLM v0.30.0. See the [release branch](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.30.0) for source and build dependencies.

## 1. Main changes

- **Attention and sampling.** Fix BF16 sparse MLA decode metadata when graph capture pads batches, and use the active request slots to choose the Gumbel sampler's greedy path.
- **DeepSeek-V4 and V4.1.** Share the FP8 quantization configuration across the two variants. V4.1 carries token IDs across pipeline stages for routing and Engram, and the plugin corrects TF32 mHC prenorm backend selection according to `VLLM_METAX_SUPPORTS_FP8`.
- **MoE and distributed execution.** Update INT8 and W4A8 expert dispatch, add optional DeepEP source packing, and apply a local-expert filter on the W4A8 expert-parallel path. MRV2 adds post-capture warmup and optional hardware queue balancing.

## 2. Dependencies and images

These are the pins for a source build. For a prebuilt image or wheel, check the exact artifact and dependency versions on the [download page](https://developer.metax-tech.com/softnova/docker?package_name=vllm-metax:0.30.0-torch2.10).

| Component | Version |
| --- | --- |
| vLLM | `0.30.0` |
| PyTorch | `2.10.0+metax3.9.0.8` |
| mcoplib | `0.4.15+gb2eda6c.maca3.9.0.31.torch2.10` |
| DeepEP | `1.0.0+metax3.9.0.11torch2.10` |
| DeepGEMM | `0.4.0+maca3.9.2.3` |
| Apache TVM FFI | `0.1.11+maca` |
| TileLang | `0.1.12+maca` |
| MIXL | `1.0.0+maca3.9.0.103` |
| Transformers | `>=5.10.4` |

The release branch lists the remaining pins in `requirements/maca_private.txt` and `requirements/common.txt`. Follow the [deployment guide](/getting_started/deployment/en.md) to start and check a service.

## 3. Model and quantization changes

| Model | Changes in this release |
| --- | --- |
| DeepSeek-V4 / V4.1 | Updates DSpark and MTP, adds V4.1 pipeline token handling, and shares the `deepseek_v4_fp8` configuration |
| Qwen3.8-Flash-Next | Extends the initial v0.29 integration with prefill/decode disaggregation and updates the sparse attention and model paths |
| GLM-5.3-Flash | Adds MetaX model integration and updates INT8 indexing and MTP paths |
| MiniMax-M3 / M3.1 Flash | Updates weight loading and routed experts, adds MXFP4 expert support, and handles the video-processor API change for MiniMax-M3 VL |
| Kimi K3 | Adds the MetaX MXFP4 MoE integration and updates MTP handling |

Model integration covers specific checkpoints and configurations. Check the limits below before enabling parallel, quantization, or speculative decoding options.

## 4. Upgrading from v0.29

1. Use the `releases/v0.30.0` plugin branch with vLLM v0.30.0. Install the matching dependency set using the [installation guide](/getting_started/installation/en.md).
2. Upgrade mcoplib from the v0.29 source baseline of 0.4.14 to the pinned 0.4.15 build. Rebuild custom extensions against the matching MACA and PyTorch environment.
3. CUDA Graph memory estimation stays disabled by default on MetaX. For comparable benchmarks, keep the model runner, graph mode, batch limits, and memory settings fixed across releases.
4. MRV2 disables asynchronous output by default. To test hardware queue balancing, set `VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING=1` and `VLLM_METAX_DISABLE_ASYNC_OUTPUT=0`. Source-packed MoE is opt-in through `VLLM_METAX_SOURCE_PACKED_MOE=1` and requires masked INT8 MoE and a compatible DeepEP configuration.

## 5. Known issues

| Area | Limit |
| --- | --- |
| DeepSeek-V4.1 disaggregated serving | Streaming output consistency and strict output parity in the tested DP16/EP16 configuration without DeepEP remain unverified. Validate the target topology before production use. |
| Source-packed MoE | Limited operator checks passed. Full-model accuracy, P/D transfer correctness, and performance with the release dependencies need confirmation. |
| Checkpoint compatibility | For DeepSeek-V4, choose a tensor-parallel size that divides the checkpoint's `o_groups`. Recheck LoRA MoE and MLA with MTP on the target weights and topology. |

## 6. Related documentation

- [Quickstart and version matrix](/getting_started/quickstart/en.md#releases)
- [Installation guide](/getting_started/installation/en.md)
- [Supported models](/models/supported_models.md)
- [Patch management](/developing/patches/README.md)
