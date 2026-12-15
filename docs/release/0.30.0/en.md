# vLLM-MetaX v0.30.0 development snapshot

[中文](/release/0.30.0/zh.md){ .md-button }

The development snapshot is available from the [v0.30.0-dev branch](https://github.com/MetaX-MACA/vLLM-metax/tree/v0.30.0-dev). It targets vLLM v0.30.0. For the November 2026 stable release and its artifacts, use the [releases/v0.30.0 branch](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.30.0).

## Model integration

- Adds text and image model integrations for HY V4 and HY V4 VL. The vision path handles image inputs. Video and MTP or DFlash speculative decoding are outside this integration.
- Updates the DeepSeek-V4 and V4.1 paths for sparse MLA, graph padding, and pipeline token IDs. Updates GLM-5.3-Flash, MiniMax M3.1 Flash, Kimi K3, and Qwen3.8-Flash-Next integrations.
- Updates prefill and decode disaggregation, MoE dispatch, and MRV2 scheduling. Validate the target model, quantization, and topology before deploying these paths.

## Source build dependencies

Follow the [source installation guide](/getting_started/installation/maca.md). It checks out the development plugin branch and upstream vLLM v0.30.0. The pins below belong to this source snapshot.

| Component | Version |
| --- | --- |
| vLLM | `0.30.0` |
| PyTorch | `2.10.0+metax3.9.0.8` |
| mcoplib | `0.4.14+g5780a78.maca3.9.0.31.torch2.10` |
| DeepEP | `1.0.0+metax3.9.0.11torch2.10` |
| DeepGEMM | `0.4.0+maca3.9.2.3` |
| MIXL | `1.0.0+maca3.9.0.100` |

See `requirements/maca_private.txt` for the remaining pins. The stable release and this snapshot have separate dependency sets.

## Runtime options and limits

- `VLLM_METAX_TF32_HC_PRENORM_GEMM_IMPL_MCTLASSEX=1` selects the mctlassEx backend for TF32 mHC prenorm. It defaults to `0`. Without the override, an FP8-capable configuration selects the torch path, and other configurations select mctlassEx.
- MRV2 asynchronous output is disabled by default. Testing hardware queue balancing with asynchronous output requires `VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING=1` and `VLLM_METAX_DISABLE_ASYNC_OUTPUT=0`.
- Treat HY V4 integration as development status. Check the checkpoint and device configuration, and verify the image path or multi-node behavior before use.

See the [Quickstart](/getting_started/quickstart.md) and [deployment guide](/release/common/common_en.md) for environment and service checks.
