# vLLM-MetaX v0.30.0 开发快照

[English](/release/0.30.0/en.md){ .md-button }

开发快照见 [v0.30.0-dev 分支](https://github.com/MetaX-MACA/vLLM-metax/tree/v0.30.0-dev)，配套上游 vLLM v0.30.0。2026 年 11 月发布的稳定版及其制品请参考 [releases/v0.30.0 分支](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.30.0)。

## 模型接入

- 新增 HY V4 文本及 HY V4 VL 图像模型接入。视觉路径支持图片输入。视频、MTP 和 DFlash 推测解码仍未接入。
- 更新 DeepSeek-V4 与 V4.1 的稀疏 MLA、图捕获填充和流水线 token ID 传递，并更新 GLM-5.3-Flash、MiniMax M3.1 Flash、Kimi K3 和 Qwen3.8-Flash-Next 接入。
- 更新预填充与解码分离、MoE 专家分发和 MRV2 调度。部署前请验证目标模型、量化和拓扑。

## 源码构建依赖

按[源码安装指南](/getting_started/installation/maca.md)检出插件开发分支及上游 vLLM v0.30.0。下表为此快照的源码依赖。

| 组件 | 版本 |
| --- | --- |
| vLLM | `0.30.0` |
| PyTorch | `2.10.0+metax3.9.0.8` |
| mcoplib | `0.4.14+g5780a78.maca3.9.0.31.torch2.10` |
| DeepEP | `1.0.0+metax3.9.0.11torch2.10` |
| DeepGEMM | `0.4.0+maca3.9.2.3` |
| MIXL | `1.0.0+maca3.9.0.100` |

其余版本见 `requirements/maca_private.txt`。稳定版和开发快照各有配套依赖。

## 运行时选项与限制

- 设置 `VLLM_METAX_TF32_HC_PRENORM_GEMM_IMPL_MCTLASSEX=1` 会让 TF32 mHC prenorm 选择 mctlassEx。默认值为 `0`，此时支持 FP8 的配置走 torch，其他配置走 mctlassEx。
- MRV2 默认关闭异步输出。测试异步输出下的硬件队列均衡时，需设置 `VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING=1` 和 `VLLM_METAX_DISABLE_ASYNC_OUTPUT=0`。
- HY V4 接入仍处于开发阶段。使用前请核对 checkpoint 和设备配置，并验证图像路径或多节点行为。

环境检查及服务验证见[快速开始](/getting_started/quickstart.md)和[部署指南](/release/common/common_zh.md)。
