# vLLM-MetaX v0.30.0 发布说明

[English](/release/0.30.0/en.md){ .md-button }

发布日期：2026 年 11 月

vLLM-MetaX v0.30.0 将插件对齐到上游 vLLM v0.30.0。源码及构建依赖见[发布分支](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.30.0)。

## 1. 主要更新

- **注意力与采样。** 修复图捕获填充批次时 BF16 稀疏 MLA 的解码元数据问题。Gumbel 采样根据本批活跃请求选择贪心路径。
- **DeepSeek-V4 与 V4.1。** 两个版本共用 FP8 量化配置。V4.1 在流水线各阶段间传递 token ID，供路由和 Engram 使用。TF32 mHC prenorm 后端按 `VLLM_METAX_SUPPORTS_FP8` 选择。
- **MoE 与分布式执行。** 更新 INT8 和 W4A8 专家分发，提供可选的 DeepEP 源端打包，并在 W4A8 专家并行路径上过滤非本地专家。MRV2 增加图捕获后的预热和可选的硬件队列均衡。

## 2. 版本依赖与镜像

下表为源码构建固定的版本。使用预构建镜像或 wheel 时，请在[下载页](https://developer.metax-tech.com/softnova/docker?package_name=vllm-metax:0.30.0-torch2.10)核对制品及其依赖版本。

| 组件 | 版本 |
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

其余固定版本见发布分支的 `requirements/maca_private.txt` 和 `requirements/common.txt`。启动及检查服务的步骤见[部署指南](/getting_started/deployment/zh.md)。

## 3. 模型与量化更新

| 模型 | 本版改动 |
| --- | --- |
| DeepSeek-V4 / V4.1 | 更新 DSpark 与 MTP，增加 V4.1 流水线 token 处理，共用 `deepseek_v4_fp8` 配置 |
| Qwen3.8-Flash-Next | 在 v0.29 初步接入的基础上增加预填充与解码分离路径，更新稀疏注意力和模型实现 |
| GLM-5.3-Flash | 增加 MetaX 模型接入，更新 INT8 索引与 MTP 路径 |
| MiniMax-M3 / M3.1 Flash | 更新权重加载和路由专家，接入 MXFP4 专家，并适配 MiniMax-M3 VL 的视频处理接口变化 |
| Kimi K3 | 接入 MetaX MXFP4 MoE，更新 MTP 路径 |

模型接入对应特定权重和配置。启用并行、量化和推测解码选项前，请核对下面的使用限制。

## 4. 从 v0.29 升级

1. 插件检出 `releases/v0.30.0`，搭配 vLLM v0.30.0，并按[安装指南](/getting_started/installation/zh.md)安装配套依赖。
2. 将 mcoplib 从 v0.29 源码使用的 0.4.14 升级至本版固定的 0.4.15 构建。本地扩展需在匹配的 MACA 和 PyTorch 环境重新编译。
3. MetaX 仍默认关闭 CUDA Graph 显存估算。跨版本对比性能时，请固定模型运行器、图模式、批次上限和显存设置。
4. MRV2 默认关闭异步输出。测试硬件队列均衡时设置 `VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING=1` 和 `VLLM_METAX_DISABLE_ASYNC_OUTPUT=0`。设置 `VLLM_METAX_SOURCE_PACKED_MOE=1` 可启用源端打包，要求启用 masked INT8 MoE 并使用兼容的 DeepEP 配置。

## 5. 已知问题

| 项目 | 限制 |
| --- | --- |
| DeepSeek-V4.1 分离部署 | 流式输出一致性，以及已测试的无 DeepEP 的 DP16/EP16 配置下的严格输出一致性，仍需验证。生产部署前请回归目标拓扑。 |
| MoE 源端打包 | 已通过部分算子测试。使用发布依赖的整模型精度、P/D 传输正确性和性能待验证。 |
| 权重兼容性 | DeepSeek-V4 的张量并行大小必须整除权重的 `o_groups`。请在目标权重与拓扑重新验证 LoRA MoE 和 MLA 与 MTP 组合。 |

## 6. 相关文档

- [快速开始与版本对应表](/getting_started/quickstart/zh.md#releases)
- [安装指南](/getting_started/installation/zh.md)
- [支持模型](/models/supported_models.md)
- [补丁管理](/developing/patches/README.md)
