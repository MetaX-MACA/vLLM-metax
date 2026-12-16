# vLLM-MetaX v0.32.0 发布说明

[English](/release/0.32.0/en.md){ .md-button }

发布日期：2026 年 12 月

[v0.32.0 插件分支](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.32.0) 配套使用 [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0)。以下变化以 v0.30.0 为基准。

## 1. 主要更新

- **稀疏注意力。** 稀疏 MLA 为 MTP 的第二个草稿 token 重建请求映射，并在解码时复用填充掩码和带掩码的 Top-K 索引。插件注册了 `FLASH_ATTN_DIFFKV` 后端，供 K、V 头维度不同的模型使用。
- **分布式执行。** 多机数据并行时，MRV2 在提交各卡大小不一致的 eager 批次前，等待本地完整计算图回放结束。所有节点保持默认设置 `VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER=1` 即可启用此保护。
- **专家路由。** 符合条件的单 token FP32 门控计算改用 Triton 矩阵向量乘内核。设置 `MACA_VLLM_ENABLE_FP32_ROUTER_GEMV=0` 可恢复原来的 GateLinear 路径。

## 2. 版本依赖与镜像

Python 3.12 镜像见[下载页](https://developer.metax-tech.com/softnova/docker?chip_name=MXC500&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=vllm-metax&frame_version=0.32.0&python_version=3.12)。下表列出源码构建使用的版本。

| 组件 | 版本 |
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

完整版本见[依赖清单](https://github.com/MetaX-MACA/vLLM-metax/tree/releases/v0.32.0/requirements)，服务检查步骤见[部署指南](/getting_started/deployment/zh.md)。

## 3. 模型与量化更新

| 模型 | 本版改动 |
| --- | --- |
| GLM-5.3-Flash | 当 `indexer_kv_dtype=auto` 时，DSA 索引器在支持 FP8 的平台上选用 FP8，其他平台选用 INT8。显式设置优先。 |
| Qwen3.8-Flash-Next | 更新稀疏索引选择和预填充与解码分离路径。符合条件的 MoE 权重可加载 MXFP4 路由专家，线性层仍使用 FP8。 |
| MiniMax-M3 | 接入文本与视觉语言模型。MXFP4 路由专家要求使用 BF16 激活，分片后的专家维度须为 32 的倍数。该路径不支持专家偏置和 LoRA。 |
| DeepSeek-V4.1 | 更新稀疏注意力，保留 W4A8 本地专家过滤和流水线 token 传递。 |

## 4. 从 v0.30.0 升级

1. 源码构建使用 Python 3.11 或 3.12。插件检出 `releases/v0.32.0`，vLLM 检出标签 `v0.32.0`，按[安装指南](/getting_started/installation/zh.md)构建。
2. 将 mcoplib 从 0.4.15 升级到上表的 0.4.16 构建，并使用匹配的 PyTorch 和 MACA 库重新编译本地扩展。
3. 将自定义导入路径从 `patch/performance` 更新为 `patch/enhancement/performance`。源端打包仍需显式设置 `VLLM_METAX_SOURCE_PACKED_MOE=1`，同时启用 masked INT8 MoE 并使用兼容的 DeepEP 配置。

## 5. 已知问题

本次选取了 495 项回归测试，476 项通过，19 项失败。

- **FlashAttention（15 项失败）。** 涉及头维度、后端选择和分页大小。请避免用 QK/V 头维度 `128/192` 或 `192/112` 直接调用 FA2 分页接口。通用选择器接受这两组维度，但 BF16 结果与 FP32 参考值有偏差。头维度不同时，请使用专用 DiffKV 后端的 `192/128` 组合。该后端会拒绝上述两组异常输入。通用校验还会接受大小为零的块，缓存接口也可能将每页 6 个 token 的输入直接传给内核。
- **MRV2 预热（4 项失败）。** 工作进程在计算图捕获后只同步一次。这些测试仍按捕获后执行第二次预热及其失败处理的旧行为断言。

- **DeepSeek-V4.1。** v0.30.0 测试中，流式输出一致性以及未启用 DeepEP 的 DP16/EP16 配置下的输出一致性尚未解决。请在 v0.32.0 上按目标部署配置复测。DeepSeek-V4 的张量并行大小必须整除权重的 `o_groups`。
- **量化专家。** v0.30.0 的源端打包测试仅覆盖部分算子。整模型精度、分离部署的 KV 传输和吞吐量仍需在目标拓扑验证。部署 MiniMax-M3 MXFP4 前，请使用目标权重复测。

## 6. 相关文档

- [快速开始与版本对应表](/getting_started/quickstart/zh.md#releases)
- [安装指南](/getting_started/installation/zh.md)
- [支持模型](/models/supported_models.md)
- [补丁管理](/developing/patches/README.md)
