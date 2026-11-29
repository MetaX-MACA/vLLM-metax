# Sage-S2.1-Flash 三层 BF16 dummy 模型

用于 vLLM-MetaX 的 `--load-format dummy` 功能冒烟。目录约 20 MiB，包含配置、tokenizer、processor、自定义 Python 代码和 chat template。GPU 启动会分配随机参数，产物无 checkpoint 权重和索引。

任务指定的源目录 `/external/ai/models/LLM/Shanghai_AI_Laboratory/Sage-S2.1-Flash` 在宿主机和 `vllm_sysithus` 容器中均不存在。本次用官方 ModelScope 配置和资产，复用了仓库中与 Sage 官方 SHA-256 完全一致的 `tokenizer.json`。逐文件 revision、字节数和 SHA-256 见 `source_assets_manifest.json`。[官方 ModelScope 仓库](https://modelscope.cn/models/Shanghai_AI_Laboratory/Sage-S2.1-Flash)

## 层映射

| 部分 | 原层 → 新层 | 保留结构 | GPU 测试输入 |
| --- | --- | --- | --- |
| 文本 | 0 → 0 | KDA + Dense、mHC 首层展开 | 文本 prefill 和多步 decode |
| 文本 | 3 → 1 | DSA/MLA + MoE、共享专家、kpool 和尾缓存 | 超过 2048 token 的 prefill 和至少 8 token decode |
| 文本 | 44 → 2 | KDA + MoE、mHC 末层收缩 | 文本 prefill 和多步 decode |
| 视觉 | 0 → 0 | patch embedding、图像/视频 block、merger | 112×112 RGB 图像和两帧视频，分别请求 |
| MTP | 45 → 3 | DSA + MoE、预测头和迭代索引复用配置 | 显式开启 MTP speculative decoding |

文本深度从 45 改为 3，Dense 前缀从 3 改为 1。同步切片 `layer_types`、`mlp_layer_types` 和 `indexer_types`，将 KDA 层号改为 `[0, 2]`、DSA 层号改为 `[1]`。视觉塔由 24 个同构 block 减为 1 个。保留 BF16、288 个路由专家、1 个共享专家、top-8、mHC、头和 LoRA 维度、索引 top-k 2048 和 kpool 4。裁剪省略重复层，输出仅供执行路径测试。

## 启动

在容器内，替换示例设备号为有足够余量的空闲 GPU。示例为 TP1、PP1、4096 上下文，可通过脚本末尾参数覆盖。Sage 的自定义 tokenizer 和 processor 通过 `--trust-remote-code` 从本目录离线加载。

```bash
cd /workspace/vLLM-metax
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 \
  bash tools/models/Sage-S2.1-Flash-dummy-3layers/run_serve.sh
```

```bash
curl --fail-with-body http://127.0.0.1:8046/health
curl --fail-with-body --max-time 120 http://127.0.0.1:8046/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sage-s21-dummy","prompt":"Hello","max_tokens":8,"temperature":0,"ignore_eos":true}'
```

MTP 需单独传入 `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`。对于包含乱序并行工具结果和媒体的请求，官方部署指南另有 vLLM renderer 补丁要求。本次构建沿用当前 renderer，且这类请求未验证。[Sage 官方部署指南](https://huggingface.co/internlm/Sage-S2.1-Flash/blob/main/deployment_guide.md)

## 验证与复现

`validation_cpu.json` 记录了通过的检查，包括裁剪字段与源资产 SHA-256、Transformers 和 vLLM 离线配置加载、Sage tokenizer 及 chat template 的控制标记处理、generation config、图像和视频 CPU 预处理，以及 MetaX target/base/MTP 惰性注册。Transformers 5.22.2 将 DSA 层类型归一化为 `indexed_attention`。运行环境为 Python 3.12.11、vLLM 0.34.0 和 vLLM-MetaX 0.34.0+g14d55e.d20261125。

隐藏 GPU 后全量加载 MetaX 插件会在 MCTLASS 设备初始化时崩溃。离线检查因此直接调用模型注册入口并验证注册映射。检查期间 8 张 GPU 均由现有作业占用，服务启动、生成、图像/视频 encoder、长输入稀疏选择和 MTP GPU 执行均未验证。

用 `source_assets_manifest.json` 中记录的原始文件复现，`--output` 指向尚不存在且父目录已存在的目录。

```bash
python tools/models/Sage-S2.1-Flash-dummy-3layers/trim_model.py \
  --source /path/to/official-assets --output /path/to/new-dummy-directory
```
