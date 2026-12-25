# 部署与验证指南

[English](/getting_started/deployment/en.md){ .md-button }

本文介绍各版本通用的部署操作。版本依赖和已知问题见对应发布说明。

## 1. 获取镜像

先从 [版本映射表](/getting_started/quickstart/zh.md#releases) 选择版本，再前往 [MetaX 开发者社区](https://developer.metax-tech.com/softnova/docker?chip_name=MXC500&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=vllm-metax)，按页面提供的命令登录并拉取镜像。

## 2. 启动容器

以下以 v0.28.0 为例。请替换为已拉取的镜像，并将宿主机模型目录挂载到 `/model_weights`。

```bash
docker run -it --net=host --uts=host --ipc=host \
    --privileged=true --group-add video \
    --shm-size 100gb --ulimit memlock=-1 \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    --device=/dev/dri --device=/dev/mxcd \
    -v /model_weights:/model_weights \
    --name vllm_metax_test \
    cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py310-ubuntu22.04-amd64 \
    /bin/bash
```

## 3. 检查环境

进入容器后，检查 GPU 状态、P2P 拓扑和 PyTorch 可用性：

```bash
mx-smi
mx-smi topo -m
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
```

`torch.cuda.is_available()` 应返回 `True`。拓扑中的 `MX` 表示 MetaXLink，`SYS` 表示跨 PCIe / NUMA 的连接。

## 4. 启动推理服务 {#4-start-the-inference-service}

以 Qwen3-8B 单卡推理为例，按实际情况调整模型路径、并行度和端口：

```bash
vllm serve /model_weights/Qwen/Qwen3-8B \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 --port 8000
```

## 5. 发送请求

服务启动后，在另一个终端发送请求：

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3-8B",
        "prompt": "Hello, my name is",
        "max_tokens": 32
    }'
```

## 6. MACA 环境配置

预构建镜像已配置基础环境。从源码构建或使用自定义环境时，可按安装路径设置：

- `MACA_PATH`：MACA SDK 安装目录。
- `CUCC_PATH`：cu-bridge 工具目录。
- `CUDA_PATH`：cu-bridge 提供的 CUDA 兼容目录。
- `CUCC_CMAKE_ENTRY`：cu-bridge CMake 构建入口。
- `USE_PRECOMPILED_KERNEL`：`1` 使用配套 mcoplib；`0` 使用本地 csrc，需在构建和运行时保持一致。
- `PATH` / `LD_LIBRARY_PATH`：工具和动态库搜索路径。

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH="${MACA_PATH}/tools/cu-bridge"
export CUDA_PATH="${HOME}/cu-bridge/CUDA_DIR"
export CUCC_CMAKE_ENTRY=2
export USE_PRECOMPILED_KERNEL=1

export PATH="${MACA_PATH}/mxgpu_llvm/bin:${MACA_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${MACA_PATH}/lib:${MACA_PATH}/ompi/lib:${MACA_PATH}/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

### 可选的内部 DP 负载均衡

`VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB` 默认为 `0`（关闭）。在启动服务前设置为
`1`，可在单个 API frontend 向多个 DP 引擎分发请求时，使用各引擎精确的 in-flight
请求数作为基础负载分数。仅精确值 `1` 启用。KV-cache 等待队列惩罚仍然生效；显式 DP
rank、pooling 亲和性和流式会话亲和性保持不变。多个 frontend 或关闭开关时沿用上游评分。

## 7. 多进程与多节点配置

### 7.1. 多进程共享 GPU

多个进程需要共享同一块 GPU 的硬件队列时，请在各自启动服务的终端中先设置以下变量。
[运行时 3.8.0 的表 4.2](https://developer.metax-tech.com/api/client/document/preview/%E7%BC%96%E7%A8%8B%E5%8F%82%E8%80%83/%E8%BF%90%E8%A1%8C%E6%97%B6API%E7%BC%96%E7%A8%8B%E6%8C%87%E5%8D%97/MXC500/3.8.0/split_files/%E7%BC%96%E8%AF%91%E5%92%8C%E8%B0%83%E8%AF%95.html#yjwrqerouotc1) 引入了 `MACA_EXT_MPS_MODE`，并将
`MACA_MPS_MODE` 标记为废弃。更早的运行时请使用 `MACA_MPS_MODE=1`。

```bash
export MACA_EXT_MPS_MODE=1
```

使用 Docker 时，在第 2 节的 `docker run` 命令中，将 `-e MACA_EXT_MPS_MODE=1`
加在镜像名前。通过 [`docker exec`](https://docs.docker.com/reference/cli/docker/container/exec/#env) 新建的进程继承容器创建时的环境，
不会继承其他终端中执行的 `export`。对于已有容器，可在宿主机执行以下命令，
为新终端设置该变量。

```bash
docker exec -it -e MACA_EXT_MPS_MODE=1 vllm_metax_test bash
```

在启动服务的终端中执行 `printenv MACA_EXT_MPS_MODE`，预期输出为 `1`。
这只能确认环境变量的值。如果宿主机内核未启用 `CONFIG_DRM_SCHED`，
即使请求共享模式，驱动仍会使用独占队列。

### 7.2. 多节点部署

vLLM 的 tensor / pipeline / expert parallel 跨节点运行时，建议设置以下环境变量：

- `MCCL_SOCKET_IFNAME`：用于 MCCL 通信的网络接口。
- `GLOO_SOCKET_IFNAME`：用于 GLOO 通信的网络接口。
- `MCCL_IB_HCA`：指定使用的 InfiniBand 设备。

先检查本机网卡和 IB 拓扑：

```bash
ifconfig
mx-smi topo -n
```

再在各节点启动服务的终端中配置，设备名按本机实际情况修改：

```bash
export MCCL_SOCKET_IFNAME=ens20f0np0
export GLOO_SOCKET_IFNAME=ens20f0np0
export MCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3
```

## 8. 从源码构建

检出对应的 `releases/v<版本号>` 分支，以下以 v0.28.0 为例：

```bash
git clone --branch releases/v0.28.0 https://github.com/MetaX-MACA/vLLM-metax.git
cd vLLM-metax
```

按 [MACA 安装指南](/getting_started/installation/zh.md) 完成插件安装与 vLLM 的 `VLLM_TARGET_DEVICE=empty` 构建，依赖使用所选发布分支中的版本。

## 9. 相关文档

- [版本映射](/getting_started/quickstart/zh.md#releases)
- [支持模型](/models/supported_models.md)
- [msprobe 精度调测](/developing/msprobe/msprobe_guide.md)
- [Patch 管理](/developing/patches/README.md)
