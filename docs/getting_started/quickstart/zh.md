# 快速开始

[English](/getting_started/quickstart/en.md){ .md-button }

目前推荐使用 ***docker*** 方式启动 ***vLLM-MetaX***。

- 如果使用 docker 部署，请参考 [部署指南](../deployment/zh.md) 完成从拉取镜像、启动容器到验证服务的完整步骤。
- 如果要构建最新版的 vllm-metax，请参考[从源码构建](../installation/zh.md#build-from-source)。
- 如果要安装 vllm-metax 的发布 wheel，请参考[使用发布 Wheel 安装](../installation/zh.md#install-the-release-wheel)。

!!! note
    v0.11.2 之后，vllm-metax 将 `_C` 和 `_moe_C` 内核迁移到了独立包 `mcoplib`。

    **mcoplib** 已在 [MetaX-mcoplib](https://github.com/MetaX-MACA/mcoplib) 开源，并维护自己的发布周期。使用 vLLM-MetaX 时，请始终安装对应版本的 mcoplib。

    仓库中仍保留 *csrc* 目录以方便开发，但代码不保证与 mcoplib 同步。其性能乃至正确性都可能与 mcoplib 存在差异。

    ***生产环境请始终使用 mcoplib。***

## 版本映射 {#releases}

*以下是已发布插件、mcoplib 与 maca 的版本对应关系*：

--8<-- "docs/getting_started/quickstart/releases.inc.md:zh-header"
--8<-- "docs/getting_started/quickstart/releases.inc.md:rows"

!!! warning "使用警告"
    **上述 docker 镜像已开箱即用（out of box）。**

    所有 vllm 测试均基于对应的 maca 版本。为 vllm 使用不匹配的 maca 版本可能导致意外 bug 或错误，无法保证可靠性。
