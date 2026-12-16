# vLLM-MetaX {{plugin_tag}} 发布说明

[English](/release/{{version}}/en.md){ .md-button }

发布日期：{{month_year_zh}}

[{{plugin_tag}} 插件分支]({{branch_url}}) 配套使用 [vLLM {{vllm_tag}}](https://github.com/vllm-project/vllm/tree/{{vllm_tag}})。以下变化以 {{previous_tag}} 为基准。

## 1. 主要更新

- **{{area_zh}}。** {{change_zh}}

## 2. 版本依赖与镜像

{{image_label}} 镜像见[下载页]({{image_url}})。下表列出源码构建使用的版本。

| 组件 | 版本 |
| --- | --- |
| vLLM | `{{vllm_version}}` |
| PyTorch | `{{torch_build}}` |
| {{component}} | `{{source_pin}}` |

完整依赖见[依赖清单]({{branch_url}}/requirements)，服务检查步骤见[部署指南]({{deployment_zh}})。

## 3. 模型与量化更新

| 模型 | 更新 |
| --- | --- |
| {{model}} | {{model_change_zh}} |

## 4. 从 {{previous_tag}} 升级

1. {{upgrade_step_zh}}

## 5. 相关文档

- [快速开始与版本对应表]({{quickstart_zh}})
- [安装指南]({{installation_zh}})
- [支持模型]({{models_path}})
- [补丁管理]({{patches_path}})
