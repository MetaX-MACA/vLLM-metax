# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

#
# -----------------------------------------------------------------------------
# Note: Normalize the FlexSmoothQuant QSA layer alias before config validation;
#     expose image_token_index as an alias of image_token_id for the native
#     MRV1 multimodal MTP loader. Do not change token IDs or event waits.
#
# Affected versions: vLLM 0.29.0 Qwen4Exp config with the MRV1 MTP loader.
#
# Remove at: Drop the image-token alias when the native MTP loader accepts
#     Qwen4Exp.image_token_id and BF16/W8A8 config and MTP regressions pass.
# -----------------------------------------------------------------------------

"""Normalize the FlexSmoothQuant QSA alias before Transformers validation."""

from vllm.models.qwen4_exp.config import (
    Qwen4ExpConfig as UpstreamQwen4ExpConfig,
    Qwen4ExpTextConfig as UpstreamQwen4ExpTextConfig,
)


class Qwen4ExpTextConfig(UpstreamQwen4ExpTextConfig):
    def __init__(self, *args, layer_types=None, **kwargs):
        if layer_types is not None:
            layer_types = [
                "full_attention" if kind == "qwen_sparse_attention" else kind
                for kind in layer_types
            ]
        super().__init__(*args, layer_types=layer_types, **kwargs)


class Qwen4ExpConfig(UpstreamQwen4ExpConfig):
    # MRV1's multimodal MTP loader uses this legacy spelling. Keep it an
    # alias, rather than a second token ID that can diverge from the model.
    attribute_map = {
        **UpstreamQwen4ExpConfig.attribute_map,
        "image_token_index": "image_token_id",
    }

    sub_configs = {
        **UpstreamQwen4ExpConfig.sub_configs,
        "text_config": Qwen4ExpTextConfig,
    }

    def __init__(self, *args, **kwargs):
        # Preserve the upstream nested-config constructor under Transformers 5.19.
        super().__init__(*args, **kwargs)
