# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Register the JoyAI architecture converter because upstream does not recognize
#     joyai_llm_flash as an MLA model.
#
# Affected versions: vLLM 0.33.0
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#     (4ba787ec9959e566d3b587a796dff07673324da5).
#
# Remove at: Upstream registers joyai_llm_flash as an MLA architecture.
# -----------------------------------------------------------------------------

from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
    MODEL_ARCH_CONFIG_CONVERTORS,
)


# Just for JoyAI LLM Flash model, which is a modified version of DeepSeek V3 model.
class JoyAIModelArchConfigConvertor(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self) -> bool:
        if not hasattr(self.hf_text_config, "model_type"):
            return False
        elif self.hf_text_config.model_type in (
            # /------------------------ metax modified ------------------------\ #
            "joyai_llm_flash",
            # \----------------------------------------------------------------/ #
        ):
            # check is deepseek_v4 model
            if hasattr(self.hf_text_config, "compress_ratios"):
                return getattr(self.hf_text_config, "head_dim", None) is not None
            else:
                return getattr(self.hf_text_config, "kv_lora_rank", None) is not None

        return False


MODEL_ARCH_CONFIG_CONVERTORS["joyai_llm_flash"] = JoyAIModelArchConfigConvertor
