# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: transformers v5 removed ``bytes_to_unicode`` from
#       ``transformers.models.gpt2.tokenization_gpt2`` (HF #40936).
#       Moonshot Moonlight-16B-A3B (and other GPT-2-style remote
#       tokenizers, e.g. Kimi-Linear) still import it from the old
#       location via trust_remote_code. Re-inject the symbol so these
#       custom tokenizers can be loaded.
#
# Affected versions: Transformers >= 5.0; reviewed with 5.19.0 on 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: Affected remote tokenizer repositories stop importing bytes_to_unicode from
#     the removed Transformers GPT-2 module path.
# -----------------------------------------------------------------------------

from functools import lru_cache

from transformers.models.gpt2 import tokenization_gpt2

from vllm_metax.patch import patch


@lru_cache
def _bytes_to_unicode():
    """GPT-2 byte-to-unicode mapping.
    Identical to the original helper shipped in transformers v4
    ``transformers.models.gpt2.tokenization_gpt2``.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=False)}


# Preserve the native helper when running a Transformers version that has it.
if not hasattr(tokenization_gpt2, "bytes_to_unicode"):
    patch(
        "transformers.models.gpt2.tokenization_gpt2",
        "bytes_to_unicode",
        allow_missing=True,
    )(_bytes_to_unicode)
