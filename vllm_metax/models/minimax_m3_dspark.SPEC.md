# MiniMax M3 DSpark compatibility entry

## 1. Identity and scope

- Registered architecture: `DSparkMiniMaxDraftModel`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0`
  (`4ba787ec9959e566d3b587a796dff07673324da5`).
- The target registry resolves to `vllm/models/minimax_m3/common/dspark.py`.
  The plugin registry resolves through [`minimax_m3/__init__.py`](minimax_m3/__init__.py)
  to [`minimax_m3/metax/dspark.py`](minimax_m3/metax/dspark.py). The
  [flat module](minimax_m3_dspark.py) re-exports the class and helpers for
  legacy imports.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| Draft model construction | MiniMax DSpark in `common/dspark.py` using the Qwen3 draft lifecycle | Build the MiniMax draft at the target layer offset with the local DSpark/DFlash classes, the MiniMax dense `swigluoai` FFN, and Gemma RMS normalization. | `MiniMaxM3DSparkForCausalLM`, `MiniMaxM3DSparkDecoderLayer`, and `MiniMaxM3DSparkMLP` |
| Context KV | Shape- and capability-gated fused writer with portable fallback | Use each draft layer's registered QKV projection/quantization method. Normalize context K with that layer's Gemma `weight + 1` norm. | `MiniMaxM3DSparkModel._project_context_kv` and `_normalize_context_k` |
| Weights and scales | Maps MiniMax checkpoint aliases and rewrites its MXFP8 E8M0 scale names | Preserve the same prefix, layer nesting, and final norm mappings. For local draft formats, rewrite `weight_scale_inv` only for MXFP8 so compressed-tensors block-FP8 retains its expected scale name. | `rename_checkpoint_weights` and `MiniMaxM3DSparkForCausalLM.load_weights` |

## 3. Local model dependencies

- Delegates only to the local `vllm_metax.models.minimax_m3` package.
- `metax/dspark.py` builds MiniMax attention through local DFlash and derives
  its draft lifecycle from the local Qwen3 DSpark module. The
  [main MiniMax recipe](minimax_m3/SPEC.md) records backbone capability gates.
- [`minimax_m3_draft_config.py`](../patch/bugfix/minimax_m3_draft_config.py)
  still resolves the standalone draft path and constructs its own quantization
  config. [`draft_config_overrides.py`](../patch/bugfix/draft_config_overrides.py)
  preserves the draft architecture, extracts its text config, and defaults the
  query block to noncausal. The target speculative config already handles that
  architecture and text-config mapping. Reassess the overrides against the
  actual default and explicit checkpoint paths and draft quantization.

## 4. Weights and compute

- The standalone draft selects quantization from its own checkpoint.
  `map_draft_quant_config` remaps checkpoint/decoder prefixes and the regex
  exclusions for BF16 auxiliary heads before building its layers.
- Preserve the inherited sharing of target embeddings and LM head when the
  draft checkpoint omits either. Keep draft-to-target ID mapping scoped to
  pruned vocabularies.

## 5. Attention and cache

- The local draft decoder constructs `DFlashQwen3Attention` with the draft
  prefix, its cache configuration, sliding window and partial RoPE. Its
  context K/V uses the parent hidden states in the configured auxiliary
  order, with positions and slot mapping for the draft layers.
- Preserve which rows are valid through proposal and rejection. Use the
  normal draft cache path when the installed backend or layout cannot support
  the target fusion.

## 6. Other execution contracts

- Preserve DFlash masked query embeddings, the DSpark Markov head, and the
  optional confidence head. Keep the separate DSpark checkpoint and
  speculative width when selecting this draft.

## 7. MACA porting recipe

Resolve `DSparkMiniMaxDraftModel` to the local MiniMax M3 draft. Match the
target `common/dspark.py` aliases and context layout. Reassess its fused
context writer and cache insert against the installed MACA kernels and retain
the portable projection and Gemma K norm where needed. Apply the MiniMax M3
backend gate alongside the draft's own quantization and slot contracts.
