# CosyVoice2 MACA adaptation recipe

## 1. Identity and scope

- Registered architecture: `CosyVoice2ForCausalLM`.
- Target vLLM `v0.34.0`, `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`;
  prior vLLM `v0.33.0`, `4ba787ec9959e566d3b587a796dff07673324da5`.
- The target provides `vllm/model_executor/models/qwen2.py::Qwen2Model`.
  The speech-token wrapper and its registration are supplied by MetaX.

## 2. Difference matrix

| Contract | Upstream Qwen2 baseline | Local implementation and reason |
| --- | --- | --- |
| Backbone and config | `Qwen2Model` provides the decoder and HF weight mapper | [CosyVoice2ForCausalLM](cosyvoice2.py) reads `hf_config.get_text_config()` and instantiates the [local Qwen2 decoder](qwen2.py) with the `model` prefix. Keep the packed QKV and gate/up mappings and the checkpoint prefixes. |
| Speech-token head | Qwen2's causal LM uses its text output contract | CosyVoice2 defaults `use_bias` to true and rejects tied embeddings with a biased head. The last PP rank owns the tied embedding or an untied `ParallelLMHead`; earlier ranks receive `PPMissingLayer`. |
| Logits and weights | Shared logits processor and loader conventions | `compute_logits` passes the head bias to `LogitsProcessor`. `load_weights` skips `lm_head.` only for tied embeddings so untied checkpoints load their own head. |

## 3. Local model dependencies

- The wrapper delegates embeddings, forward and intermediate tensors to the local
  Qwen2 decoder. Keep the shared framework LM head, logits processor, loader and PP
  APIs, and pass the configured quantization method through to the backbone and head.

## 4. Weights and compute

- Preserve checkpoint names, the head bias and the untied head's own weights.
  Exercise the speech-token path with the selected MACA backend and checkpoint dtype.

## 5. Attention and cache

- Attention and cache layout follow the local Qwen2 decoder and checkpoint. The
  speech-token head adds no attention state.

## 6. Other execution contracts

- The entry accepts token IDs or input embeddings and exposes decoder states and
  speech-token logits. Audio preprocessing and waveform synthesis are outside it.

## 7. MACA porting recipe

Use the target Qwen2 decoder as the baseline for `qwen2.py` and adapt attention at
its MACA backend. Keep the local wrapper's speech vocabulary, PP handoff, and
decoder-to-head path. If upstream adds a CosyVoice2 model, compare its checkpoint,
head and logits contracts before switching the wrapper baseline.

When checking the head path, cover untied biased and tied unbiased checkpoints, PP
head ownership and the speech-token logits produced by each form.
