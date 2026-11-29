# DeepSeek MTP

## 1. Identity and scope

- Registered architectures: `DeepSeekMTPModel`, `DeepseekV32MTPModel`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0` (
  `4ba787ec9959e566d3b587a796dff07673324da5`).
- Both plugin architectures resolve to [`deepseek_mtp.py::DeepSeekMTP`](deepseek_mtp.py).
  The original upstream entry uses `vllm/model_executor/models/deepseek_mtp.py`.
  Upstream V3.2 resolves through `vllm/models/deepseek_v32/__init__.py` to
  `nvidia/mtp.py::DeepseekV32MTP` on CUDA and the flat module on the generic path.
  The table describes adaptation of the flat implementation.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| Indexer WK load | Buffers FP8 weights and scales across `load_weights()` calls | Keep target buffering and use the local loader that also accepts INT8 WK, checks scale groups and writes the fused BF16 shard 0. | `DeepSeekMTP.load_weights` and [`_try_load_fp8_int8_indexer_wk`](deepseek_v2.py) |
| Draft decoder and cache | Upstream flat DeepSeek decoder and MoE types | Construct the local decoder and use the same local types for MoE discovery, MACA MLA/indexer dispatch and JoyAI dense routing. | `DeepSeekMultiTokenPredictorLayer`, `DeepSeekMTP.set_moe_parameters`, and [backbone recipe](deepseek_v2.SPEC.md) |

## 3. Local model dependencies

- Uses local `deepseek_v2.py` and shared public framework model interfaces.

## 4. Weights and compute

- FP8 or INT8 WK weight and scale may arrive in either order. The target's
  model-owned pending buffer must survive repeated `load_weights()` invocations.
- Preserve draft PP mappings, shared embeddings, norm/projection weights,
  fused projections, and post-load transforms.
- C500 executes BF16/INT8; FP8 storage handling does not claim FP8 arithmetic.

## 5. Attention and indexer cache

- Draft layers use the local decoder's MLA and sparse indexer cache contracts.
  A draft config with `index_topk` allocates an `int32` top-k buffer per layer
  sized by `max_num_batched_tokens` and `index_topk`.
- In `index_share_for_mtp_iteration`, step 0 computes indices and later steps can
  reuse them. `compact_topk_indices` gathers the selected slot rows to the front of
  each buffer. Preserve cache positions and the lifetime of committed entries
  across accepted and rejected draft steps.

## 6. Other execution contracts

- Preserve MTP pipeline boundaries, shared head/norm ownership, and draft
  layer indexing.
- The loader distinguishes missing required WK weights from
  optional runtime cache scales.

## 7. MACA porting recipe

Start with the target `deepseek_mtp.py` draft loader. Use local DeepSeek decoder
layers and use the target `get_fused_shared_expert_layers` helper with the actual
EPLB flag. Apply shared-expert fusion only to the designated draft layers.
Keep the checkpoint-to-draft mapping indexed from `num_hidden_layers` and the
local indexer WK fused projection handling. Return loaded parameter names to
the target loader for completeness checking. Preserve the parent DSA cache
geometry and hidden-state input when updating the draft entry. Review the
separate CUDA V3.2 draft's own decoder, fused embedding/normalization and token
selection when aligning that architecture's dispatch.
