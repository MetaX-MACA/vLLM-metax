# MetaX sparse indexer K cache specification

## Configuration

- Read the indexer format from `vllm_config.attention_config.indexer_kv_dtype`.
  Resolve `auto` to `int8` with `resolve_indexer_kv_dtype("int8")` in the
  model's indexer. Omitting the setting also selects `auto`.
- Honor explicitly selected formats when the model and backend support them.
  For example, select BF16 with
  `--attention-config '{"indexer_kv_dtype":"bf16"}'`. Reject unsupported
  format, hardware or geometry combinations at initialization.
- Apply this policy when adapting an indexer. Migrate existing indexers with
  different defaults only alongside a verified producer and consumer path.

## Cache and kernel contract

- Track checkpoint weights, projection activations, indexer Q, indexer K
  cache and main attention KV cache dtypes independently.
- Resolve the format once. Use it consistently for Q preparation, K
  allocation and insertion, and prefill and decode scoring. The logical
  format is independent of the byte buffer dtype, which can be shared by
  INT8 and FP8.
- For the 128-wide DSA INT8 layout, each page stores all signed INT8 K
  values followed by one FP32 scale per token. Use the allocator's page
  stride and preserve slot mapping and padding semantics. Fold the
  per-token, per-head Q scale into the scorer's weights exactly once.
- Document the model's actual storage, scale, capability and dispatch
  contract in its model spec. Verify both prefill gather and paged decode
  against the writer, including multi-token decode and page strides where
  supported.

[DeepSeek DSA model spec](deepseek_v2.SPEC.md) ·
[GLM5Next K-pool model spec](glm5next/SPEC.md)
