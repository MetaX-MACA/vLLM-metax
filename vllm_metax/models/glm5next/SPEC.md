# GLM-5 Next MetaX specification

## 1. Identity and scope

- Registered architectures: `Glm5NextForCausalLM`,
  `Glm5NextForConditionalGeneration`, and `Glm5NextMTPModel`.
- Target vLLM `v0.34.0`,
  `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; prior vLLM `v0.33.0` (
  `4ba787ec9959e566d3b587a796dff07673324da5`).
- Scope includes the text backbone, vision tower/processor, KDA hybrid
  attention, K-pool sparse indexer, MTP, and mHC.

## 2. Difference matrix

| Contract | Upstream CUDA | MACA C500 | Local implementation |
| --- | --- | --- | --- |
| K-pool index cache | `common/attention.py::Indexer` configures CUDA quantized rows | Resolve INT8 as the MACA default and permit BF16 or device-supported FP8. Bind the matching cache backend and tail writers | `common/attention.py::Indexer`, `Glm5NextIndexerCache`, `Glm5NextTailCache`, `metax/kpool_int8.py`, `metax/kpool_bf16.py` |
| Sparse selection | `nvidia/sparse_indexer.py::sparse_attn_indexer_kpool` allocates CUDA workspaces and logits | Size workspaces by dtype and dispatch the matching MetaX MLA metadata, cache gather and logits paths | `common/sparse_indexer.py::_gather_workspace_shapes`, `metax/sparse_indexer.py::sparse_attn_indexer_kpool`, `MacaSparseAttnIndexerKpool.forward_oot` |
| Projection quantization and scales | `common/attention.py::Glm5NextMLAAttention` and `common/model.py::_try_load_fp8_attn_proj` handle FP8 projections with special loading | Enable static symmetric channelwise INT8 weights and dynamic symmetric tokenwise INT8 activations for W8A8. Pass INT8 destination weights and their scales to the regular quantized loader | `common/attention.py::_is_dynamic_channelwise_int8_w8a8`, `common/model.py::_try_load_fp8_attn_proj` |
| Prefill and decode logits | `nvidia/sparse_indexer.py` chooses CUDA logits variants | Unwrap unscaled prefill query tuples, reject scaled MXFP4 tuples on this backend, and round requested BF16 logits before passing FP32 to MetaX top-k | `metax/utils.py::_mqa_logits_by_dtype`, `_paged_mqa_logits_by_dtype` |
| KDA | `common/kda.py` selects vendor recurrent and prefill kernels | Import local NVIDIA-derived KDA and use guarded MACA Triton prefill | `common/kda.py::Glm5NextLinearAttention`, `metax/ops/third_party/kda/` |
| mHC | `common/model.py::Glm5NextDecoderLayer` selects CUDA fused paths | Resolve mHC via the local TileLang kernels and use the MetaX DeepGEMM capability check | `common/model.py::Glm5NextDecoderLayer.__init__` |

The target top-k width contract remains `round_up(index_topk + index_kpool -
1, 128)`. The incomplete trailing pool is mandatory.

Trace dtype from query rotation through compression, cache writes, gathers and
top-k together. Drop the local loader and logits adjustments when the target
handles the same INT8 destinations, unscaled tuples and score rounding.

## 3. Local model dependencies

- The complete target `vllm/models/glm5next/` tree is mirrored locally. The
  upstream AMD implementation is removed and the complete `nvidia/` tree is
  renamed to local `metax/`.
- `common/` retains the full non-vendor model, attention, KDA, multimodal, MTP
  and sparse-indexer implementation. The NVIDIA-derived K-pool/KDA and model
  implementation is under local `metax/`.
- The model uses local GLM4.1V vision and local DeepSeek MoE/draft helpers.
  `common/attention.py` uses the local DeepSeek fused QKV-A projection and the
  shared MetaX MLA backends. `common/mtp.py` uses the local DeepSeek MTP shared
  head and MoE implementation. `common/multimodal.py` uses the local GLM4.1V
  processor and vision selection helpers.

## 4. Weights and compute

- The W8A8 checkpoint path uses compressed-tensors static channelwise weights
  and dynamic tokenwise activations.
- Preserve fused routing, shared experts, KDA convolution/state mappings,
  multimodal projection, checkpoint names, and post-load repacking.
- Use BF16/INT8 on C500. An FP8/FP4 branch requires a matching kernel
  and support for its cache and activation formats.

## 5. Attention and indexer cache

- Sparse K-pool pages store all 128-byte INT8 quantized rows first and one
  FP32 scale per row after the value region. Rows are their pool slots in
  stored-state units.
- A pool is `index_kpool` consecutive token keys. The INT8 path applies
  Hadamard-128 rotation, materializes BF16, then uses symmetric INT8
  round-half-away-from-zero.
- The BF16 query path applies the same normalized Hadamard-128 basis as the
  pooled keys without an attached scale. Dtype checks for real BF16 and INT8
  caches run after profiling has allocated typed workspaces, because profiling
  initially sees a BF16 placeholder.
- The incomplete tail is stored in a BF16 cache
  `[num_blocks, 2, ring_size, 128]`, with keys and gate scores in separate
  planes. The ring holds at least one pool plus the speculative tokens,
  rounded up to a power-of-two number of pools. A token's tail slot is
  `block * ring_size + pos % ring_size`. Pool completion still uses
  `pos % index_kpool`. Main KV pages use the allocator's block stride.
- For the GLM-5.3 sample the top-k buffer width is `round_up(2048 + 4 - 1,
  128) == 2176`; entries are `int32`. Decode retains `kpool-1` tail columns
  after the logical top-k history.
- Compressed block tables, physical slot IDs and cache positions use stored
  pool units while main KV uses token units; expansion happens only at the
  documented attention boundary.
- MACA kernel pages hold 64 stored states. With kpool 4 the indexer advertises
  256 token positions per kernel page so hybrid KV block alignment selects
  pages that match the native INT8 paged MQA kernel.
- The flat BF16 sparse MLA prefill kernel can load KV row zero for masked
  indices. The paged-cache path clears that reserved row before the call to
  prevent masked loads from introducing NaNs into attention outputs.

## 6. Other execution contracts

- Preserve KDA recurrent state, mHC post/pre fusion, multimodal tower
  projection, shared-expert routing, and MTP iteration behavior.
- At a pipeline boundary, finish the last layer's deferred mHC post operation
  and send the resulting `[tokens, hc_mult, hidden_size]` residual stream. The
  receiver starts with standalone mHC pre. Non-mHC models and boundaries
  before layer zero or after the final contraction send `[tokens, hidden_size]`.
  Gather any sequence-parallel shards before PP transport so the next stage
  can shard the complete token axis again.
- MTP uses the same sparse top-k buffer contract and cache-position units.
- Sequence/context-parallel exchange reserves transient rows before top-k
  exchange and uses `cache_interleave_size / index_kpool` for pool units.

## 7. MACA porting recipe

Port the target KDA merged QKV convolution and parameter shard loader
together. Keep the MACA Triton prefill path and its L2 normalization warmup.
Use the local GLM 4.1V vision helpers and the local attention selector. For
pre-sampled video, use the supplied frame indices for timestamps.

Allocate the tail ring from the pool size and speculative width. Pass the same
ring size to the BF16 and INT8 writers. Use logical position modulo ring size
for physical history lookup and modulo pool size for compression. In graph
decode put padded tokens in a disposable request row. In ShardQ prefill gather
Q, scales, weights and positions with the same token indices.

Reuse loaded INT8 weights and preserve their checkpoint scales. Build/refill
the FP32 head-gate derived tensor after loading before the indexer consumes
it. Keep MTP registration and expert-prefix selection aligned with the parent.
Use the regular MACA W8A8 experts on C500. The upstream MegaMoE branch requires
a compatible backend, EP, TP=1 and its own block-scale loader.
