<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved. -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the vLLM project -->

# Step5 on vLLM 0.35

## Scope

- Registered architectures: `Step5ForCausalLM`, `Step5MTP`
- Target runtime: vLLM v0.35.0 on MACA

The plugin owns the text and draft paths. The multimodal wrapper can use
Step5 cache hooks without replacing its architecture registration.

## Difference matrix

| v0.35 responsibility | Local implementation and reason |
| --- | --- |
| Model and draft | `metax/model.py` and `metax/mtp.py` retain MetaX fused QKV/indexer loading, TP partitioning, PP ownership and draft layers. Use the target reload context to distinguish full loads from partial updates. |
| Sparse configuration | `common/config.py` accepts the Step5 checkpoint aliases and explicit overrides. The MetaX region scorer requires four query heads per provider. |
| Attention | `metax/sparse_attention.py` selects the MetaX FA backend and private DSA implementations. `dsa_sparse_gqa.py` and `step5_kernel/` implement the CSA, indexer, top-k, RoPE and FA calls instead of CUDA-only kernels. |
| Experts | Keep shared experts outside the routed factory. Use Step5 router bias, FP32 logits and optional EPLB. Check packed and separate expert shards, FP8 scales and replicated expert IDs. |
| Framework | Use upstream attention, model interfaces, loader utilities, process groups, scheduling and cache managers. Keep only model-specific differences in the plugin. |

## KV cache and P/D

The target allocator supplies logical `[blocks, heads, tokens, 2 * dim]` views.
LBNHC and BLNHC differ in physical pitch. Keep the stride between blocks.
Split K and V along the last dimension after transposing heads and tokens.
The optional block-plane path uses its own paired writer and reader. Reject
unsupported transfer combinations before a request can use them.

`metax/attention.py` owns the v0.35 layer-config adapter: each DSA
full-attention layer promotes its resolved `AttentionSpec` to
`Step5CSAOwnerSpec`. That owner spec makes the cache builder charge the
summary sidecar and bind the summary layer to the owner's page size; the
summary layer itself must not form a KV group.

Each DSA owner pays 256 FP8 bytes and one FP32 scale for each eight-token
region. Its summary follows the owner's physical page IDs. Budget per local
layer and expand manager blocks to kernel pages for reset and copy.

For local prefix hits on sparse checkpoints, the full attention manager
reserves at least one page for recomputation and uses whole-page hits.
For paged-tail producers with prefix caching, the plugin changes the v0.35
default `prefix_cache_retention_interval=0` to `None` to retain the sliding
window at that earlier boundary. Positive intervals are unsupported here.
Consumers and synthetic prefixes restore their own state at the negotiated
boundary. The request-slot raw tail has a separate lifetime. NIXL and Mooncake peers must
agree on the layer, page geometry, transfer topology and replay boundary.

## Configuration

Sparse execution follows the checkpoint unless overridden by `VLLM_STEP5_SPARSE`.
Use a checkpoint with a sparse configuration to enable DSA. The normal cache
layout is BLNHC. Set `VLLM_METAX_STEP5_BLNHC_TRIAL=0` to use LBNHC.
With prefix caching disabled, decode skips stable metadata sorting.
The experimental `VLLM_METAX_STEP5_DSA_BLOCK_KV_PLANES` mode requires this
trial and cannot transfer real KV. Configure P/D with the explicit
`vllm_metax.distributed.kv_transfer.step5_nixl.connector` or
`vllm_metax.distributed.kv_transfer.step5_mooncake.connector` module and
`Step5NixlConnector` or `Step5MooncakeConnector` respectively. Enable
`step5_dsa_paged_tail` for the request-state handoff. See `envs.py` for
the inherited tuning switches, diagnostic settings and defaults.

## Validation still required

Check actual registry selection, checkpoint shard coverage, native symbols,
FA2/BF16 and FA3/FP8, mixed prefill and decode, cache reuse and copy,
MTP acceptance and rejection, graph replay and real P/D transfers.
Compare real-weight accuracy and matched throughput separately. A synthetic
decode connector cannot validate a cross-host transfer.
