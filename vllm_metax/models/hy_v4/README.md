# HY V4 (hy_v4 / hy_v4_vl) on MetaX

MetaX implementation of the HY4 text model and the HY4 VL checkpoint. The
port follows the Tencent `vLLM-hy-v4-day0` reference implementation for
vLLM 0.30 and reuses the MetaX primitives that back DeepSeek-V4/V4.1.

## What is supported

- `HYV4ForCausalLM` (`model_type: hy_v4`): MLA + DSA sparse indexer, iHC
  (hc_mult residual channels), gated MLA, per-head learnable sink and
  sigmoid-routed MoE with clamped SwiGLU.
- `HYV4VLForConditionalGeneration` (`model_type: hy_v4_vl`): the same text
  backbone plus the 40-layer ViT tower and `rmsnorm_mlp_adapter` projector;
  image prompts, M-RoPE positions and per-row newline tokens.
- Configs `hy_v4`, `hy_v4_vl` and `hy_v4_vl_vision` are registered at plugin
  load, so checkpoints load without `--trust-remote-code`.

## Differences vs. the NVIDIA implementation

| area | NVIDIA / reference | MetaX |
| --- | --- | --- |
| sparse MLA backend | FLASHMLA_SPARSE + sink subclass | `MacaFlashMLASparseBackend` + `metax/flashmla_sparse.py` sink subclass (kernels take `attn_sink`) |
| sparse indexer cache | fp8 (uint8) always | bf16 by default; fp8 only with `VLLM_METAX_SUPPORTS_FP8=1` and `--attention-config '{"indexer_kv_dtype":"fp8"}'` |
| iHC | HPC/Triton fused kernels | eager implementation (numerically equivalent); TileLang fusion is a TODO |
| sparse indexer op | `SparseAttnIndexer` | resolves to `MacaSparseAttnIndexer` through the OOT registration |
| MoE | FusedMoE + HPC gates | `FusedMoEFactory` + `MacaGateLinear` |

## Launch

Text (FP4 checkpoint, 8× C600):

```bash
export VLLM_METAX_SUPPORTS_FP8=1
vllm serve /path/to/Hy4-FP4-testing \
  --served-model-name hy4 \
  --trust-remote-code \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 8192 --max-num-seqs 8 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.92 \
  --port 8000
```

Notes:

- Without `VLLM_METAX_SUPPORTS_FP8=1`, `ModelConfig` rejects the FP8
  quantization config ("fp8 quantization is currently not supported in maca").
- The FP4 checkpoint is ~424GB, i.e. ~53GB per GPU on TP8; keep
  `--max-num-batched-tokens` and `--max-model-len` small enough for the KV
  cache to fit.
- BF16 checkpoints (~1.5TB) need a multi-node allocation (>=24×64GB).

## Known limitations (day-0)

- MTP / DFlash speculative decoding is not wired up; `model.mtp_layers.*`
  weights are dropped at load time.
- The vision tower follows the reference port with `use_2d_rope=False`
  (the config class default); the checkpoint's `rope_2d_*` fields are unused.
  Validate image numerics before enabling 2D RoPE.
- Only image input is implemented (no video).
