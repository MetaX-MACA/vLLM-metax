# MiniMax M3 MXFP4 routed experts

The MiniMax M3 text and vision-language architectures accept FP8 checkpoints
whose text configuration declares `expert_dtype: "fp4"`. Linear layers and
shared experts continue to use the checkpoint's FP8 configuration. Routed
experts use W4A16 with group-32 MXFP4 weights and BF16 activations. Omit
`expert_dtype` or set it to `"fp8"` for the FP8 expert path.

Use `--dtype bfloat16` and leave `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` enabled.
Expert dimensions after tensor parallel sharding must be divisible by 32.
This expert format requires non-interleaved SwiGLU-OAI and does not support
expert bias or LoRA.

The vLLM 0.32.0 MiniMax model loader passes gate (`w1`), up (`w3`) and down
(`w2`) shards to the routed-expert loader. A local expert must have each
packed E2M1 weight and its exact E8M0 scale bytes before kernel preparation.
The local W4A16 backend transposes scales to its N-major layout and uses the
model's SwiGLU alpha, beta and clamp limit.

Live MXFP4 GEMM and full-checkpoint inference validation are pending.
