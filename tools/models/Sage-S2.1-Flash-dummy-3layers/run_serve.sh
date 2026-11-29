#!/usr/bin/env bash
set -euo pipefail

model_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_RUST_FRONTEND=0

exec vllm serve "$model_dir" \
  --host 127.0.0.1 --port 8000 \
  -tp 4 -pp 2 \
  --load-format dummy --trust-remote-code --tokenizer-mode hf \
  --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image":1,"video":1}' \
  "$@"

# vllm bench serve --backend vllm --model /workspace/vLLM-metax/tools/models/Sage-S2.1-Flash-dummy-3layers \
#     --dataset-name random --num-prompts 2