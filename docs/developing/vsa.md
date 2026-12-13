# Block-sparse video self-attention

This optional BF16 forward operator targets complete 64- or 128-token blocks on
C550. It requires a source build with `USE_PRECOMPILED_KERNEL=0` at build
time and runtime. The default attention backend and the precompiled provider
are unchanged.

## Inputs and outputs

`vllm_metax.vsa.vsa_forward` takes contiguous BF16 Q, K and V in
`[H, N, 128]` or `[B, H, N, 128]` layout. All inputs must share one GPU.
Supply one int32 count and a list of distinct, zero-based int32 KV block IDs
per head and query block. The last dimension of the index tensor is its row
capacity. Only the first count entries are active. The caller chooses the
mask, including any dense prefix. There is no implicit causal mask.

The result is a BF16 tensor matching Q and an FP32 natural-log LSE without
the head dimension. An empty row produces zero output and negative infinity
LSE, including at zero scale. Route validation synchronizes the device.
Use `check=False` only for valid tables such as indices generated directly
from a boolean mask. Reuse output buffers via `out=(output, lse)` with
independent storage. No backward pass is provided.

```python
import torch
from vllm_metax.vsa import vsa_forward

block = 64
q, k, v = torch.randn(3, 2, 512, 128, dtype=torch.bfloat16, device="cuda").contiguous()
rows = q.shape[-2] // block
ids = torch.arange(rows, dtype=torch.int32, device=q.device).expand(2, rows, rows).contiguous()
counts = torch.full((2, rows), 2, device=q.device, dtype=torch.int32)
counts[:, 0] = rows
output, lse = vsa_forward(q, k, v, ids, counts, block)
```

## Scheduling and measurement

A small grid executes one query tile per thread block. Larger grids use a
device-built queue with four length buckets. The kernel splits long KV
lists on 64-token boundaries when the work list and scratch space allow.
An FP32 reduction combines the partial softmax states in split order.
Scratch tensors belong to the current stream and are allocated per call.
The partial-state allocation is capped at 524,288 query rows, or 260 MiB
for the numerator and two statistics. The queue uses additional memory.

```bash
export USE_PRECOMPILED_KERNEL=0
python -m pytest -q tests/kernels/attention/test_vsa.py
python benchmarks/kernels/benchmark_vsa.py --lengths 8192 16384 32768
```

The benchmark compares identical token masks at both granularities. It uses
eight heads, a 256-token fully connected prefix and video rows retaining
6.25%, 12.5%, 25% or 50% of keys. It checks all outputs against a masked
FP32 reference. Device timings include scheduling, attention and reduction
with outputs preallocated. They exclude route generation and validation.
Effective FLOPs count only the selected QK and PV products, four times the
head dimension times the selected token pairs. Results are written to
`vsa-results.json`.
