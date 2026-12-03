# Wave64 eager Gemma RMSNorm

Set `VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64=1` to opt in. The default remains
unchanged. This route applies to eager Gemma RMSNorm on a MetaX C500 for
contiguous, 8-byte-aligned BF16 tensors with hidden size 5120, 1024–4096
rows and epsilon `1e-6`. It supports both the plain and residual-add forms.
Other shapes, devices, configured IR providers, batch-invariant mode, compiled
execution and graph capture use the original implementation.

One wave handles a row, with BF16x4 memory accesses and explicit FP32
rounding to keep the native reduction order. The kernel writes the
normalized BF16 result and, when present, the BF16 residual output. It
does not change weights, KV caches, or projection kernels.

The operator is built as a small MACA-only stable-ABI extension, independent
of the mcoplib selection. When the extension is absent the original path is
used. To check on a C500 from a build containing the extension:

```sh
pytest -q tests/kernels/core/test_gemma_rmsnorm_wave64.py
```
