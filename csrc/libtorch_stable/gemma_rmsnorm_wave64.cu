// SPDX-License-Identifier: Apache-2.0

#include <common/maca_bfloat16.h>
#include <mc_runtime.h>

#include <cstdint>

namespace {

using Bf16 = maca_bfloat16;
constexpr int kWidth = 5120;
constexpr int kWave = 64;
constexpr int kRows = 4;
constexpr int kVector = 4;
constexpr float kEpsilon = 1e-6f;

struct alignas(8) Four {
  Bf16 v[kVector];
};

template <bool HasResidual>
__global__ void gemma_rmsnorm_kernel(const Four* input, const Four* residual,
                                     const Four* weight, Four* output,
                                     Four* residual_out, int rows) {
  int row = blockIdx.x * kRows + threadIdx.y;
  if (row >= rows) return;
  int start = row * (kWidth / kVector);
  int lane = threadIdx.x;
  float sum = 0.0f;
  // NOTE(metax): Match the C500 native reduction order and FP32 rounding.
  for (int j = lane; j < kWidth / kVector; j += kWave) {
    Four a = input[start + j], b;
    if constexpr (HasResidual) b = residual[start + j];
#pragma unroll
    for (int k = 0; k < kVector; ++k) {
      float z = static_cast<float>(a.v[k]);
      if constexpr (HasResidual) z = __fadd_rn(z, static_cast<float>(b.v[k]));
      sum = __fadd_rn(sum, __fmul_rn(z, z));
    }
  }
#pragma unroll
  for (int delta = 1; delta < kWave; delta *= 2) {
    sum = __fadd_rn(sum, __shfl_down_sync(UINT64_MAX, sum, delta, kWave));
  }
  float mean = __fmul_rn(sum, 1.0f / kWidth);
  float rstd =
      rsqrtf(__fadd_rn(__shfl_sync(UINT64_MAX, mean, 0, kWave), kEpsilon));
  for (int j = lane; j < kWidth / kVector; j += kWave) {
    Four a = input[start + j], b, y, r;
    Four w = weight[j];
    if constexpr (HasResidual) b = residual[start + j];
#pragma unroll
    for (int k = 0; k < kVector; ++k) {
      float z = static_cast<float>(a.v[k]);
      if constexpr (HasResidual) {
        z = __fadd_rn(z, static_cast<float>(b.v[k]));
        r.v[k] = static_cast<Bf16>(z);
      }
      y.v[k] = static_cast<Bf16>(__fmul_rn(
          __fmul_rn(z, rstd), __fadd_rn(1.0f, static_cast<float>(w.v[k]))));
    }
    output[start + j] = y;
    if constexpr (HasResidual) residual_out[start + j] = r;
  }
}

}  // namespace

mcError_t launch_gemma_rmsnorm_wave64(const void* input, const void* weight,
                                      const void* residual, void* output,
                                      void* residual_out, int rows,
                                      mcStream_t stream) {
  const auto* x = static_cast<const Four*>(input);
  const auto* w = static_cast<const Four*>(weight);
  auto* y = static_cast<Four*>(output);
  dim3 grid((rows + kRows - 1) / kRows), block(kWave, kRows);
  if (residual) {
    gemma_rmsnorm_kernel<true>
        <<<grid, block, 0, stream>>>(x, static_cast<const Four*>(residual), w,
                                     y, static_cast<Four*>(residual_out), rows);
  } else {
    gemma_rmsnorm_kernel<false>
        <<<grid, block, 0, stream>>>(x, nullptr, w, y, nullptr, rows);
  }
  return mcGetLastError();
}
