// SPDX-License-Identifier: Apache-2.0

#include <mc_runtime_api.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>

#include "../core/registration.h"

mcError_t launch_gemma_rmsnorm_wave64(const void* input, const void* weight,
                                      const void* residual, void* output,
                                      void* residual_out, int rows,
                                      mcStream_t stream);

namespace {

using Tensor = torch::stable::Tensor;
constexpr int kWidth = 5120;
constexpr int kWave = 64;
constexpr int kAlignment = 8;

bool fits_layout(const Tensor& t, int device) {
  return t.is_cuda() && t.get_device_index() == device &&
         t.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
         t.is_contiguous() &&
         reinterpret_cast<uintptr_t>(t.const_data_ptr()) % kAlignment == 0;
}

std::tuple<Tensor, std::optional<Tensor>> gemma_rmsnorm(
    const Tensor& input, const Tensor& weight,
    const std::optional<Tensor>& residual) {
  using torch::stable::empty_like;
  int device = input.get_device_index();
  STD_TORCH_CHECK(fits_layout(input, device) && input.dim() == 2 &&
                      input.size(1) == kWidth && input.size(0) >= 1024 &&
                      input.size(0) <= 4096,
                  "expected an aligned contiguous C500 BF16 input with shape "
                  "[1024:4096, 5120]");
  STD_TORCH_CHECK(fits_layout(weight, device) && weight.dim() == 1 &&
                      weight.size(0) == kWidth,
                  "invalid Gemma RMSNorm weight");
  STD_TORCH_CHECK(
      !residual ||
          (fits_layout(*residual, device) && residual->dim() == 2 &&
           residual->size(0) == input.size(0) && residual->size(1) == kWidth),
      "invalid Gemma RMSNorm residual");

  torch::stable::accelerator::DeviceGuard guard(device);
  thread_local int checked_device = -1;
  if (checked_device != device) {
    mcDeviceProp_t properties{};
    STD_TORCH_CHECK(mcGetDeviceProperties(&properties, device) == mcSuccess &&
                        properties.warpSize == kWave &&
                        std::strstr(properties.name, "C500") != nullptr,
                    "Gemma Wave64 RMSNorm requires a MetaX C500");
    checked_device = device;
  }
  void* current_stream = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_cuda_stream(device, &current_stream));
  auto stream = reinterpret_cast<mcStream_t>(current_stream);
  Tensor output = empty_like(input);
  std::optional<Tensor> residual_out;
  if (residual) residual_out.emplace(empty_like(input));
  auto status = launch_gemma_rmsnorm_wave64(
      input.const_data_ptr(), weight.const_data_ptr(),
      residual ? residual->const_data_ptr() : nullptr,
      output.mutable_data_ptr(),
      residual_out ? residual_out->mutable_data_ptr() : nullptr, input.size(0),
      stream);
  STD_TORCH_CHECK(status == mcSuccess, mcGetErrorString(status));
  return {output, residual_out};
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C_gemma_rmsnorm_wave64, ops) {
  ops.def(
      "gemma_rmsnorm(Tensor input, Tensor weight, Tensor? residual=None) -> "
      "(Tensor, Tensor?)");
}

STABLE_TORCH_LIBRARY_IMPL(_C_gemma_rmsnorm_wave64, CUDA, ops) {
  ops.impl("gemma_rmsnorm", TORCH_BOX(&gemma_rmsnorm));
}

REGISTER_EXTENSION(_C_gemma_rmsnorm_wave64)
