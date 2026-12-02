#include <torch/all.h>
#include <cstdint>

#include "silu_and_mul_cpu.hpp"

void silu_and_mul(torch::Tensor &out, const torch::Tensor &input) {
  TORCH_CHECK(input.device().is_cpu() && out.device().is_cpu(),
              "All tensors must be on CPU");
  TORCH_CHECK(input.dim() > 0 && out.dim() == input.dim(), "Invalid tensor rank");
  TORCH_CHECK(input.size(-1) % 2 == 0 && input.size(-1) / 2 == out.size(-1),
              "input last dim must be twice the output last dim");
  TORCH_CHECK(input.scalar_type() == out.scalar_type(), "dtype mismatch");
  for (int64_t i = 0; i < input.dim() - 1; ++i) {
    TORCH_CHECK(out.size(i) == input.size(i), "Output shape mismatch");
  }
  if (out.numel() == 0) return;
  activation_cpu::silu_and_mul(out, input);
}
