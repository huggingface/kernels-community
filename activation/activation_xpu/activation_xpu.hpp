#pragma once

#include <torch/csrc/stable/tensor.h>
#include <cstdint>

namespace activation_xpu {

void silu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void mul_and_silu(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu_tanh_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void fatrelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input, double threshold);

void gelu_new(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu_fast(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu_quick(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu_tanh(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void silu(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void gelu(torch::stable::Tensor& out, const torch::stable::Tensor& input);

void activation_backward(torch::stable::Tensor& grad_input,
                         const torch::stable::Tensor& grad_output,
                         const torch::stable::Tensor& input,
                         int64_t kind, double threshold);

}  // namespace activation_xpu
