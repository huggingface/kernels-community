#include <torch/csrc/stable/tensor.h>

#include "activation_xpu.hpp"

void silu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::silu_and_mul(out, input);
}

void mul_and_silu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::mul_and_silu(out, input);
}

void gelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_and_mul(out, input);
}

void gelu_tanh_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_tanh_and_mul(out, input);
}

void fatrelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input, double threshold) {
  activation_xpu::fatrelu_and_mul(out, input, threshold);
}

void gelu_new(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_new(out, input);
}

void gelu_fast(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_fast(out, input);
}

void gelu_quick(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_quick(out, input);
}

void gelu_tanh(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu_tanh(out, input);
}

void silu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::silu(out, input);
}

void gelu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  activation_xpu::gelu(out, input);
}

void activation_backward(torch::stable::Tensor& grad_input,
                         const torch::stable::Tensor& grad_output,
                         const torch::stable::Tensor& input,
                         int64_t kind, double threshold) {
  activation_xpu::activation_backward(grad_input, grad_output, input, kind, threshold);
}
