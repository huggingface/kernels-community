#pragma once

#include <cstdint>
#if defined(CPU_KERNEL)
#include <ATen/core/Tensor.h>
using activation_tensor = at::Tensor;
#else
#include <torch/csrc/stable/tensor.h>
using activation_tensor = torch::stable::Tensor;
#endif

void silu_and_mul(activation_tensor& out, const activation_tensor& input);
void mul_and_silu(activation_tensor& out, const activation_tensor& input);
void gelu_and_mul(activation_tensor& out, const activation_tensor& input);
void gelu_tanh_and_mul(activation_tensor& out, const activation_tensor& input);
void fatrelu_and_mul(activation_tensor& out, const activation_tensor& input, double threshold);
void gelu_new(activation_tensor& out, const activation_tensor& input);
void gelu_fast(activation_tensor& out, const activation_tensor& input);
void gelu_quick(activation_tensor& out, const activation_tensor& input);
void gelu_tanh(activation_tensor& out, const activation_tensor& input);
void silu(activation_tensor& out, const activation_tensor& input);
void gelu(activation_tensor& out, const activation_tensor& input);

#if !defined(CPU_KERNEL)
void activation_backward(activation_tensor& grad_input,
                         const activation_tensor& grad_output,
                         const activation_tensor& input,
                         int64_t kind, double threshold);
#endif
