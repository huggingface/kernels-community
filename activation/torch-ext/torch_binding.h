#pragma once

#include <cstdint>
#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
#include <torch/csrc/stable/tensor.h>

using activation_tensor = torch::stable::Tensor;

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

void activation_backward(activation_tensor& grad_input,
                         const activation_tensor& grad_output,
                         const activation_tensor& input,
                         int64_t kind, double threshold);

#else
// These implementations still use ATen; stable-only builds must not select them.
#if defined(TORCH_STABLE_ONLY) || defined(TORCH_TARGET_VERSION)
#error "CPU/XPU/Metal activation kernels use ATen; disable stable-only build flags for these backends or migrate their kernels."
#else
#include <ATen/core/Tensor.h>
#include <torch/types.h>
#endif

using activation_tensor = at::Tensor;

void silu_and_mul(activation_tensor& out, activation_tensor& input);
void mul_and_silu(activation_tensor& out, activation_tensor& input);
void gelu_and_mul(activation_tensor& out, activation_tensor& input);
void gelu_tanh_and_mul(activation_tensor& out, activation_tensor& input);
void fatrelu_and_mul(activation_tensor& out, activation_tensor& input, double threshold);
void gelu_new(activation_tensor& out, activation_tensor& input);
void gelu_fast(activation_tensor& out, activation_tensor& input);
void gelu_quick(activation_tensor& out, activation_tensor& input);
void gelu_tanh(activation_tensor& out, activation_tensor& input);
void silu(activation_tensor& out, activation_tensor& input);
void gelu(activation_tensor& out, activation_tensor& input);

#if defined(METAL_KERNEL) || defined(XPU_KERNEL)
void activation_backward(activation_tensor& grad_input,
                         const activation_tensor& grad_output,
                         const activation_tensor& input,
                         int64_t kind, double threshold);
#endif

#endif
