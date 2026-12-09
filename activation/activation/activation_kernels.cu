// Required for Microsoft math constants and must be defined before including <cmath>
// https://learn.microsoft.com/en-us/cpp/c-runtime-library/math-constants?view=msvc-170
#define _USE_MATH_DEFINES

#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

// The shim's stream accessor is guarded by USE_CUDA, so declare it here.
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
extern "C" AOTITorchError aoti_torch_get_current_cuda_stream(
    int32_t device_index, void** ret_stream);

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "cuda_compat.h"
#include "dispatch_utils.h"

using torch::stable::Tensor;

namespace vllm {

constexpr float kInvSqrt2 = M_SQRT1_2;
constexpr float kInvSqrt2Pi = M_SQRT1_2 * M_2_SQRTPI * 0.5f;
constexpr float kSqrt2OverPi = M_SQRT2 * M_2_SQRTPI * 0.5f;

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&),
          bool act_first>
__device__ __forceinline__ scalar_t compute(const scalar_t& x,
                                            const scalar_t& y) {
  return act_first ? ACT_FN(x) * y : x * ACT_FN(y);
}
// Activation and gating kernel template.

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&),
          bool act_first>
__global__ void act_and_mul_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2, d]
    const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const scalar_t x = VLLM_LDG(&input[token_idx * 2LL * d + idx]);
    const scalar_t y = VLLM_LDG(&input[token_idx * 2LL * d + d + idx]);
    out[token_idx * d + idx] = compute<scalar_t, ACT_FN, act_first>(x, y);
  }
}

template <typename T>
__device__ __forceinline__ T silu_kernel(const T& x) {
  // x * sigmoid(x)
  return (T)(((float)x) / (1.0f + expf((float)-x)));
}

template <typename T>
__device__ __forceinline__ T gelu_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'none' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L36-L38
  const float f = (float)x;
  constexpr float ALPHA = M_SQRT1_2;
  return (T)(f * 0.5f * (1.0f + erf(f * ALPHA)));
}

template <typename T>
__device__ __forceinline__ T gelu_tanh_kernel(const T& x) {
  // Equivalent to PyTorch GELU with 'tanh' approximation.
  // Refer to:
  // https://github.com/pytorch/pytorch/blob/8ac9b20d4b090c213799e81acf48a55ea8d437d6/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L25-L30
  const float f = (float)x;
  constexpr float BETA = M_SQRT2 * M_2_SQRTPI * 0.5f;
  constexpr float KAPPA = 0.044715;
  float x_cube = f * f * f;
  float inner = BETA * (f + KAPPA * x_cube);
  return (T)(0.5f * f * (1.0f + ::tanhf(inner)));
}

}  // namespace vllm

namespace {
void check_forward_inputs(const Tensor& out, const Tensor& input, bool gated) {
  STD_TORCH_CHECK(input.is_cuda() && out.is_cuda() &&
                  input.get_device_index() == out.get_device_index(),
                  "All tensors must be on the same CUDA/ROCm device");
  STD_TORCH_CHECK(input.scalar_type() == out.scalar_type(), "dtype mismatch");
  STD_TORCH_CHECK(input.is_contiguous() && out.is_contiguous(),
                  "All tensors must be contiguous");
  STD_TORCH_CHECK(input.dim() > 0 && out.dim() == input.dim(), "Invalid tensor rank");
  STD_TORCH_CHECK(!gated || input.size(-1) % 2 == 0, "Gated input width must be even");
  for (int64_t i = 0; i < input.dim(); ++i) {
    const int64_t size = gated && i == input.dim() - 1 ? input.size(i) / 2 : input.size(i);
    STD_TORCH_CHECK(out.size(i) == size, "Output shape mismatch");
  }
  STD_TORCH_CHECK(out.size(-1) <= std::numeric_limits<int>::max(), "Width exceeds kernel limit");
  if (out.numel() != 0) {
    STD_TORCH_CHECK(out.numel() / out.size(-1) <= std::numeric_limits<int>::max(),
                    "Token count exceeds grid limit");
  }
}
}  // namespace

// Launch activation and gating kernel.
// Use ACT_FIRST (bool) indicating whether to apply the activation function
// first.
#define LAUNCH_ACTIVATION_GATE_KERNEL(KERNEL, ACT_FIRST)                       \
  if (input.numel() == 0) { return; }                                       \
  int d = input.size(-1) / 2;                                                  \
  int64_t num_tokens = input.numel() / input.size(-1);                        \
  dim3 grid(num_tokens);                                                       \
  dim3 block(std::min(d, 1024));                                               \
  if (num_tokens == 0) {                                                       \
    return;                                                                    \
  }                                                                            \
  const torch::stable::accelerator::DeviceGuard device_guard(                  \
      input.get_device_index());                                              \
  void* stream_ptr = nullptr;                                                  \
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(                   \
      input.get_device_index(), &stream_ptr));                                 \
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);           \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                                \
      input.scalar_type(), "act_and_mul_kernel", [&] {                        \
        vllm::act_and_mul_kernel<scalar_t, KERNEL<scalar_t>, ACT_FIRST>       \
            <<<grid, block, 0, stream>>>(                                      \
                out.mutable_data_ptr<scalar_t>(),                        \
                input.const_data_ptr<scalar_t>(), d);           \
      });

void silu_and_mul(Tensor& out,          // [..., d]
                  Tensor const& input)  // [..., 2 * d]
{
  check_forward_inputs(out, input, true);
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::silu_kernel, true);
}

void mul_and_silu(Tensor& out,          // [..., d]
                  Tensor const& input)  // [..., 2 * d]
{
  // The difference between mul_and_silu and silu_and_mul is that mul_and_silu
  // applies the silu to the latter half of the input.
  check_forward_inputs(out, input, true);
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::silu_kernel, false);
}

void gelu_and_mul(Tensor& out,          // [..., d]
                  Tensor const& input)  // [..., 2 * d]
{
  check_forward_inputs(out, input, true);
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::gelu_kernel, true);
}

void gelu_tanh_and_mul(Tensor& out,          // [..., d]
                       Tensor const& input)  // [..., 2 * d]
{
  check_forward_inputs(out, input, true);
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::gelu_tanh_kernel, true);
}

namespace vllm {

template <typename T>
__device__ __forceinline__ T fatrelu_kernel(const T& x, const float threshold) {
  const float f = (float)x;
  return (T)(f > threshold ? f : 0.0f);
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&, const float)>
__global__ void act_and_mul_kernel_with_param(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ input, const int d,
    const float param) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const scalar_t x = VLLM_LDG(&input[token_idx * 2LL * d + idx]);
    const scalar_t y = VLLM_LDG(&input[token_idx * 2LL * d + d + idx]);
    out[token_idx * d + idx] = ACT_FN(x, param) * y;
  }
}

}  // namespace vllm

#define LAUNCH_ACTIVATION_GATE_KERNEL_WITH_PARAM(KERNEL, PARAM)               \
  if (input.numel() == 0) { return; }                                       \
  int d = input.size(-1) / 2;                                                 \
  int64_t num_tokens = input.numel() / input.size(-1);                       \
  dim3 grid(num_tokens);                                                      \
  dim3 block(std::min(d, 1024));                                              \
  if (num_tokens == 0) {                                                      \
    return;                                                                   \
  }                                                                           \
  const torch::stable::accelerator::DeviceGuard device_guard(                 \
      input.get_device_index());                                             \
  void* stream_ptr = nullptr;                                                 \
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(                  \
      input.get_device_index(), &stream_ptr));                                \
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);          \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                               \
      input.scalar_type(), "act_and_mul_kernel_with_param", [&] {            \
        vllm::act_and_mul_kernel_with_param<scalar_t, KERNEL<scalar_t>>      \
            <<<grid, block, 0, stream>>>(                                     \
                out.mutable_data_ptr<scalar_t>(),                       \
                input.const_data_ptr<scalar_t>(), d, PARAM);   \
      });

void fatrelu_and_mul(Tensor& out,          // [..., d],
                     Tensor const& input,  // [..., 2 * d]
                     double threshold) {
  check_forward_inputs(out, input, true);
  LAUNCH_ACTIVATION_GATE_KERNEL_WITH_PARAM(vllm::fatrelu_kernel, threshold);
}
namespace vllm {

// Element-wise activation kernel template.
template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&)>
__global__ void activation_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., d]
    const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const scalar_t x = VLLM_LDG(&input[token_idx * d + idx]);
    out[token_idx * d + idx] = ACT_FN(x);
  }
}

}  // namespace vllm

// Launch element-wise activation kernel.
#define LAUNCH_ACTIVATION_KERNEL(KERNEL)                                     \
  if (input.numel() == 0) { return; }                                       \
  int d = input.size(-1);                                                    \
  int64_t num_tokens = input.numel() / d;                                    \
  dim3 grid(num_tokens);                                                     \
  dim3 block(std::min(d, 1024));                                             \
  if (num_tokens == 0) {                                                     \
    return;                                                                  \
  }                                                                          \
  const torch::stable::accelerator::DeviceGuard device_guard(               \
      input.get_device_index());                                            \
  void* stream_ptr = nullptr;                                                \
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(                 \
      input.get_device_index(), &stream_ptr));                               \
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);         \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                              \
      input.scalar_type(), "activation_kernel", [&] {                       \
        vllm::activation_kernel<scalar_t, KERNEL<scalar_t>>                 \
            <<<grid, block, 0, stream>>>(                                    \
                out.mutable_data_ptr<scalar_t>(),                      \
                input.const_data_ptr<scalar_t>(), d);         \
      });

namespace vllm {


template <typename T>
__device__ __forceinline__ T gelu_new_kernel(const T& x) {
  const float x3 = (float)(x * x * x);
  const T t = (T)tanhf((T)(kSqrt2OverPi * (float)(x + (T)(0.044715f * x3))));
  return ((T)0.5) * x * (((T)1.0) + t);
}

template <typename T>
__device__ __forceinline__ T gelu_fast_kernel(const T& x) {
  // Compute in fp32 and round once. Rounding the intermediates to T gave
  // results that depended on how the compiler contracted them (hipcc and
  // nvcc differed), and lost up to several ulps at small |x|.
  const float f = (float)x;
  const float t = tanhf(f * kSqrt2OverPi * (1.0f + 0.044715f * f * f));
  return (T)(0.5f * f * (1.0f + t));
}

template <typename T>
__device__ __forceinline__ T gelu_quick_kernel(const T& x) {
  // x * sigmoid(1.702 * x)
  return (T)(((float)x) / (1.0f + expf(-1.702f * (float)x)));
}

}  // namespace vllm

void gelu_new(Tensor& out,          // [..., d]
              Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::gelu_new_kernel);
}

void gelu_fast(Tensor& out,          // [..., d]
               Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::gelu_fast_kernel);
}

void gelu_quick(Tensor& out,          // [..., d]
                Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::gelu_quick_kernel);
}

void gelu(Tensor& out,          // [..., d]
          Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::gelu_kernel);
}

void gelu_tanh(Tensor& out,          // [..., d]
               Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::gelu_tanh_kernel);
}

void silu(Tensor& out,          // [..., d]
          Tensor const& input)  // [..., d]
{
  check_forward_inputs(out, input, false);
  LAUNCH_ACTIVATION_KERNEL(vllm::silu_kernel);
}

namespace vllm {

enum class ActivationKind : int64_t {
  Silu = 0, Gelu = 1, GeluTanh = 2, GeluFast = 3, GeluNew = 4,
  GeluQuick = 5, SiluAndMul = 6, MulAndSilu = 7, GeluAndMul = 8,
  GeluTanhAndMul = 9, FatreluAndMul = 10,
};

template <ActivationKind K>
__device__ __forceinline__ float activation_grad(float x, float threshold) {
  if constexpr (K == ActivationKind::Silu || K == ActivationKind::SiluAndMul ||
                K == ActivationKind::MulAndSilu || K == ActivationKind::GeluQuick) {
    constexpr float scale = K == ActivationKind::GeluQuick ? 1.702f : 1.0f;
    const float s = 1.0f / (1.0f + expf(-scale * x));
    return s * (1.0f + scale * x * (1.0f - s));
  } else if constexpr (K == ActivationKind::Gelu || K == ActivationKind::GeluAndMul) {
    return 0.5f * (1.0f + erff(x * kInvSqrt2)) +
           x * kInvSqrt2Pi * expf(-0.5f * x * x);
  } else if constexpr (K == ActivationKind::FatreluAndMul) {
    return x > threshold ? 1.0f : 0.0f;
  } else {
    constexpr float beta = M_SQRT2 * M_2_SQRTPI * 0.5f;
    constexpr float kappa = 0.044715f;
    const float x2 = x * x;
    const float t = tanhf(beta * x * (1.0f + kappa * x2));
    return 0.5f * (1.0f + t) +
           0.5f * x * (1.0f - t * t) * beta * (1.0f + 3.0f * kappa * x2);
  }
}

// Reuse the expensive terms for both gated gradients. Keep the activation
// and the upstream product rounded to T, matching the forward/eager contract.
template <ActivationKind K, typename T>
__device__ __forceinline__ void gated_backward(T a, T b, T grad, float threshold,
                                                T& da, T& db) {
  const float x = static_cast<float>(a);
  const float g = static_cast<float>(grad);
  const T g_act = static_cast<T>(g * static_cast<float>(b));
  if constexpr (K == ActivationKind::FatreluAndMul) {
    const bool active = x > threshold;
    da = active ? g_act : static_cast<T>(0.0f);
    db = static_cast<T>(g * (active ? x : 0.0f));
  } else {
    float value, derivative;
    if constexpr (K == ActivationKind::SiluAndMul || K == ActivationKind::MulAndSilu) {
      const float denom = 1.0f + expf(-x);
      const float sigmoid = 1.0f / denom;
      value = x / denom;
      derivative = sigmoid * (1.0f + x * (1.0f - sigmoid));
    } else if constexpr (K == ActivationKind::GeluAndMul) {
      const float cdf2 = 1.0f + erff(x * kInvSqrt2);
      value = x * 0.5f * cdf2;
      derivative = 0.5f * cdf2 + x * kInvSqrt2Pi * expf(-0.5f * x * x);
    } else {
      constexpr float beta = M_SQRT2 * M_2_SQRTPI * 0.5f;
      constexpr float kappa = 0.044715f;
      const float t = tanhf(beta * (x + kappa * (x * x * x)));
      value = 0.5f * x * (1.0f + t);
      derivative = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) *
                   beta * (1.0f + 3.0f * kappa * (x * x));
    }
    da = static_cast<T>(static_cast<float>(g_act) * derivative);
    db = static_cast<T>(g * static_cast<float>(static_cast<T>(value)));
  }
}

// A flat, coalesced grid-stride loop. Only gated activations need d for indexing.
template <typename T, ActivationKind K>
__global__ void activation_backward_kernel(
    T* __restrict__ grad_input, const T* __restrict__ grad_output,
    const T* __restrict__ input, int64_t d, int64_t count, float threshold) {
  constexpr bool gated = static_cast<int64_t>(K) >= 6;
  constexpr bool act_first = K != ActivationKind::MulAndSilu;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const T g = VLLM_LDG(&grad_output[i]);
    if constexpr (gated) {
      const int64_t base = i + (i / d) * d;
      const int64_t ai = base + (act_first ? 0 : d);
      const int64_t bi = base + (act_first ? d : 0);
      gated_backward<K>(VLLM_LDG(&input[ai]), VLLM_LDG(&input[bi]), g,
                        threshold, grad_input[ai], grad_input[bi]);
    } else {
      grad_input[i] = static_cast<T>(static_cast<float>(g) * activation_grad<K>(
          static_cast<float>(VLLM_LDG(&input[i])), threshold));
    }
  }
}

template <typename T, ActivationKind K>
void launch_backward(T* dx, const T* grad, const T* x, int64_t d, int64_t count,
                     float threshold, cudaStream_t stream) {
  constexpr int block = 256;
  const int64_t grid = std::min<int64_t>((count - 1) / block + 1, 65535);
  activation_backward_kernel<T, K><<<grid, block, 0, stream>>>(
      dx, grad, x, d, count, threshold);
}

}  // namespace vllm

void activation_backward(Tensor& grad_input, const Tensor& grad_output,
                         const Tensor& input, int64_t kind, double threshold) {
  STD_TORCH_CHECK(kind >= 0 && kind <= 10, "Unsupported activation kind");
  STD_TORCH_CHECK(input.dim() > 0, "input must have rank >= 1");
  STD_TORCH_CHECK(input.is_cuda() && grad_input.is_cuda() && grad_output.is_cuda(),
                  "All tensors must be CUDA/ROCm tensors");
  STD_TORCH_CHECK(input.get_device_index() == grad_input.get_device_index() &&
                  input.get_device_index() == grad_output.get_device_index(),
                  "All tensors must be on the same device");
  STD_TORCH_CHECK(input.scalar_type() == grad_input.scalar_type() &&
                  input.scalar_type() == grad_output.scalar_type(),
                  "All tensors must have the same dtype");
  STD_TORCH_CHECK(input.is_contiguous() && grad_input.is_contiguous() &&
                  grad_output.is_contiguous(), "All tensors must be contiguous");
  const bool gated = kind >= 6;
  const int64_t width = input.size(-1);
  STD_TORCH_CHECK(!gated || width % 2 == 0, "Gated input width must be even");
  const int64_t d = gated ? width / 2 : width;
  STD_TORCH_CHECK(grad_input.dim() == input.dim() &&
                  grad_output.dim() == input.dim(), "Gradient rank mismatch");
  for (int64_t i = 0; i < input.dim(); ++i) {
    STD_TORCH_CHECK(grad_input.size(i) == input.size(i), "grad_input shape mismatch");
    STD_TORCH_CHECK(grad_output.size(i) == (i == input.dim() - 1 ? d : input.size(i)),
                    "grad_output shape mismatch");
  }
  if (input.numel() == 0) return;

  const int64_t count = grad_output.numel();
  const torch::stable::accelerator::DeviceGuard device_guard(input.get_device_index());
  void* stream_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(input.get_device_index(), &stream_ptr));
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

#define LAUNCH_BWD(ID, KIND)                                                     \
  case ID:                                                                      \
    vllm::launch_backward<scalar_t, vllm::ActivationKind::KIND>(                 \
        grad_input.mutable_data_ptr<scalar_t>(),                                 \
        grad_output.const_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(),  \
        d, count, static_cast<float>(threshold), stream);                       \
    break

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(input.scalar_type(), "activation_backward", [&] {
    switch (kind) {
      LAUNCH_BWD(0, Silu);
      LAUNCH_BWD(1, Gelu);
      LAUNCH_BWD(2, GeluTanh);
      LAUNCH_BWD(3, GeluFast);
      LAUNCH_BWD(4, GeluNew);
      LAUNCH_BWD(5, GeluQuick);
      LAUNCH_BWD(6, SiluAndMul);
      LAUNCH_BWD(7, MulAndSilu);
      LAUNCH_BWD(8, GeluAndMul);
      LAUNCH_BWD(9, GeluTanhAndMul);
      LAUNCH_BWD(10, FatreluAndMul);
    }
  });
#undef LAUNCH_BWD

  const auto error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
