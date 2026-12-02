#include <sycl/sycl.hpp>

#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/core/Dispatch.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

// The installed XPU shim header guards this declaration with USE_XPU.
extern "C" AOTI_TORCH_EXPORT AOTITorchError
    aoti_torch_get_current_xpu_stream(int32_t device_index, void** ret_stream);

#define ACTIVATION_DISPATCH(TYPE, NAME, ...) \
  THO_DISPATCH_SWITCH(TYPE, NAME, \
    THO_DISPATCH_CASE(torch::headeronly::ScalarType::Float, __VA_ARGS__) \
    THO_DISPATCH_CASE(torch::headeronly::ScalarType::Half, __VA_ARGS__) \
    THO_DISPATCH_CASE(torch::headeronly::ScalarType::BFloat16, __VA_ARGS__))

#include <algorithm>
#include <cstdint>

#include "activation_xpu.hpp"

namespace activation_xpu {

namespace {

// Aligned pack of `vec_size` elements, used to widen global memory accesses so
// that a single work item issues one wide load/store instead of several narrow
// ones. `sycl::vec` cannot be used here because the header-only Half and BFloat16 types
// are not valid SYCL vector element types.
template <typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) AlignedVec {
  scalar_t val[vec_size];
};

// Widest access that is still a natural vector width on Intel GPUs (128 bit).
template <typename scalar_t>
constexpr int kVecSize = 16 / sizeof(scalar_t);

bool is_vec_aligned(const void* ptr, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(ptr) % bytes == 0;
}

// Activation and gating kernel. Each work-group handles one token, the work
// items in the group stride over the `d` elements of that token.
template <typename scalar_t, typename act_fn_t, bool act_first>
struct ActAndMulKernel {
  ActAndMulKernel(scalar_t* out, const scalar_t* input, int64_t d,
                  act_fn_t act_fn)
      : out_(out), input_(input), d_(d), act_fn_(act_fn) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t token_idx = item.get_group(0);
    const int64_t local_size = item.get_local_range(0);
    const scalar_t* input_row = input_ + token_idx * 2 * d_;
    scalar_t* out_row = out_ + token_idx * d_;
    for (int64_t idx = item.get_local_id(0); idx < d_; idx += local_size) {
      const scalar_t x = input_row[idx];
      const scalar_t y = input_row[d_ + idx];
      out_row[idx] = act_first ? act_fn_(x) * y : x * act_fn_(y);
    }
  }

 private:
  scalar_t* out_;
  const scalar_t* input_;
  int64_t d_;
  act_fn_t act_fn_;
};

// Vectorized variant of `ActAndMulKernel`, used when `d` is a multiple of the
// vector width and both halves of the input row are suitably aligned.
template <typename scalar_t, typename act_fn_t, bool act_first, int vec_size>
struct ActAndMulVecKernel {
  using vec_t = AlignedVec<scalar_t, vec_size>;

  ActAndMulVecKernel(scalar_t* out, const scalar_t* input, int64_t d,
                     act_fn_t act_fn)
      : out_(out), input_(input), d_(d), act_fn_(act_fn) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t token_idx = item.get_group(0);
    const int64_t local_size = item.get_local_range(0);
    const int64_t d_vec = d_ / vec_size;
    const vec_t* input_row =
        reinterpret_cast<const vec_t*>(input_ + token_idx * 2 * d_);
    vec_t* out_row = reinterpret_cast<vec_t*>(out_ + token_idx * d_);
    for (int64_t idx = item.get_local_id(0); idx < d_vec; idx += local_size) {
      const vec_t x = input_row[idx];
      const vec_t y = input_row[d_vec + idx];
      vec_t result;
#pragma unroll
      for (int i = 0; i < vec_size; ++i) {
        result.val[i] = act_first ? act_fn_(x.val[i]) * y.val[i]
                                  : x.val[i] * act_fn_(y.val[i]);
      }
      out_row[idx] = result;
    }
  }

 private:
  scalar_t* out_;
  const scalar_t* input_;
  int64_t d_;
  act_fn_t act_fn_;
};

// Element-wise activation kernel. The tensor is treated as flat, work items
// stride over the whole element range.
template <typename scalar_t, typename act_fn_t>
struct ActivationKernel {
  ActivationKernel(scalar_t* out, const scalar_t* input, int64_t numel,
                   act_fn_t act_fn)
      : out_(out), input_(input), numel_(numel), act_fn_(act_fn) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t stride = item.get_global_range(0);
    for (int64_t idx = item.get_global_id(0); idx < numel_; idx += stride) {
      out_[idx] = act_fn_(input_[idx]);
    }
  }

 private:
  scalar_t* out_;
  const scalar_t* input_;
  int64_t numel_;
  act_fn_t act_fn_;
};

// Vectorized variant of `ActivationKernel`.
template <typename scalar_t, typename act_fn_t, int vec_size>
struct ActivationVecKernel {
  using vec_t = AlignedVec<scalar_t, vec_size>;

  ActivationVecKernel(scalar_t* out, const scalar_t* input, int64_t num_vec,
                      act_fn_t act_fn)
      : out_(reinterpret_cast<vec_t*>(out)),
        input_(reinterpret_cast<const vec_t*>(input)),
        num_vec_(num_vec),
        act_fn_(act_fn) {}

  void operator()(sycl::nd_item<1> item) const {
    const int64_t stride = item.get_global_range(0);
    for (int64_t idx = item.get_global_id(0); idx < num_vec_; idx += stride) {
      const vec_t x = input_[idx];
      vec_t result;
#pragma unroll
      for (int i = 0; i < vec_size; ++i) {
        result.val[i] = act_fn_(x.val[i]);
      }
      out_[idx] = result;
    }
  }

 private:
  vec_t* out_;
  const vec_t* input_;
  int64_t num_vec_;
  act_fn_t act_fn_;
};

// Function objects are used instead of function pointers, since taking the
// address of a function is not supported in SYCL device code.
//
// The functors take and return `scalar_t` so that each of them controls where
// intermediate results are rounded. Most compute in `float` throughout, but
// `gelu_new` and `gelu_fast` deliberately round intermediates to `scalar_t`,
// matching the CUDA implementation so that results stay consistent across
// backends.
template <typename scalar_t>
struct SiluFn {
  scalar_t operator()(scalar_t x) const {
    const float f = static_cast<float>(x);
    return static_cast<scalar_t>(f / (1.0f + sycl::exp(-f)));
  }
};

template <typename scalar_t>
struct GeluFn {
  // Equivalent to PyTorch GELU with 'none' approximation.
  scalar_t operator()(scalar_t x) const {
    constexpr float kAlpha = 0.7071067811865475f;
    const float f = static_cast<float>(x);
    return static_cast<scalar_t>(f * 0.5f * (1.0f + sycl::erf(f * kAlpha)));
  }
};

template <typename scalar_t>
struct GeluTanhFn {
  // Equivalent to PyTorch GELU with 'tanh' approximation.
  scalar_t operator()(scalar_t x) const {
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    const float f = static_cast<float>(x);
    const float x_cube = f * f * f;
    const float inner = kBeta * (f + kKappa * x_cube);
    return static_cast<scalar_t>(0.5f * f * (1.0f + sycl::tanh(inner)));
  }
};

template <typename scalar_t>
struct GeluNewFn {
  scalar_t operator()(scalar_t x) const {
    const float x_cube = static_cast<float>(x * x * x);
    const scalar_t inner = static_cast<scalar_t>(
        0.79788456f *
        static_cast<float>(x + static_cast<scalar_t>(0.044715f * x_cube)));
    const scalar_t t =
        static_cast<scalar_t>(sycl::tanh(static_cast<float>(inner)));
    return static_cast<scalar_t>(0.5f) * x * (static_cast<scalar_t>(1.0f) + t);
  }
};

template <typename scalar_t>
struct GeluFastFn {
  scalar_t operator()(scalar_t x) const {
    const float f = static_cast<float>(x);
    const scalar_t inner = static_cast<scalar_t>(f * 0.79788456f) *
                           (static_cast<scalar_t>(1.0f) +
                            static_cast<scalar_t>(0.044715f * f) * x);
    const scalar_t t =
        static_cast<scalar_t>(sycl::tanh(static_cast<float>(inner)));
    return static_cast<scalar_t>(0.5f) * x * (static_cast<scalar_t>(1.0f) + t);
  }
};

template <typename scalar_t>
struct GeluQuickFn {
  // x * sigmoid(1.702 * x)
  scalar_t operator()(scalar_t x) const {
    const float f = static_cast<float>(x);
    return static_cast<scalar_t>(f / (1.0f + sycl::exp(-1.702f * f)));
  }
};

template <typename scalar_t>
struct FatreluFn {
  explicit FatreluFn(float threshold) : threshold_(threshold) {}

  scalar_t operator()(scalar_t x) const {
    const float f = static_cast<float>(x);
    return static_cast<scalar_t>(f > threshold_ ? f : 0.0f);
  }

 private:
  float threshold_;
};

int64_t work_group_size(const sycl::queue& queue, int64_t d) {
  const int64_t max_work_group_size =
      queue.get_device().get_info<sycl::info::device::max_work_group_size>();
  return std::max<int64_t>(1, std::min<int64_t>(d, max_work_group_size));
}

// Number of work-groups that saturates the device, used to size the grid of
// the flat element-wise kernel.
int64_t max_work_groups(sycl::queue& queue) {
  const int64_t compute_units =
      queue.get_device().get_info<sycl::info::device::max_compute_units>();
  return std::max<int64_t>(1, compute_units * 32);
}

void check_act_and_mul_inputs(const torch::stable::Tensor& out,
                              const torch::stable::Tensor& input) {
  STD_TORCH_CHECK(input.device().type() == torch::headeronly::DeviceType::XPU, "input must be an XPU tensor");
  STD_TORCH_CHECK(out.device() == input.device(),
              "out and input must be on the same device");
  STD_TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  STD_TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  STD_TORCH_CHECK(out.scalar_type() == input.scalar_type(),
              "out and input must have the same dtype");
  STD_TORCH_CHECK(input.dim() > 0 && out.dim() == input.dim(), "Invalid tensor rank");
  STD_TORCH_CHECK(input.size(-1) % 2 == 0,
              "the last dimension of input must be even");
  STD_TORCH_CHECK(out.size(-1) == input.size(-1) / 2,
              "the last dimension of out must be half of that of input");
  for (int64_t i = 0; i + 1 < input.dim(); ++i) {
    STD_TORCH_CHECK(out.size(i) == input.size(i), "out shape mismatch");
  }
}

void check_activation_inputs(const torch::stable::Tensor& out,
                             const torch::stable::Tensor& input) {
  STD_TORCH_CHECK(input.device().type() == torch::headeronly::DeviceType::XPU, "input must be an XPU tensor");
  STD_TORCH_CHECK(out.device() == input.device(),
              "out and input must be on the same device");
  STD_TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  STD_TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  STD_TORCH_CHECK(out.scalar_type() == input.scalar_type(),
              "out and input must have the same dtype");
  STD_TORCH_CHECK(input.dim() > 0 && out.sizes().equals(input.sizes()),
              "out and input must have the same shape");
}

template <bool act_first, template <typename> class ActFn, typename... Args>
void launch_act_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input,
                        Args... args) {
  check_act_and_mul_inputs(out, input);

  const int64_t d = input.size(-1) / 2;
  if (input.numel() == 0 || d == 0) {
    return;
  }
  const int64_t num_tokens = input.numel() / input.size(-1);

  const torch::stable::accelerator::DeviceGuard device_guard(input.get_device_index());
  void* queue_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_xpu_stream(input.get_device_index(), &queue_ptr));
  STD_TORCH_CHECK(queue_ptr != nullptr, "XPU stream queue is null");
  auto& queue = *static_cast<sycl::queue*>(queue_ptr);

  ACTIVATION_DISPATCH(
                                  input.scalar_type(), "act_and_mul_kernel_xpu",
                                  [&] {
    using act_fn_t = ActFn<scalar_t>;
    const act_fn_t act_fn(args...);
    constexpr int vec_size = kVecSize<scalar_t>;
    constexpr int64_t vec_bytes = sizeof(scalar_t) * vec_size;
    scalar_t* out_ptr = out.mutable_data_ptr<scalar_t>();
    const scalar_t* input_ptr = input.const_data_ptr<scalar_t>();

    const bool vectorize = d % vec_size == 0 &&
                           is_vec_aligned(out_ptr, vec_bytes) &&
                           is_vec_aligned(input_ptr, vec_bytes);

    if (vectorize) {
      const int64_t local_size = work_group_size(queue, d / vec_size);
      queue.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(num_tokens * local_size),
                            sycl::range<1>(local_size)),
          ActAndMulVecKernel<scalar_t, act_fn_t, act_first, vec_size>(
              out_ptr, input_ptr, d, act_fn));
    } else {
      const int64_t local_size = work_group_size(queue, d);
      queue.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(num_tokens * local_size),
                            sycl::range<1>(local_size)),
          ActAndMulKernel<scalar_t, act_fn_t, act_first>(out_ptr, input_ptr, d,
                                                         act_fn));
    }
  });
}

template <template <typename> class ActFn, typename... Args>
void launch_activation(torch::stable::Tensor& out, const torch::stable::Tensor& input,
                       Args... args) {
  check_activation_inputs(out, input);

  const int64_t numel = input.numel();
  if (numel == 0) {
    return;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(input.get_device_index());
  void* queue_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_xpu_stream(input.get_device_index(), &queue_ptr));
  STD_TORCH_CHECK(queue_ptr != nullptr, "XPU stream queue is null");
  auto& queue = *static_cast<sycl::queue*>(queue_ptr);

  ACTIVATION_DISPATCH(
                                  input.scalar_type(), "activation_kernel_xpu",
                                  [&] {
    using act_fn_t = ActFn<scalar_t>;
    const act_fn_t act_fn(args...);
    constexpr int vec_size = kVecSize<scalar_t>;
    constexpr int64_t vec_bytes = sizeof(scalar_t) * vec_size;
    scalar_t* out_ptr = out.mutable_data_ptr<scalar_t>();
    const scalar_t* input_ptr = input.const_data_ptr<scalar_t>();

    const bool vectorize = numel % vec_size == 0 &&
                           is_vec_aligned(out_ptr, vec_bytes) &&
                           is_vec_aligned(input_ptr, vec_bytes);

    const int64_t work_items = vectorize ? numel / vec_size : numel;
    const int64_t local_size = work_group_size(queue, work_items);
    const int64_t num_groups =
        std::min<int64_t>((work_items + local_size - 1) / local_size,
                          max_work_groups(queue));
    const sycl::nd_range<1> range(sycl::range<1>(num_groups * local_size),
                                  sycl::range<1>(local_size));

    if (vectorize) {
      queue.parallel_for(
          range, ActivationVecKernel<scalar_t, act_fn_t, vec_size>(
                     out_ptr, input_ptr, work_items, act_fn));
    } else {
      queue.parallel_for(range, ActivationKernel<scalar_t, act_fn_t>(
                                    out_ptr, input_ptr, numel, act_fn));
    }
  });
}

}  // namespace

void silu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_act_and_mul<true, SiluFn>(out, input);
}

void mul_and_silu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_act_and_mul<false, SiluFn>(out, input);
}

void gelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_act_and_mul<true, GeluFn>(out, input);
}

void gelu_tanh_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_act_and_mul<true, GeluTanhFn>(out, input);
}

void fatrelu_and_mul(torch::stable::Tensor& out, const torch::stable::Tensor& input,
                     double threshold) {
  launch_act_and_mul<true, FatreluFn>(out, input,
                                      static_cast<float>(threshold));
}

void gelu_new(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<GeluNewFn>(out, input);
}

void gelu_fast(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<GeluFastFn>(out, input);
}

void gelu_quick(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<GeluQuickFn>(out, input);
}

void gelu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<GeluFn>(out, input);
}

void gelu_tanh(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<GeluTanhFn>(out, input);
}

void silu(torch::stable::Tensor& out, const torch::stable::Tensor& input) {
  launch_activation<SiluFn>(out, input);
}

}  // namespace activation_xpu

namespace activation_xpu {
namespace {

inline float backward_derivative(float x, int64_t kind, float threshold) {
  if (kind == 0 || kind == 5 || kind == 6 || kind == 7) {
    const float k = kind == 5 ? 1.702f : 1.0f;
    const float s = 1.0f / (1.0f + sycl::exp(-k * x));
    return s * (1.0f + k * x * (1.0f - s));
  }
  if (kind == 1 || kind == 8) {
    return 0.5f * (1.0f + sycl::erf(x * 0.7071067811865475f)) +
           x * 0.3989422804014327f * sycl::exp(-0.5f * x * x);
  }
  if (kind == 10) return x > threshold ? 1.0f : 0.0f;
  const float x2 = x * x;
  const float t = sycl::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x2));
  return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) *
         0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x2);
}

template <typename T>
T backward_gate_value(T x, int64_t kind, float threshold) {
  switch (kind) {
    case 6:
    case 7: return SiluFn<T>{}(x);
    case 8: return GeluFn<T>{}(x);
    case 9: return GeluTanhFn<T>{}(x);
    default: return FatreluFn<T>{threshold}(x);
  }
}

template <typename T>
struct ActivationBackwardKernel {
  T* dx;
  const T* g;
  const T* x;
  int64_t d;
  int64_t count;
  int64_t kind;
  float threshold;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t stride = item.get_global_range(0);
    for (int64_t i = item.get_global_id(0); i < count; i += stride) {
      const float upstream = static_cast<float>(g[i]);
      if (kind < 6) {
        dx[i] = static_cast<T>(upstream * backward_derivative(
            static_cast<float>(x[i]), kind, threshold));
        continue;
      }
      const int64_t base = (i / d) * (2 * d) + i % d;
      const int64_t ai = base + (kind == 7 ? d : 0);
      const int64_t bi = base + (kind == 7 ? 0 : d);
      const T a = x[ai];
      const float af = static_cast<float>(a);
      const T g_act = static_cast<T>(upstream * static_cast<float>(x[bi]));
      const float da = kind == 10
          ? (af > threshold ? static_cast<float>(g_act) : 0.0f)
          : static_cast<float>(g_act) * backward_derivative(af, kind, threshold);
      dx[ai] = static_cast<T>(da);
      dx[bi] = static_cast<T>(upstream * static_cast<float>(
          backward_gate_value(a, kind, threshold)));
    }
  }
};

}  // namespace

void activation_backward(torch::stable::Tensor& grad_input,
                         const torch::stable::Tensor& grad_output,
                         const torch::stable::Tensor& input,
                         int64_t kind, double threshold) {
  STD_TORCH_CHECK(kind >= 0 && kind <= 10, "Unsupported activation kind");
  STD_TORCH_CHECK(input.dim() > 0, "input must have rank >= 1");
  STD_TORCH_CHECK(input.device().type() == torch::headeronly::DeviceType::XPU && grad_input.device() == input.device() &&
                  grad_output.device() == input.device(),
              "All tensors must be on the same XPU device");
  STD_TORCH_CHECK(input.scalar_type() == grad_input.scalar_type() &&
                  input.scalar_type() == grad_output.scalar_type(),
              "All tensors must have the same dtype");
  STD_TORCH_CHECK(input.is_contiguous() && grad_input.is_contiguous() &&
                  grad_output.is_contiguous(), "All tensors must be contiguous");
  const bool gated = kind >= 6;
  const int64_t width = input.size(-1);
  STD_TORCH_CHECK(!gated || width % 2 == 0, "Gated input width must be even");
  const int64_t d = gated ? width / 2 : width;
  STD_TORCH_CHECK(grad_input.sizes().equals(input.sizes()), "grad_input shape mismatch");
  STD_TORCH_CHECK(grad_output.dim() == input.dim(), "grad_output rank mismatch");
  for (int64_t i = 0; i < input.dim(); ++i) {
    STD_TORCH_CHECK(grad_output.size(i) == (i == input.dim() - 1 ? d : input.size(i)),
                "grad_output shape mismatch");
  }
  if (input.numel() == 0) return;

  const torch::stable::accelerator::DeviceGuard device_guard(input.get_device_index());
  void* queue_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_xpu_stream(input.get_device_index(), &queue_ptr));
  STD_TORCH_CHECK(queue_ptr != nullptr, "XPU stream queue is null");
  auto& queue = *static_cast<sycl::queue*>(queue_ptr);
  const int64_t count = grad_output.numel();
  const int64_t local = work_group_size(queue, count);
  const int64_t groups = std::min<int64_t>((count - 1) / local + 1,
                                          max_work_groups(queue));
  const sycl::nd_range<1> range(sycl::range<1>(groups * local),
                                sycl::range<1>(local));
  ACTIVATION_DISPATCH(
                                input.scalar_type(), "activation_backward_xpu", [&] {
    queue.parallel_for(range, ActivationBackwardKernel<scalar_t>{
        grad_input.mutable_data_ptr<scalar_t>(), grad_output.const_data_ptr<scalar_t>(),
        input.const_data_ptr<scalar_t>(), d, count, kind, static_cast<float>(threshold)});
  });
}

}  // namespace activation_xpu
