#include "torch_binding.h"

#include <cstdint>
#include <vector>
#include <torch/csrc/stable/library.h>

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/util/Exception.h>
#else
#include <ATen/ops/empty.h>
#include <c10/util/Exception.h>
#include <torch/library.h>
#endif

#include "registration.h"

namespace {

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
activation_tensor contiguous_input(const activation_tensor& input) {
  return torch::stable::contiguous(input);
}

activation_tensor allocate(const activation_tensor& input, bool gated) {
  STD_TORCH_CHECK(input.dim() > 0, "activation input must have rank >= 1");
  const auto sizes = input.sizes();
  std::vector<int64_t> shape(sizes.begin(), sizes.end());
  if (gated) {
    STD_TORCH_CHECK(shape.back() % 2 == 0, "gated input width must be even");
    shape.back() /= 2;
  }
  return torch::stable::new_empty(input, shape);
}
#else
activation_tensor contiguous_input(const activation_tensor& input) {
  return input.contiguous();
}

activation_tensor allocate(const activation_tensor& input, bool gated) {
  TORCH_CHECK(input.dim() > 0, "activation input must have rank >= 1");
  auto shape = input.sizes().vec();
  if (gated) {
    TORCH_CHECK(shape.back() % 2 == 0, "gated input width must be even");
    shape.back() /= 2;
  }
  return at::empty(shape, input.options());
}
#endif

template <auto Kernel, bool Gated, typename... Args>
activation_tensor forward_impl(const activation_tensor& input, Args... args) {
  auto out = allocate(input, Gated);
  if (out.numel() != 0) {
    auto x = contiguous_input(input);
    Kernel(out, x, args...);
  }
  return out;
}

activation_tensor silu_and_mul_forward(const activation_tensor& input) {
  return forward_impl<&silu_and_mul, true>(input);
}

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL) || defined(XPU_KERNEL) || defined(METAL_KERNEL)

template <int64_t Kind>
activation_tensor backward_impl(const activation_tensor& grad_output,
                                const activation_tensor& input,
                                double threshold = 0.0) {
  auto x = contiguous_input(input);
  auto grad = contiguous_input(grad_output);
  auto grad_input = allocate(x, false);
  activation_backward(grad_input, grad, x, Kind, threshold);
  return grad_input;
}

activation_tensor silu_forward(const activation_tensor& input) {
  return forward_impl<&silu, false>(input);
}

activation_tensor silu_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<0>(grad_output, input);
}

activation_tensor gelu_forward(const activation_tensor& input) {
  return forward_impl<&gelu, false>(input);
}

activation_tensor gelu_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<1>(grad_output, input);
}

activation_tensor gelu_tanh_forward(const activation_tensor& input) {
  return forward_impl<&gelu_tanh, false>(input);
}

activation_tensor gelu_tanh_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<2>(grad_output, input);
}

activation_tensor gelu_fast_forward(const activation_tensor& input) {
  return forward_impl<&gelu_fast, false>(input);
}

activation_tensor gelu_fast_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<3>(grad_output, input);
}

activation_tensor gelu_new_forward(const activation_tensor& input) {
  return forward_impl<&gelu_new, false>(input);
}

activation_tensor gelu_new_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<4>(grad_output, input);
}

activation_tensor gelu_quick_forward(const activation_tensor& input) {
  return forward_impl<&gelu_quick, false>(input);
}

activation_tensor gelu_quick_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<5>(grad_output, input);
}

activation_tensor silu_and_mul_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<6>(grad_output, input);
}

activation_tensor mul_and_silu_forward(const activation_tensor& input) {
  return forward_impl<&mul_and_silu, true>(input);
}

activation_tensor mul_and_silu_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<7>(grad_output, input);
}

activation_tensor gelu_and_mul_forward(const activation_tensor& input) {
  return forward_impl<&gelu_and_mul, true>(input);
}

activation_tensor gelu_and_mul_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<8>(grad_output, input);
}

activation_tensor gelu_tanh_and_mul_forward(const activation_tensor& input) {
  return forward_impl<&gelu_tanh_and_mul, true>(input);
}

activation_tensor gelu_tanh_and_mul_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input) {
  return backward_impl<9>(grad_output, input);
}

activation_tensor fatrelu_and_mul_forward(const activation_tensor& input, double threshold) {
  return forward_impl<&fatrelu_and_mul, true>(input, threshold);
}

activation_tensor fatrelu_and_mul_backward(const activation_tensor& grad_output,
                                 const activation_tensor& input, double threshold) {
  return backward_impl<10>(grad_output, input, threshold);
}

#endif

}  // namespace

STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("silu(Tensor! out, Tensor input) -> ()");
  ops.def("silu_forward(Tensor input) -> Tensor");
  ops.def("silu_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_forward(Tensor input) -> Tensor");
  ops.def("gelu_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_tanh(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_tanh_forward(Tensor input) -> Tensor");
  ops.def("gelu_tanh_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_fast(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_fast_forward(Tensor input) -> Tensor");
  ops.def("gelu_fast_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_new(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_new_forward(Tensor input) -> Tensor");
  ops.def("gelu_new_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_quick(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_quick_forward(Tensor input) -> Tensor");
  ops.def("gelu_quick_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("silu_and_mul(Tensor! out, Tensor input) -> ()");
  ops.def("silu_and_mul_forward(Tensor input) -> Tensor");
  ops.def("silu_and_mul_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("mul_and_silu(Tensor! out, Tensor input) -> ()");
  ops.def("mul_and_silu_forward(Tensor input) -> Tensor");
  ops.def("mul_and_silu_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_and_mul_forward(Tensor input) -> Tensor");
  ops.def("gelu_and_mul_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");
  ops.def("gelu_tanh_and_mul_forward(Tensor input) -> Tensor");
  ops.def("gelu_tanh_and_mul_backward(Tensor grad_output, Tensor input) -> Tensor");
  ops.def("fatrelu_and_mul(Tensor! out, Tensor input, float threshold) -> ()");
  ops.def("fatrelu_and_mul_forward(Tensor input, float threshold) -> Tensor");
  ops.def("fatrelu_and_mul_backward(Tensor grad_output, Tensor input, float threshold) -> Tensor");
}

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
  ops.impl("silu", TORCH_BOX(&silu));
  ops.impl("silu_forward", TORCH_BOX(&silu_forward));
  ops.impl("silu_backward", TORCH_BOX(&silu_backward));
  ops.impl("gelu", TORCH_BOX(&gelu));
  ops.impl("gelu_forward", TORCH_BOX(&gelu_forward));
  ops.impl("gelu_backward", TORCH_BOX(&gelu_backward));
  ops.impl("gelu_tanh", TORCH_BOX(&gelu_tanh));
  ops.impl("gelu_tanh_forward", TORCH_BOX(&gelu_tanh_forward));
  ops.impl("gelu_tanh_backward", TORCH_BOX(&gelu_tanh_backward));
  ops.impl("gelu_fast", TORCH_BOX(&gelu_fast));
  ops.impl("gelu_fast_forward", TORCH_BOX(&gelu_fast_forward));
  ops.impl("gelu_fast_backward", TORCH_BOX(&gelu_fast_backward));
  ops.impl("gelu_new", TORCH_BOX(&gelu_new));
  ops.impl("gelu_new_forward", TORCH_BOX(&gelu_new_forward));
  ops.impl("gelu_new_backward", TORCH_BOX(&gelu_new_backward));
  ops.impl("gelu_quick", TORCH_BOX(&gelu_quick));
  ops.impl("gelu_quick_forward", TORCH_BOX(&gelu_quick_forward));
  ops.impl("gelu_quick_backward", TORCH_BOX(&gelu_quick_backward));
  ops.impl("silu_and_mul", TORCH_BOX(&silu_and_mul));
  ops.impl("silu_and_mul_forward", TORCH_BOX(&silu_and_mul_forward));
  ops.impl("silu_and_mul_backward", TORCH_BOX(&silu_and_mul_backward));
  ops.impl("mul_and_silu", TORCH_BOX(&mul_and_silu));
  ops.impl("mul_and_silu_forward", TORCH_BOX(&mul_and_silu_forward));
  ops.impl("mul_and_silu_backward", TORCH_BOX(&mul_and_silu_backward));
  ops.impl("gelu_and_mul", TORCH_BOX(&gelu_and_mul));
  ops.impl("gelu_and_mul_forward", TORCH_BOX(&gelu_and_mul_forward));
  ops.impl("gelu_and_mul_backward", TORCH_BOX(&gelu_and_mul_backward));
  ops.impl("gelu_tanh_and_mul", TORCH_BOX(&gelu_tanh_and_mul));
  ops.impl("gelu_tanh_and_mul_forward", TORCH_BOX(&gelu_tanh_and_mul_forward));
  ops.impl("gelu_tanh_and_mul_backward", TORCH_BOX(&gelu_tanh_and_mul_backward));
  ops.impl("fatrelu_and_mul", TORCH_BOX(&fatrelu_and_mul));
  ops.impl("fatrelu_and_mul_forward", TORCH_BOX(&fatrelu_and_mul_forward));
  ops.impl("fatrelu_and_mul_backward", TORCH_BOX(&fatrelu_and_mul_backward));
}
#else
// The non-CUDA kernels still use ATen; schema registration alone does not
// make them stable ABI implementations.
#define ACTIVATION_LIBRARY_IMPL(ns, key, m) TORCH_LIBRARY_IMPL(ns, key, m)
#if defined(CPU_KERNEL)
ACTIVATION_LIBRARY_IMPL(TORCH_EXTENSION_NAME, CPU, ops) {
  ops.impl("silu_and_mul", &silu_and_mul);
  ops.impl("silu_and_mul_forward", &silu_and_mul_forward);
}
#elif defined(XPU_KERNEL) || defined(METAL_KERNEL)
#if defined(XPU_KERNEL)
#define ACTIVATION_DEVICE XPU
#elif defined(METAL_KERNEL)
#define ACTIVATION_DEVICE MPS
#endif
#define ACTIVATION_LIBRARY_IMPL_DEVICE(ns, key, m) ACTIVATION_LIBRARY_IMPL(ns, key, m)
ACTIVATION_LIBRARY_IMPL_DEVICE(TORCH_EXTENSION_NAME, ACTIVATION_DEVICE, ops) {
  ops.impl("silu", &silu);
  ops.impl("silu_forward", &silu_forward);
  ops.impl("silu_backward", &silu_backward);
  ops.impl("gelu", &gelu);
  ops.impl("gelu_forward", &gelu_forward);
  ops.impl("gelu_backward", &gelu_backward);
  ops.impl("gelu_tanh", &gelu_tanh);
  ops.impl("gelu_tanh_forward", &gelu_tanh_forward);
  ops.impl("gelu_tanh_backward", &gelu_tanh_backward);
  ops.impl("gelu_fast", &gelu_fast);
  ops.impl("gelu_fast_forward", &gelu_fast_forward);
  ops.impl("gelu_fast_backward", &gelu_fast_backward);
  ops.impl("gelu_new", &gelu_new);
  ops.impl("gelu_new_forward", &gelu_new_forward);
  ops.impl("gelu_new_backward", &gelu_new_backward);
  ops.impl("gelu_quick", &gelu_quick);
  ops.impl("gelu_quick_forward", &gelu_quick_forward);
  ops.impl("gelu_quick_backward", &gelu_quick_backward);
  ops.impl("silu_and_mul", &silu_and_mul);
  ops.impl("silu_and_mul_forward", &silu_and_mul_forward);
  ops.impl("silu_and_mul_backward", &silu_and_mul_backward);
  ops.impl("mul_and_silu", &mul_and_silu);
  ops.impl("mul_and_silu_forward", &mul_and_silu_forward);
  ops.impl("mul_and_silu_backward", &mul_and_silu_backward);
  ops.impl("gelu_and_mul", &gelu_and_mul);
  ops.impl("gelu_and_mul_forward", &gelu_and_mul_forward);
  ops.impl("gelu_and_mul_backward", &gelu_and_mul_backward);
  ops.impl("gelu_tanh_and_mul", &gelu_tanh_and_mul);
  ops.impl("gelu_tanh_and_mul_forward", &gelu_tanh_and_mul_forward);
  ops.impl("gelu_tanh_and_mul_backward", &gelu_tanh_and_mul_backward);
  ops.impl("fatrelu_and_mul", &fatrelu_and_mul);
  ops.impl("fatrelu_and_mul_forward", &fatrelu_and_mul_forward);
  ops.impl("fatrelu_and_mul_backward", &fatrelu_and_mul_backward);
}
#undef ACTIVATION_LIBRARY_IMPL_DEVICE
#undef ACTIVATION_DEVICE
#endif
#undef ACTIVATION_LIBRARY_IMPL
#endif

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
