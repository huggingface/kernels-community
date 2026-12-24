#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/csrc/inductor/aoti_torch/c/shim_mps.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>

#include "activation_shader_source.h"

using torch::stable::Tensor;
using torch::headeronly::DeviceType;
using torch::headeronly::ScalarType;

namespace {

class ShaderLibrary {
 public:
  ShaderLibrary() {
    TORCH_ERROR_CODE_CHECK(aoti_torch_mps_create_shader_library(
        kActivationShaderSource, &handle));
  }
  ~ShaderLibrary() {
    if (handle) (void)aoti_torch_mps_delete_shader_library(handle);
  }
  ShaderLibrary(const ShaderLibrary&) = delete;
  ShaderLibrary& operator=(const ShaderLibrary&) = delete;
  AOTIMetalShaderLibraryHandle handle = nullptr;
  std::mutex mutex;
};

// The shim uses a signed 64-bit scalar; the shader reads its low 32 bits.
int64_t threshold_bits(double threshold) {
  const float value = static_cast<float>(threshold);
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<int64_t>(bits);
}

struct DispatchArgs {
  AtenTensorHandle tensors[3] = {};
  unsigned num_tensors = 0;
  int64_t scalars[4] = {};
  unsigned num_scalars = 0;
  uint64_t grid[2] = {};
  size_t grid_rank = 0;
  AOTITorchError status = AOTI_TORCH_SUCCESS;
};

// Never throw a C++ exception through the C callback boundary.
void encode(AOTIMetalKernelFunctionHandle function, void* context) {
  auto& args = *static_cast<DispatchArgs*>(context);
  args.status = aoti_torch_mps_start_encoding(function);
  if (args.status != AOTI_TORCH_SUCCESS) return;
  for (unsigned i = 0; i < args.num_tensors; ++i) {
    args.status = aoti_torch_mps_set_arg_tensor(function, i, args.tensors[i]);
    if (args.status != AOTI_TORCH_SUCCESS) return;
  }
  for (unsigned i = 0; i < args.num_scalars; ++i) {
    args.status = aoti_torch_mps_set_arg_int(
        function, args.num_tensors + i, args.scalars[i]);
    if (args.status != AOTI_TORCH_SUCCESS) return;
  }
  if (args.grid_rank == 1) {
    args.status = aoti_torch_mps_dispatch_single(function, args.grid[0]);
  } else {
    // Use a conservative cap rather than assuming every pipeline supports 1024.
    const uint64_t group[2] = {std::min<uint64_t>(args.grid[0], 256), 1};
    args.status = aoti_torch_mps_dispatch_array_with_group_size(
        function, args.grid, args.grid_rank, group, 2);
  }
}

const char* dtype_suffix(ScalarType dtype) {
  switch (dtype) {
    case ScalarType::Float:
      return "_f32";
    case ScalarType::Half:
      return "_f16";
    case ScalarType::BFloat16:
      return "_bf16";
    default:
      STD_TORCH_CHECK(false, "Unsupported Metal dtype");
      return "";
  }
}

void dispatch(const std::string& name, ScalarType dtype, DispatchArgs& args) {
  // The shim owns the cached functions and submits on PyTorch's MPS stream.
  static ShaderLibrary library;
  std::lock_guard<std::mutex> lock(library.mutex);
  const std::string kernel = name + dtype_suffix(dtype);
  AOTIMetalKernelFunctionHandle function = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_mps_get_kernel_function(
      library.handle, kernel.c_str(), &function));
  TORCH_ERROR_CODE_CHECK(aoti_torch_mps_run_command_block(function, encode, &args));
  TORCH_ERROR_CODE_CHECK(args.status);
}

void check_pair(const Tensor& out, const Tensor& input, bool gated) {
  STD_TORCH_CHECK(input.device().type() == DeviceType::MPS && out.device() == input.device(),
                  "All tensors must be on the same MPS device");
  STD_TORCH_CHECK(
      input.scalar_type() == ScalarType::Float ||
      input.scalar_type() == ScalarType::Half ||
      input.scalar_type() == ScalarType::BFloat16,
      "Metal supports float32, float16 and bfloat16");
  STD_TORCH_CHECK(out.scalar_type() == input.scalar_type(), "dtype mismatch");
  STD_TORCH_CHECK(input.is_contiguous() && out.is_contiguous(), "Expected contiguous tensors");
  STD_TORCH_CHECK(input.dim() > 0 && out.dim() == input.dim(), "Invalid tensor rank");
  STD_TORCH_CHECK(!gated || input.size(-1) % 2 == 0, "Gated input width must be even");
  for (int64_t i = 0; i < input.dim(); ++i) {
    const int64_t size = gated && i == input.dim() - 1 ? input.size(i) / 2 : input.size(i);
    STD_TORCH_CHECK(out.size(i) == size, "Output shape mismatch");
  }
  STD_TORCH_CHECK(input.numel() <= std::numeric_limits<uint32_t>::max(),
                  "Metal input exceeds 32-bit indexing limit");
}

void launch(const char* name, Tensor& out, const Tensor& input,
            bool gated, bool with_threshold = false, double threshold = 0.0) {
  check_pair(out, input, gated);
  if (out.numel() == 0) return;
  const int64_t d = out.size(-1);
  DispatchArgs args;
  args.tensors[0] = out.get();
  args.tensors[1] = input.get();
  args.num_tensors = 2;
  const bool aligned = input.storage_offset() % 4 == 0 &&
                       out.storage_offset() % 4 == 0;
  if (gated) {
    args.scalars[args.num_scalars++] = d;
    if (with_threshold) args.scalars[args.num_scalars++] = threshold_bits(threshold);
    // Both halves and every row start must be vector-aligned.
    args.scalars[args.num_scalars++] = aligned && d % 4 == 0;
    args.grid[0] = (d + 7) / 8;
    args.grid[1] = out.numel() / d;
    args.grid_rank = 2;
  } else {
    // Elementwise activations are flat: odd row widths do not affect alignment.
    const int64_t count = out.numel();
    args.scalars[args.num_scalars++] = count;
    args.scalars[args.num_scalars++] = aligned;
    args.grid[0] = (count + 7) / 8;
    args.grid_rank = 1;
  }
  dispatch(name, input.scalar_type(), args);
}

}  // namespace

void silu_and_mul(Tensor& out, const Tensor& input) {
  launch("silu_and_mul", out, input, true);
}
void mul_and_silu(Tensor& out, const Tensor& input) {
  launch("mul_and_silu", out, input, true);
}
void gelu_and_mul(Tensor& out, const Tensor& input) {
  launch("gelu_and_mul", out, input, true);
}
void gelu_tanh_and_mul(Tensor& out, const Tensor& input) {
  launch("gelu_tanh_and_mul", out, input, true);
}
void fatrelu_and_mul(Tensor& out, const Tensor& input, double threshold) {
  launch("fatrelu_and_mul", out, input, true, true, threshold);
}
void silu(Tensor& out, const Tensor& input) {
  launch("silu", out, input, false);
}
void gelu(Tensor& out, const Tensor& input) {
  launch("gelu", out, input, false);
}
void gelu_tanh(Tensor& out, const Tensor& input) {
  launch("gelu_tanh", out, input, false);
}
void gelu_new(Tensor& out, const Tensor& input) {
  launch("gelu_new", out, input, false);
}
void gelu_fast(Tensor& out, const Tensor& input) {
  launch("gelu_fast", out, input, false);
}
void gelu_quick(Tensor& out, const Tensor& input) {
  launch("gelu_quick", out, input, false);
}

void activation_backward(Tensor& grad_input, const Tensor& grad_output,
                         const Tensor& input, int64_t kind, double threshold) {
  STD_TORCH_CHECK(kind >= 0 && kind <= 10, "Unsupported activation kind");
  check_pair(grad_input, input, false);
  check_pair(grad_output, input, kind >= 6);
  if (input.numel() == 0) return;
  DispatchArgs args;
  args.tensors[0] = grad_input.get();
  args.tensors[1] = grad_output.get();
  args.tensors[2] = input.get();
  args.num_tensors = 3;
  args.scalars[0] = grad_output.size(-1);
  args.scalars[1] = kind;
  args.scalars[2] = threshold_bits(threshold);
  args.scalars[3] = grad_output.numel();
  args.num_scalars = 4;
  args.grid[0] = grad_output.numel();
  args.grid_rank = 1;
  dispatch("activation_backward", input.scalar_type(), args);
}
