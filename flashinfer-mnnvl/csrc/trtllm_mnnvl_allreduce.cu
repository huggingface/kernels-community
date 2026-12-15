// Ported from flashinfer-ai/flashinfer (v0.7.7) csrc/trtllm_mnnvl_allreduce.cu
// Adapted to PyTorch Stable ABI (libtorch_stable) for kernels-community.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/shim_utils.h>

#include "flashinfer/comm/trtllm_mnnvl_allreduce.cuh"

extern "C" AOTITorchError aoti_torch_get_current_cuda_stream(
    int32_t device_index, void** ret_stream);

using namespace flashinfer::trtllm_mnnvl_allreduce;
using flashinfer::QuantizationSFLayout;
using torch::headeronly::ScalarType;
using mnnvl_tensor = torch::stable::Tensor;

namespace {

inline cudaStream_t get_current_cuda_stream(int32_t device_index) {
  void* stream_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(device_index, &stream_ptr));
  return static_cast<cudaStream_t>(stream_ptr);
}

template <typename c_type>
void dispatch_mnnvl_allreduce_fusion(
    const mnnvl_tensor& input,
    int64_t multicast_buffer_ptr,
    int64_t buffer_ptrs_dev,
    int64_t buffer_ptr_local,
    const mnnvl_tensor& buffer_flags_mnnvl,
    int64_t nranks,
    int64_t rank,
    bool rmsnorm_fusion,
    bool launch_with_pdl,
    bool use_oneshot,
    const std::optional<mnnvl_tensor>& output,
    const std::optional<mnnvl_tensor>& residual_out,
    const std::optional<mnnvl_tensor>& residual_in,
    const std::optional<mnnvl_tensor>& gamma,
    std::optional<double> epsilon,
    std::optional<double> weight_bias,
    std::optional<int64_t> quant_type,
    const std::optional<mnnvl_tensor>& quant_out,
    const std::optional<mnnvl_tensor>& sf_out,
    const std::optional<mnnvl_tensor>& output_scale,
    std::optional<int64_t> layout_code,
    std::optional<int64_t> block_quant_group_size,
    cudaStream_t stream) {
  STD_TORCH_CHECK(input.dim() == 2, "input must be 2D");
  int64_t num_tokens = input.size(0);
  int64_t token_dim = input.size(1);

  auto quant_type_enum =
      quant_type.has_value() ? static_cast<QuantType>(quant_type.value()) : QuantType::kNone;
  auto sf_layout = QuantizationSFLayout::SWIZZLED_128x4;
  if (layout_code.has_value()) {
    int64_t const sf_layout_code = layout_code.value();
    STD_TORCH_CHECK(
        sf_layout_code == static_cast<int64_t>(QuantizationSFLayout::LINEAR) ||
            sf_layout_code == static_cast<int64_t>(QuantizationSFLayout::SWIZZLED_128x4),
        "MNNVL quantization fusion supports SWIZZLED_128x4 or LINEAR scale layouts");
    sf_layout = static_cast<QuantizationSFLayout>(sf_layout_code);
  }

  STD_TORCH_CHECK(
      token_dim % static_cast<int64_t>(sizeof(float4) / sizeof(c_type)) == 0,
      "token_dim must be 16-byte aligned");
  STD_TORCH_CHECK(
      output.has_value() || quant_type_enum != QuantType::kNone,
      "output must be provided unless quantization fusion is enabled");
  if (output.has_value()) {
    STD_TORCH_CHECK(
        output->dim() == 2 && output->size(0) == num_tokens && output->size(1) == token_dim,
        "output shape mismatch");
  }
  STD_TORCH_CHECK(nranks >= 2 && nranks <= 64, "nranks must be between 2 and 64");
  STD_TORCH_CHECK(rank >= 0 && rank < nranks, "rank must be between 0 and nranks-1");
  STD_TORCH_CHECK(
      !rmsnorm_fusion || (residual_in.has_value() && residual_out.has_value() &&
                          gamma.has_value() && epsilon.has_value()),
      "residual_in, residual_out, gamma, and epsilon must be provided when rmsnorm_fusion is true");
  STD_TORCH_CHECK(
      quant_type_enum == QuantType::kNone || rmsnorm_fusion,
      "MNNVL quantization fusion requires rmsnorm_fusion=true");
  STD_TORCH_CHECK(
      quant_type_enum == QuantType::kNone ||
          quant_type_enum == QuantType::kDynamicFP8 ||
          quant_type_enum == QuantType::kPerTokenGroupFP8Packed ||
          quant_type_enum == QuantType::kMXFP8 ||
          (output_scale.has_value() && output_scale->scalar_type() == ScalarType::Float),
      "output_scale must be provided as float32 for static MNNVL quantization fusion");
  STD_TORCH_CHECK(
      quant_type_enum == QuantType::kNone || quant_out.has_value(),
      "quant_out must be provided when quantization fusion is enabled");

  if (rmsnorm_fusion) {
    STD_TORCH_CHECK(
        residual_in->dim() == 2 && residual_in->size(0) == num_tokens &&
            residual_in->size(1) == token_dim,
        "residual_in shape mismatch");
    STD_TORCH_CHECK(
        residual_out->dim() == 2 && residual_out->size(0) == num_tokens &&
            residual_out->size(1) == token_dim,
        "residual_out shape mismatch");
    STD_TORCH_CHECK(gamma->size(0) == token_dim, "gamma shape mismatch");
  }

  switch (quant_type_enum) {
    case QuantType::kNone:
      break;
    case QuantType::kFP8:
      STD_TORCH_CHECK(
          quant_out->size(0) == num_tokens && quant_out->size(1) == token_dim &&
              quant_out->scalar_type() == ScalarType::Float8_e4m3fn,
          "quant_out must be [num_tokens, token_dim] float8_e4m3fn for FP8");
      break;
    case QuantType::kFP4:
      STD_TORCH_CHECK(sizeof(c_type) == 2, "NVFP4 fusion requires FP16/BF16 input");
      STD_TORCH_CHECK(token_dim % 16 == 0, "NVFP4 fusion requires token_dim divisible by 16");
      STD_TORCH_CHECK(
          quant_out->size(0) == num_tokens && quant_out->size(1) == token_dim / 2 &&
              (quant_out->scalar_type() == ScalarType::Byte ||
               quant_out->scalar_type() == ScalarType::Float4_e2m1fn_x2),
          "quant_out shape/dtype mismatch for NVFP4");
      STD_TORCH_CHECK(
          sf_out.has_value() && sf_out->scalar_type() == ScalarType::Float8_e4m3fn &&
              sf_out->numel() >= num_tokens * token_dim / 16,
          "sf_out shape/dtype mismatch for NVFP4");
      break;
    case QuantType::kDynamicFP8:
      STD_TORCH_CHECK(
          quant_out->size(0) == num_tokens && quant_out->size(1) == token_dim &&
              quant_out->scalar_type() == ScalarType::Float8_e4m3fn,
          "quant_out shape/dtype mismatch for dynamic FP8");
      STD_TORCH_CHECK(
          sf_out.has_value() && sf_out->size(0) == num_tokens && sf_out->size(1) == 1 &&
              sf_out->scalar_type() == ScalarType::Float,
          "scale_out shape/dtype mismatch for dynamic FP8");
      break;
    case QuantType::kPerTokenGroupFP8Packed: {
      STD_TORCH_CHECK(
          block_quant_group_size.has_value() && block_quant_group_size.value() > 0,
          "block_quant_group_size must be positive for group FP8");
      int64_t const group_size = block_quant_group_size.value();
      STD_TORCH_CHECK(token_dim % group_size == 0, "token_dim must divide by group_size");
      STD_TORCH_CHECK(
          quant_out->size(0) == num_tokens && quant_out->size(1) == token_dim &&
              quant_out->scalar_type() == ScalarType::Float8_e4m3fn,
          "quant_out shape/dtype mismatch for group FP8");
      int64_t const groups_per_row = token_dim / group_size;
      int64_t const k_num_packed = (groups_per_row + 3) / 4;
      int64_t const tma_aligned_mn = ((num_tokens + 3) / 4) * 4;
      STD_TORCH_CHECK(
          sf_out.has_value() && sf_out->size(0) == num_tokens &&
              sf_out->size(1) == k_num_packed && sf_out->stride(0) == 1 &&
              sf_out->stride(1) == tma_aligned_mn &&
              sf_out->scalar_type() == ScalarType::Int,
          "scale_out shape/stride/dtype mismatch for group FP8");
      break;
    }
    case QuantType::kMXFP8: {
      STD_TORCH_CHECK(token_dim % 32 == 0, "MXFP8 requires token_dim divisible by 32");
      STD_TORCH_CHECK(
          quant_out->size(0) == num_tokens && quant_out->size(1) == token_dim &&
              quant_out->scalar_type() == ScalarType::Float8_e4m3fn,
          "quant_out shape/dtype mismatch for MXFP8");
      int64_t const num_sf_cols = token_dim / 32;
      int64_t const expected_sf =
          sf_layout == QuantizationSFLayout::LINEAR
              ? num_tokens * num_sf_cols
              : (num_tokens + 127) / 128 * 128 * ((num_sf_cols + 3) / 4 * 4);
      STD_TORCH_CHECK(
          sf_out.has_value() && sf_out->scalar_type() == ScalarType::Byte &&
              sf_out->numel() >= expected_sf,
          "scale_out shape/dtype mismatch for MXFP8");
      break;
    }
    default:
      STD_TORCH_CHECK(false, "Unsupported MNNVL quantization type");
  }

  AllReduceFusionParams params{};
  params.nRanks = static_cast<int>(nranks);
  params.rank = static_cast<int>(rank);
  params.numTokens = static_cast<int>(num_tokens);
  params.tokenDim = static_cast<int>(token_dim);
  params.bufferPtrsDev = reinterpret_cast<void**>(static_cast<uintptr_t>(buffer_ptrs_dev));
  params.bufferPtrLocal = reinterpret_cast<void*>(static_cast<uintptr_t>(buffer_ptr_local));
  params.multicastPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(multicast_buffer_ptr));
  params.bufferFlags = reinterpret_cast<uint32_t*>(buffer_flags_mnnvl.data_ptr());
  params.rmsNormFusion = rmsnorm_fusion;
  params.launchWithPdl = launch_with_pdl;
  params.sfLayout = sf_layout;
  params.quantType = quant_type_enum;
  params.blockQuantGroupSize =
      block_quant_group_size.has_value() ? static_cast<int>(block_quant_group_size.value()) : 0;
  params.tmaAlignedMn = static_cast<int>(((num_tokens + 3) / 4) * 4);

  params.input = input.const_data_ptr();
  params.residualIn = residual_in.has_value() ? residual_in->const_data_ptr() : nullptr;
  params.gamma = gamma.has_value() ? gamma->const_data_ptr() : nullptr;
  params.epsilon = epsilon.has_value() ? static_cast<float>(epsilon.value()) : 1e-5f;
  params.weightBias = weight_bias.has_value() ? static_cast<float>(weight_bias.value()) : 0.0f;
  params.outputScale =
      output_scale.has_value() ? reinterpret_cast<float*>(output_scale->data_ptr()) : nullptr;

  params.output = output.has_value() ? output->data_ptr() : nullptr;
  params.residualOut = residual_out.has_value() ? residual_out->data_ptr() : nullptr;
  params.quantOut = quant_out.has_value() ? quant_out->data_ptr() : nullptr;
  params.scalingFactorOut = sf_out.has_value() ? sf_out->data_ptr() : nullptr;
  params.stream = stream;

  cudaError_t status = use_oneshot ? oneshotAllreduceFusionDispatch<c_type>(params)
                                   : twoshotAllreduceFusionDispatch<c_type>(params);
  STD_TORCH_CHECK(
      status == cudaSuccess,
      "trtllm_mnnvl_allreduce_fusion failed: ",
      cudaGetErrorString(status));
}

}  // namespace

void trtllm_mnnvl_allreduce_fusion(
    const mnnvl_tensor& input,
    int64_t multicast_buffer_ptr,
    int64_t buffer_ptrs_dev,
    int64_t buffer_ptr_local,
    const mnnvl_tensor& buffer_flags_mnnvl,
    int64_t nranks,
    int64_t rank,
    bool rmsnorm_fusion,
    bool launch_with_pdl,
    bool use_oneshot,
    const std::optional<mnnvl_tensor>& output,
    const std::optional<mnnvl_tensor>& residual_out,
    const std::optional<mnnvl_tensor>& residual_in,
    const std::optional<mnnvl_tensor>& gamma,
    std::optional<double> epsilon,
    std::optional<double> weight_bias,
    std::optional<int64_t> quant_type,
    const std::optional<mnnvl_tensor>& quant_out,
    const std::optional<mnnvl_tensor>& sf_out,
    const std::optional<mnnvl_tensor>& output_scale,
    std::optional<int64_t> layout_code,
    std::optional<int64_t> block_quant_group_size) {
  int32_t const device_index = static_cast<int32_t>(input.get_device_index());
  torch::stable::accelerator::DeviceGuard device_guard(device_index);
  cudaStream_t stream = get_current_cuda_stream(device_index);

  switch (input.scalar_type()) {
    case ScalarType::Float:
      dispatch_mnnvl_allreduce_fusion<float>(
          input, multicast_buffer_ptr, buffer_ptrs_dev, buffer_ptr_local, buffer_flags_mnnvl,
          nranks, rank, rmsnorm_fusion, launch_with_pdl, use_oneshot, output, residual_out,
          residual_in, gamma, epsilon, weight_bias, quant_type, quant_out, sf_out, output_scale,
          layout_code, block_quant_group_size, stream);
      break;
    case ScalarType::Half:
      dispatch_mnnvl_allreduce_fusion<half>(
          input, multicast_buffer_ptr, buffer_ptrs_dev, buffer_ptr_local, buffer_flags_mnnvl,
          nranks, rank, rmsnorm_fusion, launch_with_pdl, use_oneshot, output, residual_out,
          residual_in, gamma, epsilon, weight_bias, quant_type, quant_out, sf_out, output_scale,
          layout_code, block_quant_group_size, stream);
      break;
    case ScalarType::BFloat16:
      dispatch_mnnvl_allreduce_fusion<__nv_bfloat16>(
          input, multicast_buffer_ptr, buffer_ptrs_dev, buffer_ptr_local, buffer_flags_mnnvl,
          nranks, rank, rmsnorm_fusion, launch_with_pdl, use_oneshot, output, residual_out,
          residual_in, gamma, epsilon, weight_bias, quant_type, quant_out, sf_out, output_scale,
          layout_code, block_quant_group_size, stream);
      break;
    default:
      STD_TORCH_CHECK(
          false,
          "trtllm_mnnvl_allreduce_fusion only supports float16, bfloat16, and float32 inputs");
  }
}
