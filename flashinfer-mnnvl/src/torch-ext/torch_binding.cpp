#include <torch/csrc/stable/library.h>

#include "registration.h"
#include "torch_binding.h"

STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "trtllm_mnnvl_allreduce_fusion("
      "Tensor input, "
      "int multicast_buffer_ptr, "
      "int buffer_ptrs_dev, "
      "int buffer_ptr_local, "
      "Tensor! buffer_flags_mnnvl, "
      "int nranks, "
      "int rank, "
      "bool rmsnorm_fusion, "
      "bool launch_with_pdl, "
      "bool use_oneshot, "
      "Tensor? output, "
      "Tensor? residual_out, "
      "Tensor? residual_in, "
      "Tensor? gamma, "
      "float? epsilon, "
      "float? weight_bias, "
      "int? quant_type, "
      "Tensor? quant_out, "
      "Tensor? sf_out, "
      "Tensor? output_scale, "
      "int? layout_code, "
      "int? block_quant_group_size) -> ()");

  ops.def("mnnvl_is_multicast_supported(int device_id) -> bool");
  ops.def("mnnvl_is_fabric_supported(int device_id) -> bool");
  ops.def(
      "mnnvl_get_granularity("
      "int device_id, int buf_size, int signal_pad_size, "
      "int group_size, int handle_type) -> (int, int)");
  ops.def(
      "mnnvl_mem_create_and_export("
      "int device_id, int alloc_size, int handle_type, "
      "Tensor! out_fabric_bytes) -> (int, int)");
  ops.def(
      "mnnvl_mem_import("
      "int handle_type, Tensor fabric_bytes, int fd) -> int");
  ops.def("mnnvl_mem_release(int mem_handle) -> ()");
  ops.def(
      "mnnvl_map_unicast("
      "int device_id, Tensor handles_i64, int alloc_size, "
      "int mc_granularity) -> (int, int)");
  ops.def(
      "mnnvl_multicast_create_and_export("
      "int device_id, int group_size, int alloc_size, "
      "int handle_type, Tensor! out_fabric_bytes) -> (int, int)");
  ops.def(
      "mnnvl_multicast_attach_and_bind("
      "int device_id, int mc_handle, int local_uc_handle, "
      "int alloc_size, int mc_granularity) -> int");
  ops.def(
      "mnnvl_lamport_init("
      "int device_id, int local_uc_ptr, int usable_bytes, "
      "int signal_pad_offset, int signal_pad_size) -> ()");
  ops.def(
      "mnnvl_destroy_workspace("
      "int device_id, Tensor uc_handles_i64, int uc_base_ptr, "
      "int uc_ptrs_dev, int mc_handle, int mc_ptr, "
      "int alloc_size, int group_size) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
  ops.impl("trtllm_mnnvl_allreduce_fusion", TORCH_BOX(&trtllm_mnnvl_allreduce_fusion));
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CompositeExplicitAutograd, ops) {
  ops.impl("mnnvl_is_multicast_supported", TORCH_BOX(&mnnvl_is_multicast_supported));
  ops.impl("mnnvl_is_fabric_supported", TORCH_BOX(&mnnvl_is_fabric_supported));
  ops.impl("mnnvl_get_granularity", TORCH_BOX(&mnnvl_get_granularity));
  ops.impl("mnnvl_mem_create_and_export", TORCH_BOX(&mnnvl_mem_create_and_export));
  ops.impl("mnnvl_mem_import", TORCH_BOX(&mnnvl_mem_import));
  ops.impl("mnnvl_mem_release", TORCH_BOX(&mnnvl_mem_release));
  ops.impl("mnnvl_map_unicast", TORCH_BOX(&mnnvl_map_unicast));
  ops.impl("mnnvl_multicast_create_and_export", TORCH_BOX(&mnnvl_multicast_create_and_export));
  ops.impl("mnnvl_multicast_attach_and_bind", TORCH_BOX(&mnnvl_multicast_attach_and_bind));
  ops.impl("mnnvl_lamport_init", TORCH_BOX(&mnnvl_lamport_init));
  ops.impl("mnnvl_destroy_workspace", TORCH_BOX(&mnnvl_destroy_workspace));
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
