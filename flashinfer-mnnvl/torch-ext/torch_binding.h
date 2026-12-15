#pragma once

#include <cstdint>
#include <optional>
#include <tuple>

#include <torch/csrc/stable/tensor.h>

using mnnvl_tensor = torch::stable::Tensor;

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
    std::optional<int64_t> block_quant_group_size);

bool mnnvl_is_multicast_supported(int64_t device_id);

bool mnnvl_is_fabric_supported(int64_t device_id);

std::tuple<int64_t, int64_t> mnnvl_get_granularity(
    int64_t device_id,
    int64_t buf_size,
    int64_t signal_pad_size,
    int64_t group_size,
    int64_t handle_type);

std::tuple<int64_t, int64_t> mnnvl_mem_create_and_export(
    int64_t device_id,
    int64_t alloc_size,
    int64_t handle_type,
    mnnvl_tensor& out_fabric_bytes);

int64_t mnnvl_mem_import(
    int64_t handle_type,
    const mnnvl_tensor& fabric_bytes,
    int64_t fd);

void mnnvl_mem_release(int64_t mem_handle);

std::tuple<int64_t, int64_t> mnnvl_map_unicast(
    int64_t device_id,
    const mnnvl_tensor& handles_i64,
    int64_t alloc_size,
    int64_t mc_granularity);

std::tuple<int64_t, int64_t> mnnvl_multicast_create_and_export(
    int64_t device_id,
    int64_t group_size,
    int64_t alloc_size,
    int64_t handle_type,
    mnnvl_tensor& out_fabric_bytes);

int64_t mnnvl_multicast_attach_and_bind(
    int64_t device_id,
    int64_t mc_handle,
    int64_t local_uc_handle,
    int64_t alloc_size,
    int64_t mc_granularity);

void mnnvl_lamport_init(
    int64_t device_id,
    int64_t local_uc_ptr,
    int64_t usable_bytes,
    int64_t signal_pad_offset,
    int64_t signal_pad_size);

void mnnvl_destroy_workspace(
    int64_t device_id,
    const mnnvl_tensor& uc_handles_i64,
    int64_t uc_base_ptr,
    int64_t uc_ptrs_dev,
    int64_t mc_handle,
    int64_t mc_ptr,
    int64_t alloc_size,
    int64_t group_size);
