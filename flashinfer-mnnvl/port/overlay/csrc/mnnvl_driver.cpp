// Self-contained CUDA Driver API (libcuda.so.1) helpers for MNNVL VMM & multicast
// workspace setup, resolved at runtime via dlopen/dlsym so the extension does not
// link against -lcuda or depend on cuda-python.

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

using mnnvl_tensor = torch::stable::Tensor;
using torch::headeronly::ScalarType;

namespace {

struct CudaDriverApi {
  using PfnCuInit = decltype(&::cuInit);
  using PfnCuDeviceGet = decltype(&::cuDeviceGet);
  using PfnCuDeviceGetAttribute = decltype(&::cuDeviceGetAttribute);
  using PfnCuDevicePrimaryCtxRetain = decltype(&::cuDevicePrimaryCtxRetain);
  using PfnCuCtxSetCurrent = decltype(&::cuCtxSetCurrent);
  using PfnCuCtxGetCurrent = decltype(&::cuCtxGetCurrent);
  using PfnCuCtxSynchronize = decltype(&::cuCtxSynchronize);
  using PfnCuGetErrorName = decltype(&::cuGetErrorName);
  using PfnCuMemGetAllocationGranularity = decltype(&::cuMemGetAllocationGranularity);
  using PfnCuMulticastGetGranularity = decltype(&::cuMulticastGetGranularity);
  using PfnCuMemCreate = decltype(&::cuMemCreate);
  using PfnCuMemRelease = decltype(&::cuMemRelease);
  using PfnCuMemExportToShareableHandle = decltype(&::cuMemExportToShareableHandle);
  using PfnCuMemImportFromShareableHandle = decltype(&::cuMemImportFromShareableHandle);
  using PfnCuMemAddressReserve = decltype(&::cuMemAddressReserve);
  using PfnCuMemAddressFree = decltype(&::cuMemAddressFree);
  using PfnCuMemMap = decltype(&::cuMemMap);
  using PfnCuMemUnmap = decltype(&::cuMemUnmap);
  using PfnCuMemSetAccess = decltype(&::cuMemSetAccess);
  using PfnCuMulticastCreate = decltype(&::cuMulticastCreate);
  using PfnCuMulticastAddDevice = decltype(&::cuMulticastAddDevice);
  using PfnCuMulticastBindMem = decltype(&::cuMulticastBindMem);
  using PfnCuMulticastUnbind = decltype(&::cuMulticastUnbind);

  PfnCuInit cuInit = nullptr;
  PfnCuDeviceGet cuDeviceGet = nullptr;
  PfnCuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
  PfnCuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
  PfnCuCtxSetCurrent cuCtxSetCurrent = nullptr;
  PfnCuCtxGetCurrent cuCtxGetCurrent = nullptr;
  PfnCuCtxSynchronize cuCtxSynchronize = nullptr;
  PfnCuGetErrorName cuGetErrorName = nullptr;

  PfnCuMemGetAllocationGranularity cuMemGetAllocationGranularity = nullptr;
  PfnCuMulticastGetGranularity cuMulticastGetGranularity = nullptr;
  PfnCuMemCreate cuMemCreate = nullptr;
  PfnCuMemRelease cuMemRelease = nullptr;
  PfnCuMemExportToShareableHandle cuMemExportToShareableHandle = nullptr;
  PfnCuMemImportFromShareableHandle cuMemImportFromShareableHandle = nullptr;
  PfnCuMemAddressReserve cuMemAddressReserve = nullptr;
  PfnCuMemAddressFree cuMemAddressFree = nullptr;
  PfnCuMemMap cuMemMap = nullptr;
  PfnCuMemUnmap cuMemUnmap = nullptr;
  PfnCuMemSetAccess cuMemSetAccess = nullptr;

  PfnCuMulticastCreate cuMulticastCreate = nullptr;
  PfnCuMulticastAddDevice cuMulticastAddDevice = nullptr;
  PfnCuMulticastBindMem cuMulticastBindMem = nullptr;
  PfnCuMulticastUnbind cuMulticastUnbind = nullptr;

  CUresult (*cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t) = nullptr;
  CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t) = nullptr;

  static const CudaDriverApi& get() {
    static CudaDriverApi api = load();
    return api;
  }

 private:
  template <typename T>
  static void load_sym(void* lib, T& fn, const char* name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    STD_TORCH_CHECK(fn != nullptr, "Failed to resolve CUDA driver symbol ", name);
  }

  static CudaDriverApi load() {
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib == nullptr) {
      lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    STD_TORCH_CHECK(lib != nullptr, "Failed to dlopen libcuda.so.1: ", dlerror());

    CudaDriverApi api;
    load_sym(lib, api.cuInit, "cuInit");
    api.cuInit(0);
    load_sym(lib, api.cuDeviceGet, "cuDeviceGet");
    load_sym(lib, api.cuDeviceGetAttribute, "cuDeviceGetAttribute");
    load_sym(lib, api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    load_sym(lib, api.cuCtxSetCurrent, "cuCtxSetCurrent");
    load_sym(lib, api.cuCtxGetCurrent, "cuCtxGetCurrent");
    load_sym(lib, api.cuCtxSynchronize, "cuCtxSynchronize");
    load_sym(lib, api.cuGetErrorName, "cuGetErrorName");

    load_sym(lib, api.cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity");
    load_sym(lib, api.cuMulticastGetGranularity, "cuMulticastGetGranularity");
    load_sym(lib, api.cuMemCreate, "cuMemCreate");
    load_sym(lib, api.cuMemRelease, "cuMemRelease");
    load_sym(lib, api.cuMemExportToShareableHandle, "cuMemExportToShareableHandle");
    load_sym(lib, api.cuMemImportFromShareableHandle, "cuMemImportFromShareableHandle");
    load_sym(lib, api.cuMemAddressReserve, "cuMemAddressReserve");
    load_sym(lib, api.cuMemAddressFree, "cuMemAddressFree");
    load_sym(lib, api.cuMemMap, "cuMemMap");
    load_sym(lib, api.cuMemUnmap, "cuMemUnmap");
    load_sym(lib, api.cuMemSetAccess, "cuMemSetAccess");

    load_sym(lib, api.cuMulticastCreate, "cuMulticastCreate");
    load_sym(lib, api.cuMulticastAddDevice, "cuMulticastAddDevice");
    load_sym(lib, api.cuMulticastBindMem, "cuMulticastBindMem");
    load_sym(lib, api.cuMulticastUnbind, "cuMulticastUnbind");

    load_sym(lib, api.cuMemsetD32_v2, "cuMemsetD32_v2");
    load_sym(lib, api.cuMemsetD8_v2, "cuMemsetD8_v2");
    return api;
  }
};

inline void check_cu(CUresult res, const char* call) {
  if (res != CUDA_SUCCESS) {
    const char* name = "<unknown>";
    CudaDriverApi::get().cuGetErrorName(res, &name);
    STD_TORCH_CHECK(false, call, " failed with CUDA driver error ", static_cast<int>(res), " (", name, ")");
  }
}

inline void ensure_device_context(int64_t device_id) {
  const auto& api = CudaDriverApi::get();
  CUdevice dev = 0;
  check_cu(api.cuDeviceGet(&dev, static_cast<int>(device_id)), "cuDeviceGet");
  CUcontext ctx = nullptr;
  check_cu(api.cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  check_cu(api.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  cudaError_t rt_err = cudaSetDevice(static_cast<int>(device_id));
  STD_TORCH_CHECK(rt_err == cudaSuccess, "cudaSetDevice failed: ", cudaGetErrorString(rt_err));
}

inline size_t round_up_size(size_t val, size_t gran) {
  return ((val + gran - 1) / gran) * gran;
}

inline CUmemAllocationHandleType to_handle_type(int64_t handle_type) {
  if (handle_type == static_cast<int64_t>(CU_MEM_HANDLE_TYPE_FABRIC)) {
    return CU_MEM_HANDLE_TYPE_FABRIC;
  }
  if (handle_type == static_cast<int64_t>(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
    return CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  }
  STD_TORCH_CHECK(false, "Unsupported MNNVL handle_type: ", handle_type);
}

inline CUmemAllocationProp make_alloc_prop(int64_t device_id, CUmemAllocationHandleType handle_type) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = handle_type;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = static_cast<int>(device_id);
  prop.allocFlags.gpuDirectRDMACapable = 1;
  return prop;
}

inline CUmemAccessDesc make_access_desc(int64_t device_id) {
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = static_cast<int>(device_id);
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return desc;
}

}  // namespace

bool mnnvl_is_multicast_supported(int64_t device_id) {
  const auto& api = CudaDriverApi::get();
  CUdevice dev = 0;
  if (api.cuDeviceGet(&dev, static_cast<int>(device_id)) != CUDA_SUCCESS) {
    return false;
  }
  int supported = 0;
  if (api.cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev) != CUDA_SUCCESS) {
    return false;
  }
  return supported != 0;
}

bool mnnvl_is_fabric_supported(int64_t device_id) {
  const auto& api = CudaDriverApi::get();
  CUdevice dev = 0;
  if (api.cuDeviceGet(&dev, static_cast<int>(device_id)) != CUDA_SUCCESS) {
    return false;
  }
  int supported = 0;
  if (api.cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev) != CUDA_SUCCESS) {
    return false;
  }
  return supported != 0;
}

std::tuple<int64_t, int64_t> mnnvl_get_granularity(
    int64_t device_id,
    int64_t buf_size,
    int64_t signal_pad_size,
    int64_t group_size,
    int64_t handle_type) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();
  auto htype = to_handle_type(handle_type);
  auto alloc_prop = make_alloc_prop(device_id, htype);

  size_t alloc_gran = 0;
  check_cu(
      api.cuMemGetAllocationGranularity(&alloc_gran, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
      "cuMemGetAllocationGranularity");
  size_t alloc_size = round_up_size(static_cast<size_t>(buf_size + signal_pad_size), alloc_gran);

  CUmulticastObjectProp mc_prop{};
  mc_prop.numDevices = static_cast<unsigned int>(group_size);
  mc_prop.size = alloc_size;
  mc_prop.handleTypes = static_cast<unsigned long long>(htype);

  size_t mc_gran = 0;
  check_cu(
      api.cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED),
      "cuMulticastGetGranularity");
  alloc_size = round_up_size(alloc_size, mc_gran);

  return std::make_tuple(static_cast<int64_t>(alloc_size), static_cast<int64_t>(mc_gran));
}

std::tuple<int64_t, int64_t> mnnvl_mem_create_and_export(
    int64_t device_id,
    int64_t alloc_size,
    int64_t handle_type,
    mnnvl_tensor& out_fabric_bytes) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();
  auto htype = to_handle_type(handle_type);
  auto alloc_prop = make_alloc_prop(device_id, htype);

  CUmemGenericAllocationHandle handle = 0;
  check_cu(api.cuMemCreate(&handle, static_cast<size_t>(alloc_size), &alloc_prop, 0), "cuMemCreate");

  if (htype == CU_MEM_HANDLE_TYPE_FABRIC) {
    STD_TORCH_CHECK(
        out_fabric_bytes.is_cpu() && out_fabric_bytes.scalar_type() == ScalarType::Byte &&
            out_fabric_bytes.numel() >= static_cast<int64_t>(sizeof(CUmemFabricHandle)),
        "out_fabric_bytes must be a uint8 CPU tensor of at least 64 bytes");
    CUmemFabricHandle fabric{};
    CUresult res = api.cuMemExportToShareableHandle(&fabric, handle, htype, 0);
    if (res != CUDA_SUCCESS) {
      api.cuMemRelease(handle);
      check_cu(res, "cuMemExportToShareableHandle(FABRIC)");
    }
    std::memcpy(out_fabric_bytes.data_ptr(), &fabric, sizeof(CUmemFabricHandle));
    return std::make_tuple(static_cast<int64_t>(handle), static_cast<int64_t>(-1));
  }

  int fd = -1;
  CUresult res = api.cuMemExportToShareableHandle(&fd, handle, htype, 0);
  if (res != CUDA_SUCCESS) {
    api.cuMemRelease(handle);
    check_cu(res, "cuMemExportToShareableHandle(POSIX_FD)");
  }
  return std::make_tuple(static_cast<int64_t>(handle), static_cast<int64_t>(fd));
}

int64_t mnnvl_mem_import(
    int64_t handle_type,
    const mnnvl_tensor& fabric_bytes,
    int64_t fd) {
  const auto& api = CudaDriverApi::get();
  auto htype = to_handle_type(handle_type);
  CUmemGenericAllocationHandle handle = 0;

  if (htype == CU_MEM_HANDLE_TYPE_FABRIC) {
    STD_TORCH_CHECK(
        fabric_bytes.is_cpu() && fabric_bytes.scalar_type() == ScalarType::Byte &&
            fabric_bytes.numel() >= static_cast<int64_t>(sizeof(CUmemFabricHandle)),
        "fabric_bytes must be a uint8 CPU tensor of at least 64 bytes");
    CUmemFabricHandle fabric{};
    std::memcpy(&fabric, fabric_bytes.const_data_ptr(), sizeof(CUmemFabricHandle));
    check_cu(
        api.cuMemImportFromShareableHandle(&handle, &fabric, htype),
        "cuMemImportFromShareableHandle(FABRIC)");
  } else {
    void* os_handle = reinterpret_cast<void*>(static_cast<uintptr_t>(static_cast<int>(fd)));
    check_cu(
        api.cuMemImportFromShareableHandle(&handle, os_handle, htype),
        "cuMemImportFromShareableHandle(POSIX_FD)");
  }
  return static_cast<int64_t>(handle);
}

void mnnvl_mem_release(int64_t mem_handle) {
  if (mem_handle == 0) {
    return;
  }
  const auto& api = CudaDriverApi::get();
  check_cu(api.cuMemRelease(static_cast<CUmemGenericAllocationHandle>(mem_handle)), "cuMemRelease");
}

std::tuple<int64_t, int64_t> mnnvl_map_unicast(
    int64_t device_id,
    const mnnvl_tensor& handles_i64,
    int64_t alloc_size,
    int64_t mc_granularity) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();
  STD_TORCH_CHECK(
      handles_i64.is_cpu() && handles_i64.scalar_type() == ScalarType::Long && handles_i64.dim() == 1,
      "handles_i64 must be a 1D int64 CPU tensor");

  int64_t const group_size = handles_i64.size(0);
  const int64_t* handles = static_cast<const int64_t*>(handles_i64.const_data_ptr());
  size_t const total_uc_size = static_cast<size_t>(alloc_size) * static_cast<size_t>(group_size);

  CUdeviceptr uc_base_ptr = 0;
  check_cu(
      api.cuMemAddressReserve(&uc_base_ptr, total_uc_size, static_cast<size_t>(mc_granularity), 0, 0),
      "cuMemAddressReserve(UC)");

  std::vector<uint64_t> uc_ptrs(static_cast<size_t>(group_size));
  for (int64_t i = 0; i < group_size; ++i) {
    CUdeviceptr ptr = uc_base_ptr + static_cast<size_t>(alloc_size) * static_cast<size_t>(i);
    uc_ptrs[static_cast<size_t>(i)] = static_cast<uint64_t>(ptr);
    check_cu(
        api.cuMemMap(
            ptr,
            static_cast<size_t>(alloc_size),
            0,
            static_cast<CUmemGenericAllocationHandle>(handles[i]),
            0),
        "cuMemMap(UC)");
  }

  CUmemAccessDesc access_desc = make_access_desc(device_id);
  check_cu(api.cuMemSetAccess(uc_base_ptr, total_uc_size, &access_desc, 1), "cuMemSetAccess(UC)");

  void* uc_ptrs_dev = nullptr;
  size_t const ptrs_bytes = uc_ptrs.size() * sizeof(uint64_t);
  cudaError_t err = cudaMalloc(&uc_ptrs_dev, ptrs_bytes);
  STD_TORCH_CHECK(err == cudaSuccess, "cudaMalloc(uc_ptrs_dev) failed: ", cudaGetErrorString(err));
  err = cudaMemcpy(uc_ptrs_dev, uc_ptrs.data(), ptrs_bytes, cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    cudaFree(uc_ptrs_dev);
    STD_TORCH_CHECK(false, "cudaMemcpy(uc_ptrs_dev) failed: ", cudaGetErrorString(err));
  }

  return std::make_tuple(
      static_cast<int64_t>(static_cast<uint64_t>(uc_base_ptr)),
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(uc_ptrs_dev)));
}

std::tuple<int64_t, int64_t> mnnvl_multicast_create_and_export(
    int64_t device_id,
    int64_t group_size,
    int64_t alloc_size,
    int64_t handle_type,
    mnnvl_tensor& out_fabric_bytes) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();
  auto htype = to_handle_type(handle_type);

  CUmulticastObjectProp mc_prop{};
  mc_prop.numDevices = static_cast<unsigned int>(group_size);
  mc_prop.size = static_cast<size_t>(alloc_size);
  mc_prop.handleTypes = static_cast<unsigned long long>(htype);

  CUmemGenericAllocationHandle mc_handle = 0;
  check_cu(api.cuMulticastCreate(&mc_handle, &mc_prop), "cuMulticastCreate");

  if (htype == CU_MEM_HANDLE_TYPE_FABRIC) {
    STD_TORCH_CHECK(
        out_fabric_bytes.is_cpu() && out_fabric_bytes.scalar_type() == ScalarType::Byte &&
            out_fabric_bytes.numel() >= static_cast<int64_t>(sizeof(CUmemFabricHandle)),
        "out_fabric_bytes must be a uint8 CPU tensor of at least 64 bytes");
    CUmemFabricHandle fabric{};
    CUresult res = api.cuMemExportToShareableHandle(&fabric, mc_handle, htype, 0);
    if (res != CUDA_SUCCESS) {
      api.cuMemRelease(mc_handle);
      check_cu(res, "cuMemExportToShareableHandle(MC FABRIC)");
    }
    std::memcpy(out_fabric_bytes.data_ptr(), &fabric, sizeof(CUmemFabricHandle));
    return std::make_tuple(static_cast<int64_t>(mc_handle), static_cast<int64_t>(-1));
  }

  int fd = -1;
  CUresult res = api.cuMemExportToShareableHandle(&fd, mc_handle, htype, 0);
  if (res != CUDA_SUCCESS) {
    api.cuMemRelease(mc_handle);
    check_cu(res, "cuMemExportToShareableHandle(MC POSIX_FD)");
  }
  return std::make_tuple(static_cast<int64_t>(mc_handle), static_cast<int64_t>(fd));
}

int64_t mnnvl_multicast_attach_and_bind(
    int64_t device_id,
    int64_t mc_handle,
    int64_t local_uc_handle,
    int64_t alloc_size,
    int64_t mc_granularity) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();

  CUdevice dev = 0;
  check_cu(api.cuDeviceGet(&dev, static_cast<int>(device_id)), "cuDeviceGet");
  auto mc_h = static_cast<CUmemGenericAllocationHandle>(mc_handle);
  auto uc_h = static_cast<CUmemGenericAllocationHandle>(local_uc_handle);

  check_cu(api.cuMulticastAddDevice(mc_h, dev), "cuMulticastAddDevice");

  CUdeviceptr mc_ptr = 0;
  check_cu(
      api.cuMemAddressReserve(&mc_ptr, static_cast<size_t>(alloc_size), static_cast<size_t>(mc_granularity), 0, 0),
      "cuMemAddressReserve(MC)");
  check_cu(api.cuMemMap(mc_ptr, static_cast<size_t>(alloc_size), 0, mc_h, 0), "cuMemMap(MC)");

  CUmemAccessDesc access_desc = make_access_desc(device_id);
  check_cu(api.cuMemSetAccess(mc_ptr, static_cast<size_t>(alloc_size), &access_desc, 1), "cuMemSetAccess(MC)");
  check_cu(
      api.cuMulticastBindMem(mc_h, 0, uc_h, 0, static_cast<size_t>(alloc_size), 0),
      "cuMulticastBindMem");

  return static_cast<int64_t>(static_cast<uint64_t>(mc_ptr));
}

void mnnvl_lamport_init(
    int64_t device_id,
    int64_t local_uc_ptr,
    int64_t usable_bytes,
    int64_t signal_pad_offset,
    int64_t signal_pad_size) {
  ensure_device_context(device_id);
  const auto& api = CudaDriverApi::get();
  CUdeviceptr base = static_cast<CUdeviceptr>(static_cast<uint64_t>(local_uc_ptr));

  // Initialize Lamport buffer to -0.0f (0x80000000) and zero the signal pad.
  check_cu(
      api.cuMemsetD32_v2(base, 0x80000000u, static_cast<size_t>(usable_bytes) / 4),
      "cuMemsetD32_v2(lamport)");
  if (signal_pad_size > 0) {
    check_cu(
        api.cuMemsetD8_v2(base + static_cast<size_t>(signal_pad_offset), 0, static_cast<size_t>(signal_pad_size)),
        "cuMemsetD8_v2(signal_pad)");
  }
  check_cu(api.cuCtxSynchronize(), "cuCtxSynchronize");
}

void mnnvl_destroy_workspace(
    int64_t device_id,
    const mnnvl_tensor& uc_handles_i64,
    int64_t uc_base_ptr,
    int64_t uc_ptrs_dev,
    int64_t mc_handle,
    int64_t mc_ptr,
    int64_t alloc_size,
    int64_t group_size) {
  const auto& api = CudaDriverApi::get();
  CUcontext ctx = nullptr;
  if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    return;
  }

  if (uc_ptrs_dev != 0) {
    cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(uc_ptrs_dev)));
  }

  if (mc_handle != 0) {
    if (mc_ptr != 0) {
      CUdevice dev = 0;
      if (api.cuDeviceGet(&dev, static_cast<int>(device_id)) == CUDA_SUCCESS) {
        api.cuMulticastUnbind(
            static_cast<CUmemGenericAllocationHandle>(mc_handle),
            dev,
            0,
            static_cast<size_t>(alloc_size));
      }
      api.cuMemUnmap(static_cast<CUdeviceptr>(static_cast<uint64_t>(mc_ptr)), static_cast<size_t>(alloc_size));
      api.cuMemAddressFree(static_cast<CUdeviceptr>(static_cast<uint64_t>(mc_ptr)), static_cast<size_t>(alloc_size));
    }
    api.cuMemRelease(static_cast<CUmemGenericAllocationHandle>(mc_handle));
  } else if (mc_ptr != 0) {
    api.cuMemAddressFree(static_cast<CUdeviceptr>(static_cast<uint64_t>(mc_ptr)), static_cast<size_t>(alloc_size));
  }

  if (uc_handles_i64.is_cpu() && uc_handles_i64.scalar_type() == ScalarType::Long && uc_handles_i64.dim() == 1) {
    const int64_t* handles = static_cast<const int64_t*>(uc_handles_i64.const_data_ptr());
    int64_t const n = uc_handles_i64.size(0);
    for (int64_t i = 0; i < n; ++i) {
      if (uc_base_ptr != 0) {
        CUdeviceptr ptr = static_cast<CUdeviceptr>(static_cast<uint64_t>(uc_base_ptr)) +
                          static_cast<size_t>(alloc_size) * static_cast<size_t>(i);
        api.cuMemUnmap(ptr, static_cast<size_t>(alloc_size));
      }
      if (handles[i] != 0) {
        api.cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handles[i]));
      }
    }
  }

  if (uc_base_ptr != 0 && group_size > 0) {
    api.cuMemAddressFree(
        static_cast<CUdeviceptr>(static_cast<uint64_t>(uc_base_ptr)),
        static_cast<size_t>(alloc_size) * static_cast<size_t>(group_size));
  }
}
