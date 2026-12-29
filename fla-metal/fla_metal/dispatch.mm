#include "common.h"
#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>
#import <Metal/Metal.h>
#include <mutex>
#include <unordered_map>

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#include <dlfcn.h>
#endif

namespace fla {
namespace {
id<MTLLibrary> load_library(id<MTLDevice> device) {
  NSError *error = nil;
#ifdef EMBEDDED_METALLIB_HEADER
  auto lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
#else
  // Local builds place the library beside this extension. Resolve it per
  // variant so two versions can coexist in the same Python process.
  Dl_info info;
  TORCH_CHECK(dladdr(reinterpret_cast<const void *>(&load_library), &info),
              "Cannot locate fla-metal extension");
  auto dir = [[NSString stringWithUTF8String:info.dli_fname]
      stringByDeletingLastPathComponent];
  auto url = [NSURL
      fileURLWithPath:[dir stringByAppendingPathComponent:@"fla.metallib"]];
  auto lib = [device newLibraryWithURL:url error:&error];
#endif
  TORCH_CHECK(lib, "Cannot load fla-metal library: ",
              error.localizedDescription.UTF8String);
  return lib;
}

id<MTLComputePipelineState> pipeline(const char *name) {
  static auto device = at::mps::MPSDevice::getInstance()->device();
  static auto library = load_library(device);
  static std::mutex mutex;
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(name);
  if (it != cache.end())
    return it->second;
  auto fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
  TORCH_CHECK(fn, "Missing fla-metal shader: ", name);
  NSError *error = nil;
  auto pso = [device newComputePipelineStateWithFunction:fn error:&error];
  [fn release];
  TORCH_CHECK(pso, "Cannot create ", name, ": ",
              error.localizedDescription.UTF8String);
  TORCH_CHECK(pso.threadExecutionWidth == 32 &&
                  pso.maxTotalThreadsPerThreadgroup >= 128,
              "Unsupported threadgroup size for ", name);
  cache.emplace(name, pso);
  return pso;
}
} // namespace

void encode(const char *name, int64_t threads, at::TensorList buffers,
            at::IntArrayRef scalars) {
  TORCH_CHECK(threads > 0 && threads <= UINT32_MAX, "Invalid grid for ", name);
  @autoreleasepool {
    auto pso = pipeline(name);
    auto stream = at::mps::getCurrentMPSStream();
    dispatch_sync(stream->queue(), ^{
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      NSUInteger idx = 0;
      for (const auto &t : buffers) {
        auto data = const_cast<void *>(t.storage().data());
        [enc setBuffer:(__bridge id<MTLBuffer>)data
                offset:t.storage_offset() * t.element_size()
               atIndex:idx++];
      }
      for (uint32_t value : scalars) {
        [enc setBytes:&value length:sizeof(value) atIndex:idx++];
      }
      [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
  }
}
} // namespace fla
