#pragma once
#include <ATen/core/Tensor.h>

namespace fla {
// Scalars occupy one 32-bit Metal buffer slot each, after the tensors.
void encode(const char *name, int64_t threads, at::TensorList buffers,
            at::IntArrayRef scalars);
} // namespace fla
