#pragma once
#include <ATen/ATen.h>

namespace fla {
std::tuple<at::Tensor, at::Tensor>
delta(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
      const at::Tensor &g, const at::Tensor &beta, const at::Tensor &initial,
      bool normalize, bool tensorops);

at::Tensor norm_gate(const at::Tensor &x, const at::Tensor &gate,
                     const at::Tensor &weight, double eps, bool silu);
} // namespace fla
