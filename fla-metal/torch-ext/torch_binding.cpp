#include "torch_binding.h"
#include "registration.h"
#include <torch/library.h>

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "delta(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, "
      "Tensor initial, bool normalize, bool tensorops) -> (Tensor, Tensor)");
  ops.impl("delta", c10::DispatchKey::MPS, &fla::delta);
  ops.def("norm_gate(Tensor x, Tensor gate, Tensor weight, float eps, bool "
          "silu) -> Tensor");
  ops.impl("norm_gate", c10::DispatchKey::MPS, &fla::norm_gate);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
