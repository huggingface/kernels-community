# Copyright 2024 Databricks
# SPDX-License-Identifier: Apache-2.0

# try:
#     import stk
# except ImportError:
#     import warnings
#     warnings.warn(
#         'Please add `stanford-stk` if megablocks/_layers/gelu.py is needed.',
#     )

from .. import stk

import torch
import torch.nn.functional as F


def _gelu_backward_inplace(g, x):
    # Fused tanh-GELU derivative, written into `g` (this was a
    # `torch.jit.script` function, but TorchScript is gone in Torch 2.16).
    return torch.ops.aten.gelu_backward.grad_input(g, x, approximate='tanh', grad_input=g)


def gelu_backward_(grad: stk.Matrix, x: stk.Matrix):
    # NOTE: The two sparse matrices must have the same topology.
    if isinstance(grad, stk.Matrix) and isinstance(x, stk.Matrix):
        return stk.Matrix(
            x.size(),
            _gelu_backward_inplace(grad.data, x.data),
            x.row_indices,
            x.column_indices,
            x.offsets,
            x.column_indices_t,
            x.offsets_t,
            x.block_offsets_t,
        )
    return _gelu_backward_inplace(grad, x)


def gelu(x: stk.Matrix):
    assert isinstance(x, stk.Matrix)
    return stk.Matrix(
        x.size(),
        F.gelu(x.data, approximate='tanh'),
        x.row_indices,
        x.column_indices,
        x.offsets,
        x.column_indices_t,
        x.offsets_t,
        x.block_offsets_t,
    )
