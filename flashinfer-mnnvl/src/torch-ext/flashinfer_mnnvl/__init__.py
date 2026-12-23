# SPDX-FileCopyrightText: Copyright (c) 2026 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from .kernel import AllReduceKernel, FlashInferMNNVLAllReduce
from .workspace import (
    MNNVL_ONE_SHOT_THRESHOLD,
    MNNVLAllreduceFusionStrategy,
    MNNVLWorkspace,
    is_multicast_supported,
    trtllm_mnnvl_allreduce,
    trtllm_mnnvl_fused_allreduce_add_rmsnorm,
)


__version__ = "0.7.7"

__all__ = [
    "AllReduceKernel",
    "FlashInferMNNVLAllReduce",
    "MNNVLAllreduceFusionStrategy",
    "MNNVLWorkspace",
    "MNNVL_ONE_SHOT_THRESHOLD",
    "__version__",
    "is_multicast_supported",
    "trtllm_mnnvl_allreduce",
    "trtllm_mnnvl_fused_allreduce_add_rmsnorm",
]
