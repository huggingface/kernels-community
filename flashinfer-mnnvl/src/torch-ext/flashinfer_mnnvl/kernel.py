# SPDX-FileCopyrightText: Copyright (c) 2026 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`CommsManager`-compatible MNNVL all-reduce kernel adapter."""

from __future__ import annotations

import atexit

import torch
import torch.distributed as dist

from .workspace import MNNVLWorkspace, trtllm_mnnvl_allreduce


_MNNVL_WORLD_SIZES = frozenset({2, 4, 8, 16, 32, 64})
_MNNVL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class AllReduceKernel:
    """Fast-path inference all-reduce via FlashInfer MNNVL multicast workspace.

    Implements the `transformers` `CommsManager` Hub kernel contract:
    - `__init__(process_group, *, model=None, ...)`
    - `__call__(tensor, _process_group=None) -> Tensor | None` (`None` falls back to `torch.distributed`)
    - `destroy() -> None`
    """

    def __init__(
        self,
        process_group,
        *,
        model=None,
        hidden_size: int | None = None,
        dtype: torch.dtype | None = None,
        max_bytes: int = 64 * 1024 * 1024,
        launch_with_pdl: bool = True,
        device: torch.device | None = None,
        **_kwargs,
    ):
        if hidden_size is None and model is not None:
            config = getattr(model, "config", None)
            text_config = (
                config.get_text_config()
                if hasattr(config, "get_text_config")
                else config
            )
            hidden_size = getattr(text_config, "hidden_size", None)
        if dtype is None:
            model_dtype = getattr(model, "dtype", None) if model is not None else None
            if model_dtype is None and model is not None:
                config = getattr(model, "config", None)
                text_config = (
                    config.get_text_config()
                    if hasattr(config, "get_text_config")
                    else config
                )
                model_dtype = getattr(text_config, "dtype", None)
            dtype = (
                model_dtype if isinstance(model_dtype, torch.dtype) else torch.bfloat16
            )

        if hidden_size is None:
            raise ValueError(
                "FlashInfer MNNVL AllReduceKernel requires `hidden_size` (or a `model` with config.hidden_size)."
            )

        world_size = dist.get_world_size(process_group)
        if world_size not in _MNNVL_WORLD_SIZES:
            raise ValueError(
                f"FlashInfer MNNVL supports world sizes {sorted(_MNNVL_WORLD_SIZES)}, got {world_size}."
            )
        if dtype not in _MNNVL_DTYPES:
            raise ValueError(
                f"FlashInfer MNNVL supports dtypes {_MNNVL_DTYPES}, got {dtype}."
            )
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        if (hidden_size * elem_bytes) % 16 != 0:
            raise ValueError(
                "FlashInfer MNNVL requires `hidden_size * element_size` to be 16-byte aligned."
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInfer MNNVL AllReduceKernel must be initialized outside CUDA graph capture."
            )

        self.group = process_group
        self.group_name = process_group.group_name
        self.world_size = world_size
        self.max_bytes = max_bytes
        self.launch_with_pdl = launch_with_pdl
        self.device = device or torch.device("cuda", torch.cuda.current_device())

        # Exchange IPC / multicast handles over a dedicated Gloo CPU group.
        self._cpu_group = dist.new_group(
            ranks=dist.get_process_group_ranks(process_group), backend="gloo"
        )
        max_tokens = max(1, max_bytes // (hidden_size * elem_bytes))
        self._workspace: MNNVLWorkspace | None = MNNVLWorkspace(
            self._cpu_group,
            max_num_tokens=max_tokens,
            hidden_dim=hidden_size,
            dtype=dtype,
            device=self.device,
        )
        atexit.register(self.destroy)

    def __call__(self, tensor: torch.Tensor, process_group=None) -> torch.Tensor | None:
        if (
            self._workspace is None
            or torch.is_grad_enabled()
            or tensor.device != self.device
            or tensor.dim() < 2
            or not tensor.is_contiguous()
            or tensor.dtype not in _MNNVL_DTYPES
            or tensor.numel() == 0
            or (process_group is not None and process_group is not self.group)
        ):
            return None

        hidden = tensor.shape[-1]
        if (hidden * tensor.element_size()) % 16 != 0:
            return None
        rows = tensor.numel() // hidden
        if not self._workspace.is_buffer_size_sufficient(
            tp_size=self.world_size,
            num_tokens=rows,
            hidden_dim=hidden,
            dtype=tensor.dtype,
        ):
            return None

        x2d = tensor.view(-1, hidden)
        out = trtllm_mnnvl_allreduce(
            x2d, self._workspace, launch_with_pdl=self.launch_with_pdl
        )
        return out.view(tensor.shape)

    def destroy(self) -> None:
        atexit.unregister(self.destroy)
        workspace = getattr(self, "_workspace", None)
        self._workspace = None
        if workspace is not None:
            workspace.destroy()


FlashInferMNNVLAllReduce = AllReduceKernel
