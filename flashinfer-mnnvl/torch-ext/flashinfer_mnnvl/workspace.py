# SPDX-FileCopyrightText: Copyright (c) 2025 FlashInfer team & HuggingFace Team.
# SPDX-License-Identifier: Apache-2.0
"""MNNVL multicast workspace management and functional all-reduce entry points."""

from __future__ import annotations

import functools
import logging
import math
import os
import socket
import sys
from enum import Enum

import torch
import torch.distributed as dist

from ._ops import ops
from .fd_exchange import broadcast_fd, exchange_fds


logger = logging.getLogger(__name__)

# Matches CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR (0x1) and CU_MEM_HANDLE_TYPE_FABRIC (0x8).
_POSIX_FD_HANDLE = 0x1
_FABRIC_HANDLE = 0x8

# Matches kSIGNAL_PAD_SIZE and MNNVL_ONE_SHOT_THRESHOLD in FlashInfer v0.7.7.
_SIGNAL_PAD_SIZE = 2048
_SIGNAL_PAD_ALIGNMENT = 16
MNNVL_ONE_SHOT_THRESHOLD = 64 * 1024 * 8 * 2


def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def is_multicast_supported(device_id: int | None = None) -> bool:
    """Return True if the CUDA device supports NVLink switch multicast."""
    if not torch.cuda.is_available():
        return False
    if device_id is None:
        device_id = torch.cuda.current_device()
    return bool(ops.mnnvl_is_multicast_supported(int(device_id)))


class MNNVLAllreduceFusionStrategy(Enum):
    ONESHOT = 0
    TWOSHOT = 1
    AUTO = 99

    @staticmethod
    def select_strategy(
        tp_size: int, num_tokens: int, hidden_dim: int, dtype: torch.dtype
    ) -> "MNNVLAllreduceFusionStrategy":
        elem_size = torch.empty((), dtype=dtype).element_size()
        if num_tokens * hidden_dim * tp_size * elem_size <= MNNVL_ONE_SHOT_THRESHOLD:
            return MNNVLAllreduceFusionStrategy.ONESHOT
        return MNNVLAllreduceFusionStrategy.TWOSHOT


def _choose_handle_type(cpu_group, device_id: int) -> tuple[int, bool]:
    local_fabric = bool(ops.mnnvl_is_fabric_supported(device_id))
    world_size = dist.get_world_size(cpu_group)
    gathered: list[tuple[str, bool]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(
        gathered, (socket.gethostname(), local_fabric), group=cpu_group
    )
    single_host = len({host for host, _ in gathered}) == 1
    if all(ok for _, ok in gathered):
        return _FABRIC_HANDLE, single_host
    if single_host:
        return _POSIX_FD_HANDLE, True
    raise RuntimeError(
        "[MNNVL] Multi-node MNNVL requires CU_MEM_HANDLE_TYPE_FABRIC support on every rank "
        "(ensure nvidia-imex and /dev/nvidia-caps-imex-channels/channel0 are configured)."
    )


def _create_and_import_uc_handles(
    cpu_group,
    device_id: int,
    buf_size: int,
    group_size: int,
    handle_type: int,
) -> tuple[list[int] | None, int, int, list[str | None]]:
    rank = dist.get_rank(cpu_group)
    alloc_size, mc_gran = ops.mnnvl_get_granularity(
        device_id, buf_size, _SIGNAL_PAD_SIZE, group_size, handle_type
    )

    fabric_buf = torch.zeros(64, dtype=torch.uint8, device="cpu")
    local_handle = 0
    local_fd = -1
    error: str | None = None
    try:
        local_handle, local_fd = ops.mnnvl_mem_create_and_export(
            device_id, alloc_size, handle_type, fabric_buf
        )
    except Exception as exc:
        error = str(exc)

    errors: list[str | None] = [None] * group_size
    dist.all_gather_object(errors, error, group=cpu_group)
    if any(errors):
        if local_fd >= 0:
            os.close(local_fd)
        if local_handle:
            ops.mnnvl_mem_release(local_handle)
        return None, alloc_size, mc_gran, errors

    if handle_type == _FABRIC_HANDLE:
        shareable: list[bytes] = [None] * group_size  # type: ignore[list-item]
        dist.all_gather_object(shareable, bytes(fabric_buf.tolist()), group=cpu_group)
    else:
        try:
            shareable_fds = exchange_fds(cpu_group, local_fd)
        except BaseException:
            os.close(local_fd)
            ops.mnnvl_mem_release(local_handle)
            raise

    handles: list[int] = [0] * group_size
    handles[rank] = local_handle
    import_error: str | None = None
    try:
        for peer in range(group_size):
            if peer == rank:
                continue
            try:
                if handle_type == _FABRIC_HANDLE:
                    peer_buf = torch.tensor(
                        list(shareable[peer]), dtype=torch.uint8, device="cpu"
                    )
                    handles[peer] = int(ops.mnnvl_mem_import(handle_type, peer_buf, -1))
                else:
                    handles[peer] = int(
                        ops.mnnvl_mem_import(
                            handle_type, fabric_buf, shareable_fds[peer]
                        )
                    )
            except Exception as exc:
                import_error = f"import from rank {peer} failed: {exc}"
                break
    finally:
        if handle_type == _POSIX_FD_HANDLE:
            for fd in shareable_fds:
                os.close(fd)

    import_errors: list[str | None] = [None] * group_size
    dist.all_gather_object(import_errors, import_error, group=cpu_group)
    if any(import_errors):
        for h in handles:
            if h:
                ops.mnnvl_mem_release(h)
        return None, alloc_size, mc_gran, import_errors

    return handles, alloc_size, mc_gran, import_errors


class MNNVLWorkspace:
    """Manages an NVLink multicast + Lamport workspace across a torch.distributed process group."""

    NUM_LAMPORT_BUFFERS = 3
    TWOSHOT_NUM_STAGES = 2
    PACKED_ALIGNMENT_BYTES = 16

    def __init__(
        self,
        cpu_group,
        *,
        max_num_tokens: int | None = None,
        hidden_dim: int | None = None,
        dtype: torch.dtype | None = None,
        buffer_size_in_bytes: int | None = None,
        device: torch.device | None = None,
    ):
        self.tp_size = dist.get_world_size(cpu_group)
        self.rank = dist.get_rank(cpu_group)
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.device_id = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        self._destroyed = False

        if not is_multicast_supported(self.device_id):
            raise RuntimeError(
                f"CUDA device {self.device_id} does not support NVLink multicast (requires SM90+ with NVLink)."
            )

        if buffer_size_in_bytes is None:
            if max_num_tokens is None or hidden_dim is None or dtype is None:
                raise ValueError(
                    "max_num_tokens, hidden_dim, and dtype must be provided when buffer_size_in_bytes is None."
                )
            elem_size = torch.empty((), dtype=dtype).element_size()
            oneshot_max_tokens = min(
                MNNVL_ONE_SHOT_THRESHOLD // (self.tp_size * elem_size * hidden_dim),
                max_num_tokens,
            )
            oneshot_bytes = self.get_required_buffer_size_bytes(
                self.tp_size,
                oneshot_max_tokens,
                hidden_dim,
                dtype,
                MNNVLAllreduceFusionStrategy.ONESHOT,
            )
            twoshot_bytes = self.get_required_buffer_size_bytes(
                self.tp_size,
                max_num_tokens,
                hidden_dim,
                dtype,
                MNNVLAllreduceFusionStrategy.TWOSHOT,
            )
            buffer_size_in_bytes = max(oneshot_bytes, twoshot_bytes)

        buffer_alignment = self.TWOSHOT_NUM_STAGES * self.PACKED_ALIGNMENT_BYTES
        buffer_size_in_bytes = _round_up(
            max(buffer_size_in_bytes, buffer_alignment), buffer_alignment
        )
        if buffer_size_in_bytes > (2**32 - 1):
            raise ValueError(
                f"Requested buffer_size_in_bytes ({buffer_size_in_bytes}) exceeds UINT32_MAX."
            )

        requested_workspace_size = buffer_size_in_bytes * self.NUM_LAMPORT_BUFFERS

        handle_type, single_host = _choose_handle_type(cpu_group, self.device_id)
        uc_handles, alloc_size, mc_gran, errors = _create_and_import_uc_handles(
            cpu_group,
            self.device_id,
            requested_workspace_size,
            self.tp_size,
            handle_type,
        )
        if uc_handles is None and handle_type == _FABRIC_HANDLE and single_host:
            logger.warning(
                "[MNNVL] FABRIC handle allocation failed on single host (%s); falling back to POSIX file descriptors.",
                "; ".join(e for e in errors if e),
            )
            handle_type = _POSIX_FD_HANDLE
            uc_handles, alloc_size, mc_gran, errors = _create_and_import_uc_handles(
                cpu_group,
                self.device_id,
                requested_workspace_size,
                self.tp_size,
                handle_type,
            )
        if uc_handles is None:
            raise RuntimeError(
                "[MNNVL] Failed to allocate/import MNNVL buffers: "
                + "; ".join(e for e in errors if e)
            )

        self._handle_type = handle_type
        self._alloc_size = int(alloc_size)
        self._uc_handles_t = torch.tensor(uc_handles, dtype=torch.int64, device="cpu")
        self._uc_base_ptr = 0
        self.uc_ptrs_dev = 0
        self._mc_handle = 0
        self.mc_ptr = 0

        try:
            uc_base_ptr, uc_ptrs_dev = ops.mnnvl_map_unicast(
                self.device_id, self._uc_handles_t, self._alloc_size, int(mc_gran)
            )
            self._uc_base_ptr = int(uc_base_ptr)
            self.uc_ptrs_dev = int(uc_ptrs_dev)
            self.uc_ptr_local = self._uc_base_ptr + self._alloc_size * self.rank

            # Create and exchange multicast handle from group-local rank 0.
            mc_fabric_buf = torch.zeros(64, dtype=torch.uint8, device="cpu")
            mc_fd = -1
            if self.rank == 0:
                mc_h, mc_fd = ops.mnnvl_multicast_create_and_export(
                    self.device_id,
                    self.tp_size,
                    self._alloc_size,
                    handle_type,
                    mc_fabric_buf,
                )
                self._mc_handle = int(mc_h)

            if handle_type == _FABRIC_HANDLE:
                bcast_list = [bytes(mc_fabric_buf.tolist()) if self.rank == 0 else None]
                global_root = dist.get_global_rank(cpu_group, 0)
                dist.broadcast_object_list(bcast_list, src=global_root, group=cpu_group)
                if self.rank != 0:
                    peer_mc_buf = torch.tensor(
                        list(bcast_list[0]), dtype=torch.uint8, device="cpu"
                    )
                    self._mc_handle = int(
                        ops.mnnvl_mem_import(handle_type, peer_mc_buf, -1)
                    )
            else:
                recv_fd = broadcast_fd(
                    cpu_group, mc_fd if self.rank == 0 else None, root=0
                )
                try:
                    if self.rank != 0:
                        self._mc_handle = int(
                            ops.mnnvl_mem_import(handle_type, mc_fabric_buf, recv_fd)
                        )
                finally:
                    os.close(recv_fd)

            self.mc_ptr = int(
                ops.mnnvl_multicast_attach_and_bind(
                    self.device_id,
                    self._mc_handle,
                    int(uc_handles[self.rank]),
                    self._alloc_size,
                    int(mc_gran),
                )
            )
            if not self.mc_ptr:
                raise RuntimeError("Multicast pointer is null after bind.")

            usable_size = self._alloc_size - _SIGNAL_PAD_SIZE
            self.buffer_size_bytes = (
                usable_size
                // self.NUM_LAMPORT_BUFFERS
                // buffer_alignment
                * buffer_alignment
            )
            self.workspace_size_bytes = (
                self.buffer_size_bytes * self.NUM_LAMPORT_BUFFERS
            )
            signal_pad_offset = _round_up(usable_size, _SIGNAL_PAD_ALIGNMENT)
            if signal_pad_offset + _SIGNAL_PAD_SIZE > self._alloc_size:
                signal_pad_offset = self._alloc_size - _SIGNAL_PAD_SIZE

            ops.mnnvl_lamport_init(
                self.device_id,
                self.uc_ptr_local,
                usable_size,
                signal_pad_offset,
                _SIGNAL_PAD_SIZE,
            )
            torch.cuda.synchronize(self.device)
            dist.barrier(group=cpu_group)

            # Layout: [cur idx, dirty idx, bytes per buffer, dirty num stages, numBytesToClear[4], access count ptr]
            self.buffer_flags = torch.tensor(
                [0, 2, self.buffer_size_bytes, 0, 0, 0, 0, 0, 0],
                dtype=torch.uint32,
                device=self.device,
            )
        except BaseException:
            self.destroy()
            raise

    @functools.cache
    def is_buffer_size_sufficient(
        self,
        tp_size: int,
        num_tokens: int,
        hidden_dim: int,
        dtype: torch.dtype,
        strategy: MNNVLAllreduceFusionStrategy = MNNVLAllreduceFusionStrategy.AUTO,
    ) -> bool:
        required = self.get_required_buffer_size_bytes(
            tp_size, num_tokens, hidden_dim, dtype, strategy
        )
        return required <= self.buffer_size_bytes

    @staticmethod
    @functools.cache
    def get_required_buffer_size_bytes(
        tp_size: int,
        num_tokens: int,
        hidden_dim: int,
        dtype: torch.dtype,
        strategy: MNNVLAllreduceFusionStrategy = MNNVLAllreduceFusionStrategy.AUTO,
    ) -> int:
        elem_size = torch.empty((), dtype=dtype).element_size()
        if strategy == MNNVLAllreduceFusionStrategy.AUTO:
            strategy = MNNVLAllreduceFusionStrategy.select_strategy(
                tp_size, num_tokens, hidden_dim, dtype
            )
        if strategy == MNNVLAllreduceFusionStrategy.ONESHOT:
            return num_tokens * hidden_dim * tp_size * elem_size
        return 2 * math.ceil(num_tokens / tp_size) * tp_size * hidden_dim * elem_size

    def destroy(self) -> None:
        if getattr(self, "_destroyed", True):
            return
        self._destroyed = True
        if sys.is_finalizing():
            return
        ops.mnnvl_destroy_workspace(
            self.device_id,
            self._uc_handles_t,
            self._uc_base_ptr,
            self.uc_ptrs_dev,
            self._mc_handle,
            self.mc_ptr,
            self._alloc_size,
            self.tp_size,
        )
        self._uc_base_ptr = 0
        self.uc_ptrs_dev = 0
        self._mc_handle = 0
        self.mc_ptr = 0
        if hasattr(self, "buffer_flags"):
            del self.buffer_flags

    def __del__(self) -> None:
        self.destroy()


def trtllm_mnnvl_allreduce(
    input: torch.Tensor,
    workspace: MNNVLWorkspace,
    launch_with_pdl: bool = True,
    output: torch.Tensor | None = None,
    strategy: MNNVLAllreduceFusionStrategy = MNNVLAllreduceFusionStrategy.AUTO,
) -> torch.Tensor:
    """Perform an MNNVL all-reduce sum across tensor-parallel ranks on a 2D `[num_tokens, hidden_dim]` tensor."""
    if input.ndim != 2:
        raise ValueError(
            f"Expected 2D input tensor, got {input.ndim}D with shape {tuple(input.shape)}."
        )
    if output is None:
        output = torch.empty_like(input)
    elif output.ndim != 2 or output.shape != input.shape:
        raise ValueError(
            f"Expected 2D output tensor matching {tuple(input.shape)}, got {tuple(output.shape)}."
        )

    if strategy == MNNVLAllreduceFusionStrategy.AUTO:
        strategy = MNNVLAllreduceFusionStrategy.select_strategy(
            workspace.tp_size, input.shape[0], input.shape[1], input.dtype
        )
    if not workspace.is_buffer_size_sufficient(
        workspace.tp_size, input.shape[0], input.shape[1], input.dtype, strategy
    ):
        required = workspace.get_required_buffer_size_bytes(
            workspace.tp_size, input.shape[0], input.shape[1], input.dtype, strategy
        )
        raise ValueError(
            f"Workspace buffer ({workspace.buffer_size_bytes} bytes) is smaller than required ({required} bytes)."
        )

    ops.trtllm_mnnvl_allreduce_fusion(
        input,
        workspace.mc_ptr,
        workspace.uc_ptrs_dev,
        workspace.uc_ptr_local,
        workspace.buffer_flags,
        workspace.tp_size,
        workspace.rank,
        False,
        launch_with_pdl,
        strategy == MNNVLAllreduceFusionStrategy.ONESHOT,
        output,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return output


def trtllm_mnnvl_fused_allreduce_add_rmsnorm(
    input: torch.Tensor,
    residual_in: torch.Tensor,
    gamma: torch.Tensor,
    workspace: MNNVLWorkspace,
    epsilon: float | None = None,
    output: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    launch_with_pdl: bool = True,
    strategy: MNNVLAllreduceFusionStrategy = MNNVLAllreduceFusionStrategy.AUTO,
    weight_bias: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform fused MNNVL AllReduce + Residual Add + RMSNorm on 2D `[num_tokens, hidden_dim]` tensors."""
    if epsilon is None:
        epsilon = float(torch.finfo(input.dtype).eps)
    if input.ndim != 2 or residual_in.ndim != 2 or residual_in.shape != input.shape:
        raise ValueError(
            "input and residual_in must be 2D tensors with identical shapes."
        )
    if gamma.numel() != input.shape[1]:
        raise ValueError(
            f"gamma numel ({gamma.numel()}) must match hidden_dim ({input.shape[1]})."
        )

    if output is None:
        output = torch.empty_like(input)
    if residual_out is None:
        residual_out = torch.empty_like(residual_in)

    if strategy == MNNVLAllreduceFusionStrategy.AUTO:
        strategy = MNNVLAllreduceFusionStrategy.select_strategy(
            workspace.tp_size, input.shape[0], input.shape[1], input.dtype
        )
    if not workspace.is_buffer_size_sufficient(
        workspace.tp_size, input.shape[0], input.shape[1], input.dtype, strategy
    ):
        required = workspace.get_required_buffer_size_bytes(
            workspace.tp_size, input.shape[0], input.shape[1], input.dtype, strategy
        )
        raise ValueError(
            f"Workspace buffer ({workspace.buffer_size_bytes} bytes) is smaller than required ({required} bytes)."
        )

    ops.trtllm_mnnvl_allreduce_fusion(
        input,
        workspace.mc_ptr,
        workspace.uc_ptrs_dev,
        workspace.uc_ptr_local,
        workspace.buffer_flags,
        workspace.tp_size,
        workspace.rank,
        True,
        launch_with_pdl,
        strategy == MNNVLAllreduceFusionStrategy.ONESHOT,
        output,
        residual_out,
        residual_in,
        gamma,
        float(epsilon),
        float(weight_bias),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return output, residual_out
