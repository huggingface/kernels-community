# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""File-descriptor exchange across local ranks over AF_UNIX sockets (SCM_RIGHTS)."""

from __future__ import annotations

import array
import contextlib
import os
import socket
import tempfile
import threading
import time
from collections.abc import Iterable


_FD_ITEMSIZE = array.array("i").itemsize
_TIMEOUT_S = 30.0


def _fd_ancillary(fd: int):
    return ((socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd])),)


def _extract_fd(ancdata) -> int | None:
    fds = array.array("i")
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            trim = len(cmsg_data) - (len(cmsg_data) % fds.itemsize)
            fds.frombytes(cmsg_data[:trim])
    return fds[0] if fds else None


def _send_fd_stream(sock: socket.socket, fd: int) -> None:
    sock.sendmsg([b"\x00"], _fd_ancillary(fd))


def _recv_fd_stream(conn: socket.socket) -> int | None:
    _, ancdata, _, _ = conn.recvmsg(1, socket.CMSG_SPACE(_FD_ITEMSIZE))
    return _extract_fd(ancdata)


def _connect_with_retry(path: str, timeout: float) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.monotonic() + timeout
    while True:
        try:
            sock.connect(path)
            return sock
        except (ConnectionRefusedError, FileNotFoundError):
            if time.monotonic() > deadline:
                sock.close()
                raise RuntimeError(
                    f"[fd_exchange] timed out connecting to {path}"
                ) from None
            time.sleep(0.01)


def _close_fds(fds: Iterable[int]) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


def exchange_fds(group, local_fd: int) -> list[int]:
    """All-to-all fd exchange over AF_UNIX/SOCK_STREAM sockets across a torch.distributed ProcessGroup."""
    import torch.distributed as dist

    comm_rank = dist.get_rank(group)
    comm_size = dist.get_world_size(group)

    with tempfile.TemporaryDirectory(
        prefix=f"mnnvl_fd_xchg_{os.getpid()}_{comm_rank}_",
        ignore_cleanup_errors=True,
    ) as xchg_dir:
        sock_path = os.path.join(xchg_dir, "fd.sock")
        all_sock_paths: list[str] = [None] * comm_size  # type: ignore[list-item]
        dist.all_gather_object(all_sock_paths, sock_path, group=group)

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(sock_path)
            server.listen(comm_size)
            server.settimeout(_TIMEOUT_S)

            received_fds: list[int | None] = [None] * comm_size
            received_fds[comm_rank] = local_fd
            accept_errors: list[Exception] = []

            def accept_loop() -> None:
                for _ in range(comm_size - 1):
                    try:
                        conn, _ = server.accept()
                        try:
                            rank_bytes = b""
                            while len(rank_bytes) < 4:
                                chunk = conn.recv(4 - len(rank_bytes))
                                if not chunk:
                                    break
                                rank_bytes += chunk
                            sender_rank = int.from_bytes(rank_bytes, "little")
                            fd = _recv_fd_stream(conn)
                            if fd is not None:
                                received_fds[sender_rank] = fd
                        finally:
                            conn.close()
                    except Exception as exc:
                        accept_errors.append(exc)

            thread = threading.Thread(target=accept_loop, daemon=True)
            thread.start()

            for target_rank in range(comm_size):
                if target_rank == comm_rank:
                    continue
                sock = _connect_with_retry(all_sock_paths[target_rank], _TIMEOUT_S)
                try:
                    sock.sendall(comm_rank.to_bytes(4, "little"))
                    _send_fd_stream(sock, local_fd)
                finally:
                    sock.close()

            thread.join(timeout=_TIMEOUT_S)

            if accept_errors:
                _close_fds(
                    fd for fd in received_fds if fd is not None and fd != local_fd
                )
                raise RuntimeError(
                    f"[fd_exchange] SCM_RIGHTS accept errors: {accept_errors}"
                )
            missing = [i for i, fd in enumerate(received_fds) if fd is None]
            if missing:
                _close_fds(
                    fd for fd in received_fds if fd is not None and fd != local_fd
                )
                raise RuntimeError(
                    f"[fd_exchange] did not receive file descriptors from ranks: {missing}"
                )
            return received_fds  # type: ignore[return-value]
        finally:
            server.close()


def broadcast_fd(group, local_fd: int | None, root: int = 0) -> int:
    """Broadcast one fd from group-local rank `root` to all ranks over AF_UNIX/SOCK_STREAM."""
    import torch.distributed as dist

    comm_rank = dist.get_rank(group)
    comm_size = dist.get_world_size(group)
    if comm_size <= 1:
        assert local_fd is not None
        return local_fd

    with tempfile.TemporaryDirectory(
        prefix=f"mnnvl_fd_bcast_{os.getpid()}_{comm_rank}_",
        ignore_cleanup_errors=True,
    ) as xchg_dir:
        sock_path = os.path.join(xchg_dir, "fd.sock")
        all_sock_paths: list[str] = [None] * comm_size  # type: ignore[list-item]
        dist.all_gather_object(all_sock_paths, sock_path, group=group)

        if comm_rank == root:
            assert local_fd is not None
            for target_rank in range(comm_size):
                if target_rank == root:
                    continue
                sock = _connect_with_retry(all_sock_paths[target_rank], _TIMEOUT_S)
                try:
                    _send_fd_stream(sock, local_fd)
                finally:
                    sock.close()
            return local_fd

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(sock_path)
            server.listen(1)
            server.settimeout(_TIMEOUT_S)
            conn, _ = server.accept()
            try:
                fd = _recv_fd_stream(conn)
            finally:
                conn.close()
            if fd is None:
                raise RuntimeError(
                    f"[fd_exchange] rank {comm_rank} received no fd from root {root}"
                )
            return fd
        finally:
            server.close()
