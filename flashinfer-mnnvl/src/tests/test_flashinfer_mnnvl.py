"""Tests for kernels-community/flashinfer-mnnvl."""

import os
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# flashinfer-mnnvl targets Hopper/Blackwell (sm_90a, sm_100a): skip before
# loading the kernel on older CI runners (e.g. L4 / sm_89).
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
    pytest.skip(
        "flashinfer-mnnvl requires a Hopper or newer CUDA device (SM >= 9.0)",
        allow_module_level=True,
    )

import kernels
mnnvl = kernels.get_kernel("kernels-community/flashinfer-mnnvl", version=1)

pytestmark = pytest.mark.kernels_ci


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_exports_and_strategy_selection():
    assert mnnvl.FlashInferMNNVLAllReduce is mnnvl.AllReduceKernel
    assert mnnvl.__version__ == "0.7.7"
    assert isinstance(mnnvl.is_multicast_supported(0), bool)

    strat_cls = mnnvl.MNNVLAllreduceFusionStrategy
    # Small decode batch -> ONESHOT
    assert strat_cls.select_strategy(8, 4, 4096, torch.bfloat16) == strat_cls.ONESHOT
    # Large prefill batch -> TWOSHOT
    assert strat_cls.select_strategy(8, 1024, 4096, torch.bfloat16) == strat_cls.TWOSHOT

    req_one = mnnvl.MNNVLWorkspace.get_required_buffer_size_bytes(
        4, 8, 2048, torch.bfloat16, strat_cls.ONESHOT
    )
    assert req_one == 8 * 2048 * 4 * 2
    req_two = mnnvl.MNNVLWorkspace.get_required_buffer_size_bytes(
        4, 10, 2048, torch.bfloat16, strat_cls.TWOSHOT
    )
    assert req_two == 2 * 12 * 2048 * 2


def test_all_reduce_kernel_init_validation():
    fake_pg = SimpleNamespace(group_name="tp_0")
    with patch("torch.distributed.get_world_size", return_value=2):
        # Missing hidden_size
        with pytest.raises(ValueError, match="hidden_size"):
            mnnvl.AllReduceKernel(fake_pg)
        # Unaligned hidden_size (10 bytes != 16-byte aligned)
        with pytest.raises(ValueError, match="16-byte aligned"):
            mnnvl.AllReduceKernel(fake_pg, hidden_size=5, dtype=torch.bfloat16)
        # Unsupported dtype
        with pytest.raises(ValueError, match="dtypes"):
            mnnvl.AllReduceKernel(fake_pg, hidden_size=16, dtype=torch.int32)

    with patch("torch.distributed.get_world_size", return_value=3):
        with pytest.raises(ValueError, match="world sizes"):
            mnnvl.AllReduceKernel(fake_pg, hidden_size=16, dtype=torch.bfloat16)


def _worker_mnnvl_end_to_end(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        dev = torch.device(f"cuda:{rank}")
        pg = dist.group.WORLD
        ar = mnnvl.AllReduceKernel(
            pg,
            hidden_size=4096,
            dtype=torch.bfloat16,
            max_bytes=8 * 1024 * 1024,
            device=dev,
        )
        try:
            # 1. Exact sum across dtypes (ONESHOT decode + TWOSHOT prefill)
            with torch.no_grad():
                for dtype, atol, rtol in (
                    (torch.bfloat16, 1e-2, 1e-2),
                    (torch.float16, 1e-2, 1e-2),
                    (torch.float32, 1e-4, 1e-4),
                ):
                    for shape in ((1, 4, 4096), (256, 4096)):
                        torch.manual_seed(100 + rank)
                        x = torch.randn(shape, dtype=dtype, device=dev)
                        ref = x.clone()
                        dist.all_reduce(ref, group=pg)
                        out = ar(x, pg)
                        assert out is not None
                        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

                # 2. Guarded fallbacks return None (non-contiguous, unaligned, CPU, wrong shape)
                assert (
                    ar(torch.ones((16, 4), dtype=torch.bfloat16, device=dev).t(), pg)
                    is None
                )
                assert (
                    ar(torch.ones((4, 10), dtype=torch.bfloat16, device=dev), pg)
                    is None
                )
                assert ar(torch.ones((4, 4096), dtype=torch.bfloat16), pg) is None
                assert (
                    ar(torch.ones((4096,), dtype=torch.bfloat16, device=dev), pg)
                    is None
                )

            # 3. Training mode returns None so autograd falls back cleanly
            x_train = torch.ones(
                (4, 4096), dtype=torch.bfloat16, device=dev, requires_grad=True
            )
            assert ar(x_train, pg) is None

            # 4. CUDA graph capture and replay
            with torch.no_grad():
                static_in = torch.full(
                    (4, 4096), float(rank + 1), dtype=torch.bfloat16, device=dev
                )
                static_out = torch.empty_like(static_in)
                # Warmup before capture
                static_out.copy_(ar(static_in, pg))
                torch.cuda.synchronize(dev)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out.copy_(ar(static_in, pg))

                static_in.fill_(float((rank + 1) * 3))
                graph.replay()
                torch.cuda.synchronize(dev)
                expected_sum = float(sum(range(1, world_size + 1)) * 3)
                torch.testing.assert_close(
                    static_out,
                    torch.full_like(static_out, expected_sum),
                    atol=1e-2,
                    rtol=1e-2,
                )

                # 5. Fused AllReduce + Residual + RMSNorm parity
                torch.manual_seed(200 + rank)
                x = torch.randn((8, 4096), dtype=torch.bfloat16, device=dev)
                torch.manual_seed(300)
                residual = torch.randn((8, 4096), dtype=torch.bfloat16, device=dev)
                gamma = torch.randn((4096,), dtype=torch.bfloat16, device=dev)
                eps = 1e-6

                normed, res_out = mnnvl.trtllm_mnnvl_fused_allreduce_add_rmsnorm(
                    x, residual, gamma, ar._workspace, epsilon=eps
                )
                ref_ar = x.clone()
                dist.all_reduce(ref_ar, group=pg)
                ref_res = ref_ar + residual
                ref_f32 = ref_res.float()
                ref_norm = (
                    ref_f32
                    * torch.rsqrt(ref_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
                    * gamma.float()
                ).to(torch.bfloat16)
                torch.testing.assert_close(res_out, ref_res, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(normed, ref_norm, atol=3e-2, rtol=3e-2)
        finally:
            ar.destroy()
            assert ar._workspace is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not mnnvl.is_multicast_supported(0),
    reason="requires >= 2 CUDA GPUs with NVLink multicast support (SM90+)",
)
def test_mnnvl_multigpu_allreduce_and_cudagraph():
    port = _find_free_port()
    mp.spawn(_worker_mnnvl_end_to_end, args=(2, port), nprocs=2, join=True)
