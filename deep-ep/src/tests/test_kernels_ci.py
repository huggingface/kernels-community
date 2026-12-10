# Smoke tests for the kernels-community CI runner (`nix run .#ci-test`, which
# runs `pytest -m kernels_ci`).
#
# The rest of the suite is vendored from upstream: multi-process scripts that
# need several NVLink-connected Hopper/Blackwell GPUs, NCCL >= 2.32.3 and a
# CUDA >= 13.1 toolkit for the runtime JIT (run them as
# `python tests/ep/test_ep.py --num-processes 2`). The tests here only need one
# Hopper or newer GPU (they skip otherwise) and cover what does not launch
# communication kernels: loading the extension against PyTorch's NCCL, the
# constants, events, allocation plans and the runtime requirement checks.

import os

import pytest
import torch

# DeepEP needs Hopper or newer: skip before loading the kernel, whose build
# only declares those architectures.
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
    pytest.skip("DeepEP requires a Hopper or newer CUDA device", allow_module_level=True)

import kernels
deep_ep = kernels.get_kernel("kernels-community/deep-ep", version=2)

pytestmark = pytest.mark.kernels_ci


def test_uses_torch_nccl():
    # The extension does not ship NCCL: its symbols resolve to the library PyTorch loaded
    loaded = deep_ep._runtime.get_loaded_nccl_libraries()
    assert len(loaded) == 1
    assert deep_ep._nccl_symbols.torch_nccl_library == loaded[0]
    assert deep_ep._C.get_nccl_runtime_version() >= 20000
    assert deep_ep._C.get_nccl_compile_version() >= 23200


def test_constants():
    assert deep_ep.__version__ == "2.5.0"
    assert deep_ep.topk_idx_t == torch.int64
    assert deep_ep.get_num_allocation_alignment() == 2 << 20
    assert deep_ep.get_num_tma_alignment() == 32
    assert deep_ep.get_num_rdma_alignment() == 64


def test_event_overlap():
    x = torch.randn(1024, device="cuda")
    event = deep_ep.EPBuffer.capture()
    overlap = deep_ep.EventOverlap(event)
    overlap.register_hook_after_wait(lambda: x * 2)
    torch.testing.assert_close(overlap.wait(), x * 2)


def test_comm_stream():
    stream = deep_ep.comm.get_comm_stream(None)
    assert isinstance(stream, torch.cuda.Stream)
    assert stream != torch.cuda.current_stream()


def test_allocation_plan():
    plan = deep_ep.BufferAllocator()
    a = plan.allocate((4, 1024), torch.bfloat16)
    b = plan.allocate((8,), torch.float32)
    assert plan.num_bytes % deep_ep.get_num_allocation_alignment() == 0
    storage = torch.zeros(plan.num_bytes, dtype=torch.uint8, device="cuda")
    plan.materialize(storage)
    assert a.shape == (4, 1024) and b.shape == (8,)
    assert a.data_ptr() >= storage.data_ptr() and b.data_ptr() > a.data_ptr()


def test_runtime_checks():
    runtime = deep_ep._runtime
    version = deep_ep._C.get_nccl_runtime_version()
    if version < 23203:
        with pytest.raises(runtime.DeepEPRuntimeError, match="requires NCCL >= 2.32.3"):
            runtime.check_nccl()
    else:
        runtime.check_nccl()

    saved = {name: os.environ.get(name) for name in ("CUDA_HOME", "EP_JIT_NVCC_COMPILER")}
    try:
        os.environ["CUDA_HOME"] = "/nonexistent"
        os.environ.pop("EP_JIT_NVCC_COMPILER", None)
        with pytest.raises(runtime.DeepEPRuntimeError, match="needs a CUDA toolkit"):
            runtime.check_cuda_toolkit()
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_functional_fakes():
    # The fakes only need the rank layout of the buffer: register one for a buffer id no live buffer has
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    buffer_id = -1
    deep_ep._C.ep_buffer_layouts[buffer_id] = (2, 1, 2)
    ops = deep_ep._ops.ops
    with FakeTensorMode(shape_env=ShapeEnv()):
        x = torch.empty(5, 256, dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.empty(5, 3, dtype=torch.int64, device="cuda")
        topk_weights = torch.empty(5, 3, device="cuda")

        # Sync-free: sized for 8 tokens from each of the 2 ranks, each to at most 2 local experts
        recv_x, recv_topk_idx, recv_topk_weights, *handle = ops.ep_dispatch(
            buffer_id, x, topk_idx, topk_weights, 4, 8, 1, 2, 2, False, True)
        assert recv_x.shape == (32, 256) and recv_topk_weights.shape == (32,) and recv_topk_idx.numel() == 0
        assert [tuple(t.shape) for t in handle] == [(2,), (2,), (2,), (16, 5), (5, 3), (0,), (0,)]
        recv_x, _ = ops.ep_cached_dispatch(buffer_id, x, topk_idx, None, *handle, 32, 4, 8, 1, 2, 2, True)
        assert recv_x.shape == (32, 256)
        combined_x, combined_topk_weights = ops.ep_combine(
            buffer_id, recv_x, recv_topk_weights, handle[3], topk_idx, handle[0], handle[5], handle[6],
            4, 8, 2, 2, True)
        assert combined_x.shape == (5, 256) and combined_topk_weights.shape == (5, 3)

        # With a CPU sync, the received sizes are data-dependent
        recv_x, recv_topk_idx, *_ = ops.ep_dispatch(buffer_id, x, topk_idx, None, 4, 8, 1, 2, 2, True, False)
        assert isinstance(recv_x.shape[0], torch.SymInt) and recv_topk_idx.shape[0] == recv_x.shape[0]
