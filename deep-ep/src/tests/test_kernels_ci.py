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



def test_ep_op_fakes():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    # The fakes only need the buffer's domain sizes
    class Buffer:
        def __init__(self, num_scaleout_ranks, num_scaleup_ranks):
            self.num_scaleout_ranks, self.num_scaleup_ranks = num_scaleout_ranks, num_scaleup_ranks
            self.num_ranks = num_scaleout_ranks * num_scaleup_ranks
            self.prefer_overlap_with_compute = True

    buffer_id, hybrid_id = -1, -2
    buffers = {buffer_id: Buffer(1, 2), hybrid_id: Buffer(2, 8)}
    deep_ep.ep_ops._buffers.update(buffers)
    ops = deep_ep.ops
    with FakeTensorMode(shape_env=ShapeEnv()):
        x = torch.empty(5, 256, dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.empty(5, 3, dtype=torch.int64, device="cuda")
        topk_weights = torch.empty(5, 3, device="cuda")

        # Sync-free: 8 tokens from each of the 2 ranks, each to at most 2 local experts
        recv_x, recv_topk_weights, *handle = ops.ep_dispatch(buffer_id, x, topk_idx, topk_weights, 4, 8, 2, False)
        assert recv_x.shape == (32, 256) and recv_topk_weights.shape == (32,)
        assert [tuple(t.shape) for t in handle] == [(2,), (2,), (16, 5), (5, 3), (0,), (0,)]
        assert ops.ep_cached_dispatch(buffer_id, x, topk_idx, handle, 32, 4, 8, 2).shape == (32, 256)
        combined_x, combined_topk_weights = ops.ep_combine(buffer_id, recv_x, topk_idx, handle, recv_topk_weights, 4, 8, 2)
        assert combined_x.shape == (5, 256) and combined_topk_weights.shape == (5, 3)

        # With a CPU sync, the received sizes are data-dependent
        recv_x, recv_topk_weights, *_ = ops.ep_dispatch(buffer_id, x, topk_idx, topk_weights, 4, 8, 2, True)
        assert isinstance(recv_x.shape[0], torch.SymInt) and recv_topk_weights.shape[0] == recv_x.shape[0]

        # Hybrid mode, 2 nodes of 8 ranks: 8 channels per SM, so 16 channels of at most 1 token each
        recv_x, recv_topk_weights, *handle = ops.ep_dispatch(hybrid_id, x, topk_idx, topk_weights, 32, 8, 2, False)
        assert recv_x.shape == (128 * 2, 256)
        assert [tuple(t.shape) for t in handle] == [(8,), (2,), (128, 5), (16, 2, 1, 3), (16, 3, 8), (16, 3, 8)]
        assert ops.ep_cached_dispatch(hybrid_id, x, topk_idx, handle, 256, 32, 8, 2).shape == (256, 256)
        assert ops.ep_combine(hybrid_id, recv_x, topk_idx, handle, recv_topk_weights, 32, 8, 2)[0].shape == (5, 256)

    # torch.compile turns an int argument seen with a second value into a SymInt (a new buffer id, say):
    # the fake specializes on it rather than failing
    from torch.fx.experimental.proxy_tensor import make_fx

    def dispatch(buffer_id, num_experts, num_max_tokens_per_rank, num_sms, x, topk_idx, topk_weights):
        return ops.ep_dispatch(buffer_id, x, topk_idx, topk_weights, num_experts, num_max_tokens_per_rank, num_sms,
                               False)

    x = torch.empty(5, 256, dtype=torch.bfloat16, device="cuda")
    topk_idx = torch.zeros(5, 3, dtype=torch.int64, device="cuda")
    graph = make_fx(dispatch, tracing_mode="symbolic")(hybrid_id, 32, 8, 2, x, topk_idx, torch.empty(5, 3, device="cuda"))
    shapes = [tuple(node.meta["val"].shape) for node in graph.graph.output_node().args[0][:2]]
    assert shapes == [(256, 256), (256,)]
