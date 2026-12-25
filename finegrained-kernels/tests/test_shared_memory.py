"""Check modeled shared memory against the CUDA allocator on a CPU host."""

import pytest
import torch

from shared_memory import (
    allocate_config,
    allocation_cases,
    capture_launch,
    configs_without_shared_memory_pruning,
    offline_cuda,
    shared,
)
from test_ops import Problem, _make_weights, _op, _routed
from utils import WEIGHTS, internals


pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(not shared.is_triton_greater_or_equal("3.8"), reason="requires Triton 3.8+"),
]


@pytest.fixture(autouse=True)
def offline_target(monkeypatch):
    with offline_cuda(100, monkeypatch):
        yield


@pytest.mark.parametrize("weights, dtype", (("bf16", torch.bfloat16), ("fp16", torch.float16)))
@pytest.mark.parametrize("gate", (False, True))
@pytest.mark.parametrize("offset", (None, "activation", "weight"))
def test_full_precision_batched_shared_matches_compiled_limit(weights, dtype, gate, offset):
    problem = Problem(weights=weights, dtype=dtype, gate=gate, S=64, N=2048, K=2048)
    a, ids = _routed(problem)
    b, scales, global_scale = _make_weights(problem, WEIGHTS[weights], problem.E)
    if offset == "activation":
        a = a.new_empty(a.numel() + 1)[1:].view_as(a)
    elif offset == "weight":
        b = b.new_empty(b.numel() + 1)[1:].view_as(b)
    kernel = internals.batched.full_precision_matmul_batched_kernel
    model = internals.pruning.batched.full_precision_batched_smem
    launch = capture_launch(kernel, _op, problem, "batched", a, ids, b, scales, global_scale)
    limit = shared.sm_shared_memory_limit()
    configs = configs_without_shared_memory_pruning(kernel, launch)
    kept = {repr(c) for c in kernel.early_config_prune(kernel.configs, launch)}
    fit = set()
    for c in allocation_cases(configs, launch, model, limit):
        actual = allocate_config(kernel, c, launch).shared
        assert model(c, launch) == actual, (str(c), actual)
        assert (repr(c) in kept) == (actual <= limit), str(c)
        fit.add(actual <= limit)
    assert True in fit
    if offset != "weight":
        assert False in fit
