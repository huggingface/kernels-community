"""Compile the public dense FP8 launch and verify its explicit shared-memory buffers."""

import math
import re
from collections import Counter
from unittest.mock import patch

import torch

from utils import finegrained_kernels, internals


dense = internals.pruning.dense
shared = internals.pruning.shared
tensor_kernel = internals.matmul.w8a8_tensor_dynamic_fp8_matmul_kernel
EPILOGUES = (
    (False, False, torch.bfloat16),
    (False, True, torch.float32),
    (True, False, torch.bfloat16),
    (True, True, torch.bfloat16),
)


class CaptureLaunch(Exception):
    pass


def tensor_launch(gate, with_bias, dtype):
    m, n, k = 256, 1024, 2048
    rows = n * (2 if gate else 1)
    a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b = torch.empty((rows, k), device="cuda", dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(m, device="cuda")
    b_scale = torch.ones((rows, 1), device="cuda")
    bias = torch.zeros(rows, device="cuda", dtype=torch.bfloat16) if with_bias else None
    launch = {}

    def capture(configs, named_args, **kwargs):
        launch.update(tensor_kernel.launch_snapshot({**named_args, **kwargs}))
        raise CaptureLaunch

    with patch.object(tensor_kernel, "cache", {}), patch.object(tensor_kernel, "early_config_prune", capture):
        try:
            finegrained_kernels.matmul_2d(a, b, a_scale, b_scale, gate=gate, bias=bias, output_dtype=dtype)
        except CaptureLaunch:
            pass
        else:
            raise AssertionError("the dense FP8 launch never reached its pruner")
    launch.pop("grid")
    launch.pop("warmup")
    return launch


def tensor_configs(launch):
    seen = set()
    for config in tensor_kernel.configs:
        # Tile ordering changes the PID remap and is independent of the local allocations.
        key = dense.tensor_2d_shared_key(config, launch)
        if key is not None and config.kwargs.get("GROUP_SIZE_M") is None and key not in seen:
            seen.add(key)
            yield key, config


def measure_tensor_shared(config, launch):
    full = {**tensor_kernel.launch_snapshot(launch), **config.all_kwargs()}
    if config.pre_hook:
        config.pre_hook(full)
    compiled = tensor_kernel.fn.run(**full, grid=(1,), warmup=True)
    rings, barriers = dense.tensor_2d_buffers(config, launch)
    expected = Counter([("f8E4M3FN", size) for size in rings] + [("i64", size) for size in barriers])
    actual = Counter()
    for op in re.findall(r"ttg\.local_alloc[^\n]*", compiled.asm["ttgir"]):
        match = re.search(r"-> !ttg\.memdesc<((?:\d+x)+)(\w+),", op)
        assert match is not None, op
        shape, dtype = match.groups()
        width = {"f8E4M3FN": 1, "i64": 8}[dtype]
        actual[dtype, math.prod(map(int, shape.rstrip("x").split("x"))) * width] += 1
    assert actual == expected, f"{config}: TTGIR {actual} != modeled {expected}"
    scratch = compiled.metadata.shared - sum(rings) - sum(barriers)
    assert scratch >= 0, f"{config}: shared buffers overlap by {-scratch} bytes"
    return compiled.metadata.shared, scratch
