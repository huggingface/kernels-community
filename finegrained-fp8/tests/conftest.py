"""Auto-loaded by pytest before any test module imports — gates the whole
suite on FP8 hardware support."""

import sys

import pytest
from triton.runtime.autotuner import Autotuner

from utils import SUPPORTS_FP8, finegrained_fp8  # type: ignore


def pytest_collection_modifyitems(config, items):
    """Skip every test when FP8 is unsupported — kernels require SM90+ on CUDA
    (Hopper/Blackwell) or XPU. SM<89 can't even compile ``fp8e4nv``; SM89 (Ada)
    compiles but has numerics drift we don't gate against."""
    if SUPPORTS_FP8:
        return
    skip = pytest.mark.skip(reason="FP8 kernels require SM90+ on CUDA or XPU")
    for item in items:
        item.add_marker(skip)


def _first_config(prune):
    def first(configs, nargs, **kwargs):
        if prune is not None:
            configs = prune(configs, nargs, **kwargs)
        # `host_descriptor` configs do not compile (#1158)
        return [
            c for c in configs if c.kwargs.get("MEMORY_MODE") != "host_descriptor"
        ][:1]

    return first


@pytest.fixture(autouse=True)
def single_config_autotune(request, monkeypatch):
    """Compile one config per kernel: these tests check correctness, not speed (#1441)."""
    if request.node.get_closest_marker("benchmark"):
        return
    for name, module in list(sys.modules.items()):
        if not name.startswith(finegrained_fp8.__name__):
            continue
        for kernel in vars(module).values():
            if isinstance(kernel, Autotuner):
                prune = _first_config(kernel.early_config_prune)
                monkeypatch.setattr(kernel, "early_config_prune", prune)
                monkeypatch.setattr(kernel, "cache", {})
