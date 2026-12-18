# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configure CPU compiler tests and GPU execution tests before collection."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Under test, a config the tuner cannot compile or run is a PRUNER GAP, not something to
# tolerate: forgiving it leaves the suite green while the arm silently drops out of the search
# (how a descriptor arm that could not lower, and a swapped gate tile that could not type-check,
# both stayed invisible until a bench came back with empty cells). Strict mode aborts the tune on the
# first reject so a test reports it. Deployment keeps the default, where forgiveness is what
# lets a crowned config survive one unrelated bad neighbour.
# The tests check correctness, not speed, so each tune compiles and measures one config.
# An explicit FINEGRAINED_AUTOTUNE_CONFIG takes over (add "strict": true to keep this).
os.environ.setdefault("FINEGRAINED_AUTOTUNE_CONFIG", '{"mode": "fast", "strict": true}')


def _visible_gpu_pool(env_var: str, list_cmd: list[str]) -> list[str]:
    """The GPU ids this run may use: an explicit ``env_var`` restriction if set, else
    every GPU ``list_cmd`` reports (counted out-of-process so we don't create a device
    context here — that would fix the parent's device before the per-worker pin)."""
    visible = os.environ.get(env_var, "").strip()
    if visible:
        return [d for d in visible.split(",") if d != ""]
    try:
        out = subprocess.run(list_cmd, capture_output=True, text=True, timeout=10)
        return [str(i) for i, ln in enumerate(out.stdout.splitlines()) if ln.strip()]
    except Exception:
        return []


def _pin_worker_gpu() -> None:
    """Under ``pytest -n`` (xdist) give each worker its own GPU: worker ``gwN`` takes the
    ``N``-th id of the pool (wrapping if there are more workers than GPUs — they then share,
    still correct, just contended). Must run at import time, before ``utils`` pulls in torch
    and initializes CUDA against whatever ``CUDA_VISIBLE_DEVICES`` currently says. No-op when
    not distributed (single process keeps the caller's device selection)."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")  # "gw0", "gw1", ...; unset when serial
    if not worker or not worker.startswith("gw"):
        return
    try:
        idx = int(worker[2:])
    except ValueError:
        return
    # Which accelerator this box exposes decides the masking variable: CUDA/ROCm read
    # CUDA_VISIBLE_DEVICES, Level-Zero (Intel XPU) reads ZE_AFFINITY_MASK. Probed by
    # env/binary presence rather than torch, which must not be imported yet here.
    if os.environ.get("ZE_AFFINITY_MASK", "").strip() or shutil.which("xpu-smi"):
        env_var, list_cmd = "ZE_AFFINITY_MASK", ["xpu-smi", "discovery", "--dump", "1"]
    else:
        env_var, list_cmd = "CUDA_VISIBLE_DEVICES", ["nvidia-smi", "-L"]
    # nvidia-smi -L enumerates in PCI order; the CUDA runtime defaults to FASTEST_FIRST,
    # so without this pin two workers can land on one physical GPU on a heterogeneous box
    # while another sits idle. Force PCI order ONLY when the user set no
    # CUDA_VISIBLE_DEVICES — an explicit restriction was chosen under the runtime's
    # current order, and re-ordering would silently rename which physical GPUs it means.
    if env_var == "CUDA_VISIBLE_DEVICES" and not os.environ.get(env_var, "").strip():
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    pool = _visible_gpu_pool(env_var, list_cmd)
    if pool:
        os.environ[env_var] = pool[idx % len(pool)]
    else:
        print(
            f"[conftest] WARNING: no GPU pool found ({list_cmd[0]} missing/empty) — "
            "xdist workers will all share the default device",
            file=sys.stderr,
        )
    # Per-worker Triton cache: workers otherwise race on the shared
    # *.bayes_autotune.json / *.failed_compiles.json files — a corrupt read only costs
    # a re-tune, but it makes -n runs nondeterministic in duration and can pre-seed the
    # memoization test from a sibling worker.
    base = os.environ.get("TRITON_CACHE_DIR") or str(Path.home() / ".triton" / "cache")
    os.environ["TRITON_CACHE_DIR"] = str(Path(base) / f"xdist-{worker}")


def pytest_configure(config):
    shared_memory_only = config.args and all(
        Path(arg.split("::", 1)[0]).name == "test_shared_memory.py" for arg in config.args
    )
    if shared_memory_only or config.option.markexpr == "cpu_only":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    else:
        _pin_worker_gpu()


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """Let idle xdist workers take pending tests from busy workers."""
    if getattr(config.option, "numprocesses", None) and config.option.dist == "no":
        config.option.dist = "worksteal"


def pytest_collection_modifyitems(items):
    """Skip GPU execution tests when no suitable accelerator is available."""
    gpu_tests = [test for test in items if test.get_closest_marker("cpu_only") is None]
    if gpu_tests:
        from utils import SUPPORTS_FP8

        if not SUPPORTS_FP8:
            skip = pytest.mark.skip(reason="FP8 kernels require SM89+ on CUDA or XPU")
            for test in gpu_tests:
                test.add_marker(skip)
