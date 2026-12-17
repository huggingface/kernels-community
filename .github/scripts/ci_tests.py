"""
Plan the hardware tests of a kernel: one ci-test per backend, built on
`build` and run on `runner`, a machine with that backend's hardware.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

LINUX_BUILDER = {"group": "aws-highmemory-32-plus-nix"}
LINUX_NIX = "max-jobs = 2\ncores = 12\nsandbox-fallback = false"

# How each backend is tested. Backends that are not listed (e.g. tpu) are
# build-only. A container passes the GPU device nodes through; the GPU
# userspace comes from the ci-test closure, only the host's kernel driver is used.
RUNNERS = {
    "cuda": {
        "system": "x86_64-linux",
        "build": LINUX_BUILDER,
        "build_nix": LINUX_NIX,
        "runner": {"group": "aws-g6-12xlarge-plus"},
        "container": "",
    },
    "rocm": {
        "system": "x86_64-linux",
        "build": LINUX_BUILDER,
        "build_nix": LINUX_NIX,
        "runner": {"group": "hfc-amd-mi300-1gpu"},
        "container": {
            "image": "ubuntu:24.04",
            "options": "--device /dev/kfd --device /dev/dri --shm-size 16gb --ipc host"
            " --env-file /etc/podinfo/gha-gpu-isolation-settings",
        },
    },
    "xpu": {
        "system": "x86_64-linux",
        "build": LINUX_BUILDER,
        "build_nix": LINUX_NIX,
        "runner": {"group": "hfc-intel-b60-1gpu"},
        "container": {"image": "ubuntu:24.04", "options": "--device /dev/dri --shm-size 16gb"},
    },
    "cpu": {
        "system": "x86_64-linux",
        "build": LINUX_BUILDER,
        "build_nix": LINUX_NIX,
        "runner": LINUX_BUILDER,
        "container": "",
    },
    "metal": {
        "system": "aarch64-darwin",
        "build": "macos-26",
        "build_nix": "max-jobs = 1\ncores = 3\nsandbox = relaxed",
        "runner": {"group": "hfc-mac-mini-m1-16"},
        "container": "",
    },
}

# kernel-builder's `ci-test` is the test of the first backend in this order.
BACKEND_ORDER = ["cuda", "rocm", "xpu", "metal", "cpu"]

# GPU architecture of the ROCm runner (MI300X).
ROCM_RUNNER_ARCH = "gfx942"

_ROCM_VARIANT = re.compile(r"torch(\d)(\d+)-rocm(\d+)-x86_64-linux")


def read_config(kernel):
    config = kernel / "src" / "build.toml"
    if not config.is_file():
        config = kernel / "build.toml"
    with config.open("rb") as f:
        return tomllib.load(f)


def rocm_runs_on_runner(config):
    """False when every ROCm kernel pins archs that exclude the runner's GPU."""
    rocm_kernels = [k for k in config.get("kernel", {}).values() if k.get("language") == "cpp-rocm"]
    # Triton/Python-only kernels compile at runtime for whatever GPU is present.
    return not rocm_kernels or any(
        "rocm-archs" not in k or ROCM_RUNNER_ARCH in k["rocm-archs"] for k in rocm_kernels
    )


def _rocm_version(flat):
    # kernel-builder flattens major.minor: 7.0 -> 70, 7.14 -> 714, 10.0 -> 100.
    split = 2 if flat.startswith("1") and len(flat) >= 3 else 1
    return int(flat[:split]), int(flat[split:] or 0)


def select_rocm_variant(ci_tests):
    """Newest Torch, then oldest ROCm, as kernel-builder prefers."""
    candidates = []
    for name in ci_tests:
        if match := _ROCM_VARIANT.fullmatch(name):
            torch = (int(match[1]), int(match[2]))
            candidates.append(((-torch[0], -torch[1], _rocm_version(match[3])), name))
    return min(candidates)[1] if candidates else None


def test_attr(backend, probe):
    """The flake attr of the backend's ci-test, or None.

    `backendCiTests.<backend>` is the test of the variant `backendCi.<backend>`
    builds. Older kernel-builder pins only have `ci-test` (the first backend in
    BACKEND_ORDER) and the per-variant `ciTests`. They never fall back for xpu:
    its ci-test needs a kernel-builder that ships the Level Zero runtime.
    TODO: drop the fallbacks once every flake.lock has `backendCiTests`.
    """
    if backend in probe["backendCiTests"]:
        return f"backendCiTests.{backend}"
    built = [b for b in BACKEND_ORDER if b in probe["backendCi"]]
    if probe["ci-test"] and built and built[0] == backend and backend != "xpu":
        return "ci-test"
    if backend == "rocm" and (variant := select_rocm_variant(probe["ciTests"])):
        return f"ciTests.{variant}"
    return None


def plan_tests(config, probe, system, backends):
    """Return (matrix entries, messages) for the backends built for the system."""
    tests, messages = [], []
    for backend in sorted(backends):
        if RUNNERS.get(backend, {}).get("system") != system:
            messages.append(f"{backend}: build-only, there is no {backend} test runner for {system}.")
        elif backend == "rocm" and not rocm_runs_on_runner(config):
            messages.append(f"rocm: skipped, no ROCm kernel is built for the runner's {ROCM_RUNNER_ARCH}.")
        elif attr := test_attr(backend, probe):
            tests.append({"backend": backend, "attr": attr, **RUNNERS[backend]})
            messages.append(f"{backend}: `{attr}`.")
        else:
            messages.append(
                f"{backend}: skipped, kernel-builder in flake.lock is too old, "
                "run `python3 scripts/update_flakes.py <kernel>`."
            )
    return tests, messages


def attr_names(kernel, attr, system):
    return json.loads(
        subprocess.check_output(
            ["nix", "eval", f".#{attr}", "--apply", "builtins.attrNames", "--json", "--system", system],
            cwd=kernel,
            text=True,
        )
    )


def probe_flake(kernel, system):
    # Check which outputs exist instead of treating any eval failure as
    # "missing", so a broken flake fails the plan loudly.
    outputs = set(attr_names(kernel, f"packages.{system}", system))

    def names(attr):
        return attr_names(kernel, attr, system) if attr in outputs else []

    return {
        "backendCi": set(names("backendCi")),
        "backendCiTests": set(names("backendCiTests")),
        "ci-test": "ci-test" in outputs,
        "ciTests": names("ciTests"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--system", required=True)
    parser.add_argument("--backends", required=True, help="JSON list of the backends built for the system")
    args = parser.parse_args()
    backends = set(json.loads(args.backends))
    tests, messages = plan_tests(read_config(args.kernel), probe_flake(args.kernel, args.system), args.system, backends)
    summary = "\n".join(f"- {m}" for m in messages)
    print(summary, file=sys.stderr)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as f:
            f.write(f"Hardware tests:\n\n{summary}\n\n")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as f:
            f.write(f"matrix={json.dumps({'include': tests})}\n")
            f.write(f"enabled={str(bool(tests)).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
