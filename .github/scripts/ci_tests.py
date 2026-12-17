"""
Plan the hardware tests of a kernel: one ci-test per backend, each run on a
runner with that backend's hardware.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

SYSTEM = "x86_64-linux"

# The runner that tests each backend. Backends that are not listed (e.g. tpu)
# are build-only. A container passes the GPU device nodes through; the GPU
# userspace comes from the ci-test closure, only the host's kernel driver is used.
RUNNERS = {
    "cuda": {"runner": "aws-g6-12xlarge-plus", "container": ""},
    "rocm": {
        "runner": "hfc-amd-mi300-1gpu",
        "container": {
            "image": "ubuntu:24.04",
            "options": "--device /dev/kfd --device /dev/dri --shm-size 16gb --ipc host"
            " --env-file /etc/podinfo/gha-gpu-isolation-settings",
        },
    },
    "xpu": {
        "runner": "hfc-intel-b60-1gpu",
        "container": {"image": "ubuntu:24.04", "options": "--device /dev/dri --shm-size 16gb"},
    },
    "cpu": {"runner": "aws-highmemory-32-plus-nix", "container": ""},
}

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
    builds. Older kernel-builder pins only have `ci-test`, which prefers CUDA,
    and the per-variant `ciTests`.
    TODO: drop the fallbacks once every flake.lock has `backendCiTests`.
    """
    if backend in probe["backendCiTests"]:
        return f"backendCiTests.{backend}"
    if backend == "cuda" and probe["ci-test"]:
        return "ci-test"
    if backend == "rocm" and (variant := select_rocm_variant(probe["ciTests"])):
        return f"ciTests.{variant}"
    return None


def plan_tests(config, probe, backends):
    """Return (matrix entries, messages) for the backends built on x86_64-linux."""
    tests, messages = [], []
    for backend in sorted(backends):
        if backend not in RUNNERS:
            messages.append(f"{backend}: build-only, there is no {backend} test runner.")
        elif backend == "rocm" and not rocm_runs_on_runner(config):
            messages.append(f"rocm: skipped, no ROCm kernel is built for the runner's {ROCM_RUNNER_ARCH}.")
        elif attr := test_attr(backend, probe):
            tests.append({"backend": backend, "attr": attr, **RUNNERS[backend]})
            messages.append(f"{backend}: `{attr}` on `{RUNNERS[backend]['runner']}`.")
        else:
            messages.append(
                f"{backend}: skipped, kernel-builder in flake.lock has no `backendCiTests`, "
                "run `python3 scripts/update_flakes.py <kernel>`."
            )
    return tests, messages


def attr_names(kernel, attr):
    return json.loads(
        subprocess.check_output(
            ["nix", "eval", f".#{attr}", "--apply", "builtins.attrNames", "--json", "--system", SYSTEM],
            cwd=kernel,
            text=True,
        )
    )


def probe_flake(kernel):
    # Check which outputs exist instead of treating any eval failure as
    # "missing", so a broken flake fails the plan loudly.
    outputs = set(attr_names(kernel, f"packages.{SYSTEM}"))
    return {
        "backendCiTests": set(attr_names(kernel, "backendCiTests")) if "backendCiTests" in outputs else set(),
        "ci-test": "ci-test" in outputs,
        "ciTests": attr_names(kernel, "ciTests") if "ciTests" in outputs else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("build_matrix", help="the build matrix JSON from generate-build-matrix.py")
    args = parser.parse_args()
    backends = {e["backend"] for e in json.loads(args.build_matrix)["include"] if e["arch"] == SYSTEM}
    tests, messages = plan_tests(read_config(args.kernel), probe_flake(args.kernel), backends)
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
