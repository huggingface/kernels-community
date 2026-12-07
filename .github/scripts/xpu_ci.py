"""Package a built XPU variant and its matching test environment for the B60."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile


def select_variant(variants, shells, requested_torch):
    """Match a concrete Torch/oneAPI test shell to a variant in the built bundle."""
    candidates = []
    for shell in shells:
        # Older pins include the C++ ABI in Torch-specific names. Stable-ABI
        # variants omit it regardless of the builder version.
        match = re.fullmatch(
            r"torch(\d)(\d+)(?:-cxx(?:11|98))?-(xpu(\d{4})(\d+)-x86_64-linux)", shell
        )
        if not match:
            continue
        major, minor = int(match[1]), int(match[2])
        if requested_torch and requested_torch != f"{major}.{minor}":
            continue
        for variant in variants:
            abi = re.fullmatch(rf"torch-stable-abi(\d)(\d+)-{match[3]}", variant)
            if variant in (shell, "torch-xpu") or (
                abi and tuple(map(int, abi.groups())) <= (major, minor)
            ):
                # As in backendCi, prefer the newest Torch and oldest toolkit.
                candidates.append(
                    (
                        major,
                        minor,
                        -int(match[4]),
                        -int(match[5]),
                        variant == shell,
                        variant,
                        shell,
                    )
                )
    if not candidates:
        raise ValueError(
            f"No XPU test environment matches {sorted(variants)} (Torch filter {requested_torch!r})"
        )
    return max(candidates)[-2:]


def nix_eval(kernel, attr, expression):
    return json.loads(
        subprocess.check_output(
            ["nix", "eval", "--json", f".#{attr}", "--apply", expression],
            cwd=kernel,
        )
    )


def prepare(args):
    build = args.kernel / "build"
    variants = {p.parent.name for p in build.glob("*/metadata.json")}
    shells = "devShells.x86_64-linux.testShells"
    variant, shell = select_variant(
        variants,
        nix_eval(args.kernel, shells, "builtins.attrNames"),
        args.torch,
    )
    env = nix_eval(
        args.kernel,
        f"{shells}.{shell}",
        Path(__file__).with_name("xpu-test-env.nix").read_text(),
    )
    lock = json.loads((args.kernel / "flake.lock").read_text())
    env["loader_rev"] = lock["nodes"]["kernel-builder"]["locked"]["rev"]

    print(f"Testing {variant} with {shell}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "environment.json").write_text(json.dumps(env))
    with tarfile.open(args.output / "kernel.tar", "w") as archive:
        archive.add(build / variant, f"build/{variant}")
        archive.add(args.source / "tests", "tests")
        archive.add(args.source / "build.toml", "build.toml")
        for config_file in (
            "pytest.ini",
            "pyproject.toml",
            "setup.cfg",
            "tox.ini",
            "conftest.py",
        ):
            if (args.source / config_file).is_file():
                archive.add(args.source / config_file, config_file)
        archive.add(__file__, "xpu_ci.py")


def run_tests():
    import tomllib

    config = tomllib.loads(Path("build.toml").read_text())["general"]
    repo_id = config["hub"]["repo-id"]
    build = Path("build").resolve()
    os.environ["LOCAL_KERNELS"] = f"{repo_id}={build}"

    import torch

    if not torch.xpu.is_available():
        raise RuntimeError("XPU CI requires an available Intel GPU")

    import kernels
    import pytest

    module = kernels.get_kernel(repo_id, version=config["version"])
    if not Path(module.__file__).resolve().is_relative_to(build):
        raise RuntimeError(f"Expected the local XPU artifact, loaded {module.__file__}")
    print(
        f"Testing {module.__file__} on {torch.xpu.get_device_name()} with Torch {torch.__version__}",
        flush=True,
    )
    result = pytest.main(["-v", "-m", "kernels_ci", "tests"])
    return 0 if result == pytest.ExitCode.NO_TESTS_COLLECTED else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package")
    package.add_argument("kernel", type=Path)
    package.add_argument("source", type=Path)
    package.add_argument("output", type=Path)
    package.add_argument("--torch", default="")
    commands.add_parser("test")
    args = parser.parse_args()
    if args.command == "package":
        return prepare(args)
    return run_tests()


if __name__ == "__main__":
    raise SystemExit(main())
