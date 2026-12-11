"""Plan the Intel B60 ci-test from the kernel's pinned flake outputs."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def select_variant(ci_tests, requested_torch):
    """Prefer the newest matching Torch, then the oldest oneAPI for that Torch."""
    candidates = []
    for name in ci_tests:
        # Older builder pins include the C++ ABI in the concrete test name.
        match = re.fullmatch(
            r"torch(\d)(\d+)(?:-cxx(?:11|98))?-xpu(\d{4})(\d+)-x86_64-linux", name
        )
        if match:
            major, minor, year, release = map(int, match.groups())
            if not requested_torch or requested_torch == f"{major}.{minor}":
                candidates.append((major, minor, -year, -release, name))
    if not candidates:
        raise ValueError(
            f"No x86_64-linux XPU ci-test matches Torch {requested_torch or 'any'}"
        )
    return max(candidates)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--torch", default="")
    args = parser.parse_args()
    ci_tests = json.loads(
        subprocess.check_output(
            [
                "nix",
                "eval",
                "--json",
                ".#packages.x86_64-linux.ciTests",
                "--apply",
                "builtins.attrNames",
            ],
            cwd=args.kernel,
        )
    )
    print(select_variant(ci_tests, args.torch))


if __name__ == "__main__":
    main()
