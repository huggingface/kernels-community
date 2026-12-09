"""Select the XPU ci-test for the variant built by the Linux matrix."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def select_variant(variants, ci_tests, requested_torch):
    """Match a concrete Torch/oneAPI ci-test to a variant in the built bundle."""
    candidates = []
    for test in ci_tests:
        # Older pins include the C++ ABI in Torch-specific names. Stable-ABI
        # variants omit it regardless of the builder version.
        match = re.fullmatch(
            r"torch(\d)(\d+)(?:-cxx(?:11|98))?-(xpu(\d{4})(\d+)-x86_64-linux)", test
        )
        if not match:
            continue
        major, minor = int(match[1]), int(match[2])
        if requested_torch and requested_torch != f"{major}.{minor}":
            continue
        for variant in variants:
            abi = re.fullmatch(rf"torch-stable-abi(\d)(\d+)-{match[3]}", variant)
            if variant in (test, "torch-xpu") or (
                abi and tuple(map(int, abi.groups())) <= (major, minor)
            ):
                # As in backendCi, prefer the newest Torch and oldest toolkit.
                candidates.append(
                    (
                        major,
                        minor,
                        -int(match[4]),
                        -int(match[5]),
                        variant == test,
                        test,
                    )
                )
    if not candidates:
        raise ValueError(
            f"No XPU test environment matches {sorted(variants)} (Torch filter {requested_torch!r})"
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
    variants = {p.parent.name for p in (args.kernel / "build").glob("*/metadata.json")}
    print(select_variant(variants, ci_tests, args.torch))


if __name__ == "__main__":
    main()
