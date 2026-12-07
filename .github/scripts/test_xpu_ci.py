import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

import xpu_ci


TORCH_213 = "torch213-xpu20260-x86_64-linux"
TORCH_215 = "torch215-xpu20261-x86_64-linux"
ABI_213 = "torch-stable-abi213-xpu20261-x86_64-linux"
LEGACY = "torch214-cxx11-xpu20261-x86_64-linux"


@pytest.mark.parametrize(
    "built, shells, requested, expected",
    [
        ([TORCH_213, TORCH_215], [TORCH_213, TORCH_215], "", (TORCH_215, TORCH_215)),
        (
            [TORCH_213, TORCH_215],
            [TORCH_213, TORCH_215],
            "2.13",
            (TORCH_213, TORCH_213),
        ),
        ([ABI_213], [TORCH_213, TORCH_215], "", (ABI_213, TORCH_215)),
        ([ABI_213], [LEGACY], "", (ABI_213, LEGACY)),
        (
            ["torch-xpu"],
            [LEGACY, "torch215-cu132-x86_64-linux"],
            "",
            ("torch-xpu", LEGACY),
        ),
    ],
)
def test_select_from_built_bundle(built, shells, requested, expected):
    assert xpu_ci.select_variant(built, shells, requested) == expected


@pytest.mark.parametrize(
    "shells, requested",
    [
        ([TORCH_213], ""),
        (["torch212-xpu20261-x86_64-linux"], ""),
        ([TORCH_215], "2.13"),
    ],
)
def test_incompatible_torch_or_oneapi_fails(shells, requested):
    with pytest.raises(ValueError, match="No XPU test environment"):
        xpu_ci.select_variant([ABI_213], shells, requested)


def test_package_and_run_local_variant(tmp_path, monkeypatch):
    kernel = tmp_path / "kernel"
    source = kernel / "src"
    variant = kernel / "build" / ABI_213
    variant.mkdir(parents=True)
    (variant / "metadata.json").write_text("{}")
    (source / "tests").mkdir(parents=True)
    (source / "tests/test_kernel.py").touch()
    (source / "pytest.ini").touch()
    (source / "build.toml").write_text(
        '[general]\nversion = 3\n[general.hub]\nrepo-id = "org/kernel"'
    )
    (kernel / "flake.lock").write_text(
        json.dumps({"nodes": {"kernel-builder": {"locked": {"rev": "abc"}}}})
    )
    monkeypatch.setattr(
        xpu_ci,
        "nix_eval",
        lambda k, attr, expr: {} if attr.endswith(TORCH_215) else [TORCH_215],
    )
    output = tmp_path / "artifact"
    xpu_ci.prepare(
        SimpleNamespace(kernel=kernel, source=source, output=output, torch="")
    )
    monkeypatch.chdir(output)
    with tarfile.open("kernel.tar") as archive:
        assert {
            "tests/test_kernel.py",
            "build.toml",
            "pytest.ini",
            "xpu_ci.py",
            f"build/{ABI_213}/metadata.json",
        } <= set(archive.getnames())
        archive.extractall(filter="data")
    assert json.loads(Path("environment.json").read_text())["loader_rev"] == "abc"

    def load(repo_id, *, version):
        assert (repo_id, version) == ("org/kernel", 3)
        assert xpu_ci.os.environ["LOCAL_KERNELS"] == f"org/kernel={output}/build"
        return SimpleNamespace(__file__=output / "build" / ABI_213 / "__init__.py")

    monkeypatch.setenv("LOCAL_KERNELS", "")
    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(get_kernel=load))
    xpu = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "B60")
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(xpu=xpu, __version__="2.15.0+xpu")
    )

    def failed_suite(args):
        assert args == ["-v", "-m", "kernels_ci", "tests"]
        return pytest.ExitCode.TESTS_FAILED

    monkeypatch.setattr(pytest, "main", failed_suite)
    assert xpu_ci.run_tests() == pytest.ExitCode.TESTS_FAILED
    xpu.is_available = lambda: False
    with pytest.raises(RuntimeError, match="Intel GPU"):
        xpu_ci.run_tests()
