"""Build a local cpp-metal variant without Nix. Run from the kernel directory."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils.cpp_extension import include_paths, library_paths

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
torch_version = "".join(torch.__version__.split(".")[:2])
dest = root / "build" / f"torch{torch_version}-metal-aarch64-darwin"
native = Path("fla_metal")
package = Path("torch-ext/fla_metal")
digest = hashlib.sha256()
for path in sorted(
    [*native.glob("*.*"), *Path("torch-ext").glob("*.*"), *package.glob("*.py")]
):
    digest.update(path.read_bytes())
namespace = "_fla_metal_" + digest.hexdigest()[:12]


def run(*args):
    subprocess.run(["xcrun", "-sdk", "macosx", *args], check=True)


with TemporaryDirectory() as tmp:
    work = Path(tmp)
    # Local load_library needs only static Torch registration. kernel-builder
    # supplies the Python extension initializer in packaged builds.
    (work / "registration.h").write_text(
        "#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)\n"
        "#define REGISTER_EXTENSION(ns)\n"
    )
    sources = [
        native / "fla_metal.cpp",
        native / "dispatch.mm",
        Path("torch-ext/torch_binding.cpp"),
    ]
    lib = library_paths()[0]
    run(
        "clang++",
        "-std=c++20",
        "-O3",
        "-bundle",
        "-fPIC",
        f"-DTORCH_EXTENSION_NAME={namespace}",
        *(f"-I{p}" for p in [work, native, "torch-ext", *include_paths()]),
        *sources,
        f"-L{lib}",
        f"-Wl,-rpath,{lib}",
        "-ltorch_cpu",
        "-ltorch",
        "-lc10",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        work / f"{namespace}.so",
    )
    objects = []
    for shader in sorted(native.glob("*.metal")):
        obj = work / shader.with_suffix(".air").name
        run("metal", "-std=metal4.0", "-c", shader, "-o", obj)
        objects.append(obj)
    run("metallib", *objects, "-o", work / "fla.metallib")
    dest.mkdir(parents=True, exist_ok=True)
    for path in [
        *package.glob("*.py"),
        work / f"{namespace}.so",
        work / "fla.metallib",
    ]:
        shutil.copyfile(path, dest / path.name)

(dest / "_ops.py").write_text(f"""from pathlib import Path
import torch
torch.ops.load_library(str(Path(__file__).with_name("{namespace}.so")))
ops = torch.ops.{namespace}
def add_op_namespace_prefix(name):
    return "{namespace}::" + name
""")
metadata = {
    "python-depends": [],
    "kernel-depends": [],
    "name": "fla-metal",
    "version": 1,
    "id": namespace,
    "build-layout": "files",
    "license": "MIT",
    "backend": {"type": "metal"},
}
(dest / "metadata.json").write_text(json.dumps(metadata))
print(dest)
