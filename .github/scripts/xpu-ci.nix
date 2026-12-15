# Export one runnable closure with the kernel's ci-test and B60 userspace.
{ kernel, variant }:
let
  flake = builtins.getFlake kernel;
  ciTest = flake.packages.x86_64-linux.ciTests.${variant};
  python = builtins.head flake.devShells.x86_64-linux.testShells.${variant}.buildInputs;
  inherit (python.pkgs) pkgs;
  inherit (python.pkgs.torch) xpuPackages;
  inherit (pkgs) level-zero;

  # Triton's launcher looks for SYCL headers and libsycl under compiler/latest.
  oneapi = pkgs.runCommand "xpu-test-oneapi" { } ''
    mkdir -p "$out/compiler/latest"
    ln -s ${xpuPackages.intel-oneapi-compiler-dpcpp-cpp-common}/include "$out/compiler/latest/include"
    ln -s ${xpuPackages.intel-oneapi-compiler-dpcpp-cpp-runtime}/lib "$out/compiler/latest/lib"
    test -f "$out/compiler/latest/include/sycl/sycl.hpp"
    test -f "$out/compiler/latest/lib/libsycl.so"
  '';
in
pkgs.writeShellScriptBin "ci-test-xpu" ''
  set -eu
  export PATH="${pkgs.stdenv.cc}/bin:$PATH"
  export ONEAPI_ROOT=${oneapi}
  export LEVEL_ZERO_V1_SDK_PATH=${level-zero}
  export LIBRARY_PATH=${level-zero}/lib
  # ci-test clears LD_LIBRARY_PATH. Load the Level Zero loader by its store
  # path and tell it where ocloc installed the matching Intel GPU driver.
  export LD_PRELOAD=${level-zero}/lib/libze_loader.so.1
  export ZE_ENABLE_ALT_DRIVERS=${xpuPackages.ocloc}/lib/libze_intel_gpu.so.1
  if ! ${python}/bin/python -c 'import torch; print(torch.xpu.get_device_name()); torch.ones(1, device="xpu").item()'; then
    ${pkgs.coreutils}/bin/ls -l /dev/dri/ /sys/class/drm/ || true
    LD_DEBUG=files UR_LOG_LOADER='level:debug;output:stderr' ZEL_LOADER_LOG_CONSOLE=1 ZEL_LOADER_LOGGING_LEVEL=trace \
      ${python}/bin/python -c 'import torch; print("XPU device count:", torch.xpu.device_count())' 2> xpu-loader.log
    ${pkgs.gnugrep}/bin/grep -Ei 'error|warn|ze_intel|ze_loader|ur_adapter|libdrm|libigd|libudev|libpci|libigc' xpu-loader.log || true
    ZEL_LOADER_LOG_CONSOLE=1 ZEL_LOADER_LOGGING_LEVEL=trace ${python}/bin/python - <<'PY'
  import ctypes
  import os
  driver = ctypes.CDLL(os.environ["ZE_ENABLE_ALT_DRIVERS"])
  loader = ctypes.CDLL(os.environ["LD_PRELOAD"])
  print("zeInit:", hex(loader.zeInit(1)), flush=True)
  count = ctypes.c_uint32()
  print("zeDriverGet:", hex(loader.zeDriverGet(ctypes.byref(count), None)), "drivers:", count.value, flush=True)
  PY
    exit 1
  fi
  exec ${ciTest}/bin/ci-test
''
