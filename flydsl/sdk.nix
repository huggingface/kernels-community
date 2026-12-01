{
  lib,
  stdenv,

  closureInfo,
  kernel-port,
  removeReferencesTo,

  # The native FlyDSL build (Python package with the extensions), and the LLVM it
  # was built against.
  native,
  llvm,
  version,

  # The build variant to produce, e.g. `sdk-rocm-7.0-cpython-3.12-abi3-x86_64-linux`.
  variant,

  # Unique ID for the SDK build variant.
  sdkId,
}:

let
  kernelName = "flydsl";

  buildClosure = closureInfo {
    rootPaths = [
      native
      llvm
    ];
  };
in
stdenv.mkDerivation {
  pname = "${kernelName}-kernel-${variant}";
  inherit version;

  dontUnpack = true;

  # Keep the binaries as shipped, except for the RPATH changes below.
  dontFixup = true;

  nativeBuildInputs = [
    kernel-port
    removeReferencesTo
  ];

  allowedReferences = [ ];

  inherit variant sdkId;

  installPhase = ''
    runHook preInstall

    mkdir -p $out
    variantDir=$out/$variant
    kernel-port ${./sdk.kdl} --dir ${native}/python_packages --out $variantDir --ephemeral
    chmod -R u+w $variantDir

    libsDir=$variantDir/_mlir/_mlir_libs
    rm $libsDir/.stubs_generated

    # Needed by libmlir_c_runner_utils.so, not copied by the FlyDSL build.
    cp ${llvm}/lib/libmlir_apfloat_wrappers.so.* $libsDir/
    chmod -R u+w $variantDir

    # Replace the RPATHs, which reference the build directory and the Nix store,
    # by one that is relative to the library. Also strip the libraries.
    for lib in $libsDir/*.so $libsDir/*.so.*; do
      patchelf --set-rpath '$ORIGIN' $lib
      strip --strip-unneeded $lib
    done

    # Remove any paths from the toolchain, LLVM, Python, etc. that are
    # embedded in the binaries (e.g. in asserts). The SDK cannot refer
    # to anything in the Nix store, or future fetches will fail.
    removeRefs=()
    while read -r path; do
      removeRefs+=(-t "$path")
    done < ${buildClosure}/store-paths
    for lib in $libsDir/*.so $libsDir/*.so.*; do
      remove-references-to "''${removeRefs[@]}" $lib
    done

    runHook postInstall
  '';

  meta = {
    description = "FlyDSL SDK (build variant ${variant})";
    homepage = "https://github.com/ROCm/FlyDSL";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ fromSource ];
    platforms = [ "x86_64-linux" ];
  };
}
