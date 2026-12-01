{
  description = "Flake for the FlyDSL SDK (built from source)";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels/kernel-port-extensions";
  };

  outputs =
    { self, kernel-builder }:
    let
      inherit (kernel-builder.inputs.nixpkgs) lib;

      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];

      version = "0.5.0";

      # Torch/ROCm versions that the SDK is built for (and that are used to
      # load-check and test it, Torch is only needed for that). One entry for
      # each ROCm version: the one with the newest Torch.
      #
      # ROCm 7.0 and later.
      # NOTE: ROCm 7.0 up to 7.2 provide libamdhip64.so.7. Newer versions are
      # packaged differently, check that this works for them.
      torchVersions =
        versions:
        let
          candidates = lib.filter (
            version:
            version.system == "x86_64-linux"
            && version ? rocmVersion
            && lib.versionAtLeast version.rocmVersion "7.0"
          ) versions;

          # Prefer newer Torch versions over older, older ROCm versions over newer.
          preferred = lib.sort (
            a: b:
            if a.torchVersion != b.torchVersion then
              builtins.compareVersions a.torchVersion b.torchVersion > 0
            else
              builtins.compareVersions a.rocmVersion b.rocmVersion < 0
          ) candidates;
        in
        map (rocmVersion: lib.findFirst (version: version.rocmVersion == rocmVersion) null preferred) (
          lib.unique (map (version: version.rocmVersion) preferred)
        );

      mkVariant =
        {
          buildSet,
          variant,
          sdkId,
        }:
        let
          inherit (buildSet) pkgs;

          flydslSrc = pkgs.callPackage ./src.nix { inherit version; };
          llvm = pkgs.callPackage ./llvm.nix { inherit flydslSrc; };
          native = pkgs.callPackage ./flydsl.nix { inherit flydslSrc llvm sdkId; };
        in
        pkgs.callPackage ./sdk.nix {
          inherit
            sdkId
            variant
            version
            native
            llvm
            ;
        };
    in
    kernel-builder.lib.genSdkFlakeOutputs {
      inherit self torchVersions mkVariant;

      name = "flydsl";
      repoId = "kernels-sdk/flydsl";

      version = 1;
      license = "Apache-2.0";
      upstream = "https://github.com/ROCm/FlyDSL";

      # FlyDSL generates device code at runtime. These are the GPUs that its
      # README lists as tested (MI300X, MI350/MI355X, Radeon AI PRO R9700, gfx1250).
      archs.rocm = [
        "gfx942"
        "gfx950"
        "gfx1201"
        "gfx1250"
      ];

      # Upstream ships an abi3 wheel for Python 3.12.
      python = {
        version = "3.12";
        abi = "abi3";
      };

      mkTests = _: ./tests;
    }
    // {
      formatter = lib.genAttrs systems (
        system: kernel-builder.inputs.nixpkgs.legacyPackages.${system}.nixfmt-tree
      );
    };
}
