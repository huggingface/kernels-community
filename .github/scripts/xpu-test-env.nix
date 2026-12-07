# The B60 container installs with pip. Read the wheel and pythonCheckInputs
# from the same test shell that kernel-builder uses for this Torch variant.
shell:
let
  # mkShell normally reduces buildInputs to their dev outputs. Keep the original
  # python.withPackages environment so we can ask it for its direct inputs.
  python =
    (shell.overrideAttrs (old: {
      passthru.testPython = builtins.head old.buildInputs;
    })).testPython;
  direct = (python.override { requiredPythonModules = packages: packages; }).paths;
  packages = builtins.filter (p: p ? pname) direct;
  torch = builtins.head (builtins.filter (p: p.pname == "torch") packages);
  extra = builtins.filter (p: p.pname != "torch" && p.pname != "kernels") packages;
in
{
  python = python.pythonVersion;
  # Including the URL supports RC wheels hosted outside the public PyTorch index.
  wheel = torch.src.url;
  requirements = python.pkgs.lib.unique (map (p: p.pname) extra);
}
