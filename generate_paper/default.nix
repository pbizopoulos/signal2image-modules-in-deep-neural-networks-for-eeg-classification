{ inputs, pkgs, ... }:
let
  python = pkgs.python3;
in
inputs.flake-conventions.lib.mkPythonPackage {
  inherit pkgs;
  executable = true;
  meta = {
    description = "Signal2Image Modules in Deep Neural Networks for EEG Classification";
    homepage = "https://arxiv.org/abs/1904.13216";
    longDescription = ''
      Publication: https://ieeexplore.ieee.org/abstract/document/8856620/
    '';
  };
  nativeCheckInputs = [
    python.pkgs.pandas-stubs
    python.pkgs.scipy-stubs
  ];
  propagatedBuildInputs = [
    inputs.flake-conventions.packages.${pkgs.stdenv.hostPlatform.system}.manuscript
    python.pkgs.jinja2
    python.pkgs.matplotlib
    python.pkgs.numpy
    python.pkgs.pandas
    python.pkgs.pillow
    python.pkgs.scipy
    python.pkgs.torch
    python.pkgs.torchvision
  ];
  src = ./.;
}
