{ conventions, pythonPackages, ... }:
{
  builder = "python";
  dependencies = [
    conventions.manuscript
    pythonPackages.jinja2
    pythonPackages.matplotlib
    pythonPackages.numpy
    pythonPackages.pandas
    pythonPackages.scipy
    pythonPackages.torch
    pythonPackages.torchvision
  ];
  meta = {
    description = "Signal2Image Modules in Deep Neural Networks for EEG Classification";
    homepage = "https://arxiv.org/abs/1904.13216";
    longDescription = ''
      Publication: https://ieeexplore.ieee.org/abstract/document/8856620/
    '';
  };
  testInputs = [
    pythonPackages.pandas-stubs
    pythonPackages.scipy-stubs
  ];
}
