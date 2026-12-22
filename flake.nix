{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        packages.generate_paper.files = [ "ms.pdf" ];
        repository = "github.com/pbizopoulos/signal2image-modules-in-deep-neural-networks-for-eeg-classification";
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
