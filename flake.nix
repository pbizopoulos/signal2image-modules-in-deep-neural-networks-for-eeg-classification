{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
