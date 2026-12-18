{
  description = "forma-veridica: stereo camera calibration and 3D reconstruction";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};

      # Runtime-библиотеки для GUI-приложений (eframe / wgpu / winit) на Wayland и XWayland.
      guiRuntimeLibs = with pkgs; [
        wayland
        libxkbcommon
        libGL
        vulkan-loader
        libx11
        libxcursor
        libxi
        libxrandr
        fontconfig
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        nativeBuildInputs = with pkgs; [
          pkg-config
          llvmPackages.clang
          ffmpeg
        ];

        buildInputs =
          (with pkgs; [
            ffmpeg.dev
            llvmPackages.libclang
          ])
          ++ guiRuntimeLibs;

        LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";

        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath guiRuntimeLibs}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
