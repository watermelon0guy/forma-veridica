{
  description = "forma-veridica: stereo camera calibration and 3D reconstruction";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems =
        f:
        nixpkgs.lib.genAttrs systems (
          system:
          f (
            import nixpkgs {
              inherit system;
              overlays = [ (import rust-overlay) ];
              config = {
                microsoftVisualStudioLicenseAccepted = true;
                allowUnfreePredicate =
                  pkg:
                  builtins.elem (nixpkgs.lib.getName pkg) [
                    "win-sdk"
                    "xwin-fetch-msvc"
                  ];
              };
            }
          )
        );
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          winTarget = "x86_64-pc-windows-msvc";
          winTargetEnv = "x86_64_pc_windows_msvc";
          llvm = pkgs.llvmPackages;
          winSdk = pkgs.windows.sdk;

          appVersion = (builtins.fromTOML (builtins.readFile ./app/Cargo.toml)).package.version;

          # URL манифеста обновлений по умолчанию - GitHub Releases (`latest/download/manifest.json`).
          # Хостинг не прибит гвоздями: для Forgejo или собственного HTTPS-сервера URL можно переопределить:
          #   1) правкой `defaultUpdateManifestUrl` ниже;
          #   2) однострочной сборкой через `overrideUpdateUrl` без правки `flake.nix`:
          #      nix build --impure --expr "(builtins.getFlake \"git+file://${PWD}\").packages.x86_64-linux.windows.overrideUpdateUrl \"https://example.com/forma-veridica/manifest.json\""
          #   3) при прямой сборке через cargo - через переменную окружения `FORMA_VERIDICA_UPDATE_URL`.
          defaultUpdateManifestUrl = "https://github.com/watermelon0guy/forma-veridica/releases/latest/download/manifest.json";

          rustWin = pkgs.rust-bin.stable.latest.default.override {
            targets = [ winTarget ];
          };

          # Минимальный статический FFmpeg (LGPL, белый список видеодемуксеров/декодеров/парсеров + swscale),
          # кросс-скомпилированный под x86_64-pc-windows-msvc со статическим CRT (/MT).
          ffmpegWinStatic = pkgs.stdenv.mkDerivation {
            pname = "ffmpeg-win-static";
            version = pkgs.ffmpeg.version;
            src = pkgs.ffmpeg.src;

            nativeBuildInputs = [
              llvm.clang-unwrapped
              llvm.lld
              llvm.llvm
              pkgs.nasm
            ];

            configurePhase = ''
              runHook preConfigure
              ./configure \
                --prefix="$out" \
                --enable-cross-compile \
                --target-os=win64 \
                --arch=x86_64 \
                --toolchain=msvc \
                --cc=clang-cl \
                --cxx=clang-cl \
                --ld=lld-link \
                --ar=llvm-ar \
                --nm=llvm-nm \
                --ranlib=llvm-ranlib \
                --strip=true \
                --host-cc="$CC" \
                --extra-cflags="--target=${winTarget} /MT /Gy /Gw /vctoolsdir ${winSdk}/crt /winsdkdir ${winSdk}/sdk -Wno-unused-command-line-argument" \
                --extra-ldflags="/libpath:${winSdk}/crt/lib/x64 /libpath:${winSdk}/sdk/lib/um/x64 /libpath:${winSdk}/sdk/lib/ucrt/x64" \
                --enable-static \
                --disable-shared \
                --disable-programs \
                --disable-doc \
                --disable-autodetect \
                --disable-avdevice \
                --disable-avfilter \
                --disable-swresample \
                --disable-network \
                --disable-debug \
                --disable-everything \
                --enable-protocol=file \
                --enable-bsf=extract_extradata \
                --enable-demuxer=mov,matroska,avi,mpegts,mpegtsraw,mpegps,mpegvideo,flv,asf,rawvideo,mjpeg,mpjpeg,h264,hevc,image2,image2pipe,ogg,m4v,yuv4mpegpipe,dv,ivf \
                --enable-decoder=h264,hevc,mjpeg,mjpegb,mpeg4,msmpeg4v1,msmpeg4v2,msmpeg4v3,mpeg1video,mpeg2video,vp8,vp9,ffv1,huffyuv,ffvhuff,utvideo,rawvideo,prores,dnxhd,qtrle,wmv1,wmv2,wmv3,vc1,flv,theora,bmp,tiff,ppm,pgm,pbm,sgi,targa,v210,r210,r10k,dvvideo,magicyuv,lagarith,cfhd,jpegls \
                --enable-parser=h264,hevc,mjpeg,mpeg4video,mpegvideo,vp8,vp9,vp3,vc1,bmp,dnxhd,ffv1,h263,pnm,prores
              runHook postConfigure
            '';

            buildPhase = ''
              runHook preBuild
              make -j "$NIX_BUILD_CORES"
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              make install
              # rustc под windows-msvc ищет <name>.lib, а FFmpeg ставит lib<name>.a.
              for f in "$out"/lib/lib*.a; do
                [ -e "$f" ] || continue
                base="$(basename "$f" .a)"
                ln -s "$(basename "$f")" "$out/lib/''${base#lib}.lib"
              done
              cp LICENSE.md COPYING.LGPLv2.1 "$out/"
              runHook postInstall
            '';

            dontFixup = true;
          };

          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./app
              ./lib_cv
              ./lib_pipeline
              ./lib_ui
              ./xtask
            ];
          };

          clangMajor = pkgs.lib.versions.major llvm.clang-unwrapped.version;
          clangResourceDir = "${llvm.clang-unwrapped.lib}/lib/clang/${clangMajor}";

          mkWindowsPackage =
            {
              enableSelfUpdate ? true,
              updateManifestUrl ? "",
            }:
            let
              cargoFeatures = if enableSelfUpdate then "static-ffmpeg,self-update" else "static-ffmpeg";
            in
            pkgs.stdenv.mkDerivation (
              {
                pname =
                  if enableSelfUpdate then
                    "forma-veridica-windows"
                  else
                    "forma-veridica-windows-no-updater";
                version = appVersion;
                inherit src;

                cargoDeps = pkgs.rustPlatform.importCargoLock {
                  lockFile = ./Cargo.lock;
                };

                nativeBuildInputs = [
                  pkgs.rustPlatform.cargoSetupHook
                  rustWin
                  llvm.clang-unwrapped
                  llvm.lld
                  llvm.llvm
                ];

                # Для ffmpeg-sys-next: FFMPEG_DIR указывает на статические include/ и lib/*.lib.
                FFMPEG_DIR = "${ffmpegWinStatic}";
                LIBCLANG_PATH = "${llvm.libclang.lib}/lib";

                # Только target-specific переменные: хостовый CC из stdenv нужен build.rs
                # (ffmpeg-sys-next компилирует и запускает check.c на хосте Linux).
                "CC_${winTargetEnv}" = "${llvm.clang-unwrapped}/bin/clang-cl";
                "CXX_${winTargetEnv}" = "${llvm.clang-unwrapped}/bin/clang-cl";
                "AR_${winTargetEnv}" = "${llvm.llvm}/bin/llvm-lib";
                "CFLAGS_${winTargetEnv}" = "--target=${winTarget} /MT /Gy /Gw -Wno-unused-command-line-argument /vctoolsdir ${winSdk}/crt /winsdkdir ${winSdk}/sdk";
                "CXXFLAGS_${winTargetEnv}" = "--target=${winTarget} /MT /Gy /Gw -Wno-unused-command-line-argument /vctoolsdir ${winSdk}/crt /winsdkdir ${winSdk}/sdk";

                CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = "${llvm.lld}/bin/lld-link";
                CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = pkgs.lib.concatStringsSep " " [
                  "-C"
                  "target-feature=+crt-static"
                  "-Lnative=${winSdk}/crt/lib/x64"
                  "-Lnative=${winSdk}/sdk/lib/um/x64"
                  "-Lnative=${winSdk}/sdk/lib/ucrt/x64"
                  "-Lnative=${ffmpegWinStatic}/lib"
                  "-l"
                  "bcrypt"
                ];

                "BINDGEN_EXTRA_CLANG_ARGS_${winTargetEnv}" = pkgs.lib.concatStringsSep " " [
                  "--target=${winTarget}"
                  "-fms-compatibility"
                  "-fms-extensions"
                  "-resource-dir=${clangResourceDir}"
                  "-isystem${clangResourceDir}/include"
                  "-isystem${winSdk}/crt/include"
                  "-isystem${winSdk}/sdk/include/ucrt"
                  "-isystem${winSdk}/sdk/include/um"
                  "-isystem${winSdk}/sdk/include/shared"
                  "-I${ffmpegWinStatic}/include"
                ];

                buildPhase = ''
                  runHook preBuild
                  cargo build \
                    --release \
                    --offline \
                    --frozen \
                    --target ${winTarget} \
                    --package forma-veridica \
                    --bin forma-veridica \
                    --features ${cargoFeatures} \
                    -j "$NIX_BUILD_CORES"
                  runHook postBuild
                '';

                installPhase = ''
                  runHook preInstall
                  mkdir -p "$out"
                  cp "target/${winTarget}/release/forma-veridica.exe" "$out/"
                  cp "${ffmpegWinStatic}/COPYING.LGPLv2.1" "$out/FFMPEG-LICENSE.txt"
                  runHook postInstall
                '';

                # Не трогаем Windows PE-файлы линуксовыми patchelf / strip.
                dontFixup = true;

                passthru = pkgs.lib.optionalAttrs enableSelfUpdate {
                  overrideUpdateUrl =
                    url:
                    mkWindowsPackage {
                      enableSelfUpdate = true;
                      updateManifestUrl = url;
                    };
                };
              }
              // pkgs.lib.optionalAttrs (enableSelfUpdate && updateManifestUrl != "") {
                FORMA_VERIDICA_UPDATE_URL = updateManifestUrl;
              }
            );
        in
        {
          windows = mkWindowsPackage {
            enableSelfUpdate = true;
            updateManifestUrl = defaultUpdateManifestUrl;
          };
          windows-no-updater = mkWindowsPackage {
            enableSelfUpdate = false;
          };
        }
      );

      devShells = forAllSystems (
        pkgs:
        let
          # Runtime-библиотеки для GUI-приложений (eframe / wgpu / winit / rfd) на Wayland и XWayland.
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
            dbus.lib
          ];
        in
        {
          default = pkgs.mkShell {
            nativeBuildInputs = with pkgs; [
              rustc
              cargo
              clippy
              rustfmt
              rust-analyzer
              pkg-config
              llvmPackages.clang
              ffmpeg
              zstd
            ];

            buildInputs =
              (with pkgs; [
                ffmpeg.dev
                llvmPackages.libclang
                openssl.dev
              ])
              ++ guiRuntimeLibs;

            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
            RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";

            shellHook = ''
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath guiRuntimeLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              if [ -d /run/opengl-driver/lib ]; then
                export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/run/opengl-driver/lib"
              fi
            '';
          };
        }
      );
    };
}
