# Packaged port: the prebuilt game binaries (build.sh first), the start-up scripts and the GTK4
# launcher, with their whole Nix closure and Mesa's Vulkan drivers. `bash packaging/appimage.sh`
# turns it into an AppImage (Steam Deck); `nix-build packaging` alone gives result/bin/bine.
{ pkgs ? import <nixpkgs> { }
  # Store paths the prebuilt binaries load libraries from (their RUNPATHs), written by
  # appimage.sh. Nix only finds references to its inputs, and the binaries were built outside.
, runtimePaths ? (if builtins.pathExists ./runtime-paths.nix then import ./runtime-paths.nix else [ ])
  # Licence tree collected by packaging/collect-licenses.sh: bine, bine-ps4, bine-sdk and
  # THIRD_PARTY. appimage.sh passes it; a bare `nix-build packaging` falls back to this
  # repository's files only.
, licenses ? null
}:
let
  lib = pkgs.lib;
  root = ./..;
  # No FSR 4.1.1 model data: it is extracted from AMD's DLLs and never ships in a public build.
  assetDirs = [ "scripts" "patches" "fsr4_shaders" "launcher" "tools/fsr4cap" "games" "profiles" "include" ];
  # Only what the package needs (the tree also holds builds, profiles and captures).
  wanted = [
    "run.sh" "VERSION" "LICENSE" "NOTICE" "AUTHORS.md" "README-PLAYER.md" "shader_recipes.bin"
    "image_shapes.txt" "out" "out/bb-probe" "out/bb-gpu-capabilities" "out/build-id" "out/gpu"
    "out/gpu/libbbgpu.so" "out/gpu/libbine_core.so" "tools" "tools/collect-logs.sh" "src" "include/bine/mod_api.h"
  ] ++ assetDirs;
  # DLSS (a build with DLSS_SDK_ROOT): the bridge, NVIDIA's runtime library and its license, as
  # NVIDIA's RTX SDK license allows in an application. Without them the launcher lets the player
  # choose NVIDIA's library (the bridge is still needed).
  dlssFiles = [ "out/libbbport_dlss.so" "out/NVIDIA-DLSS-LICENSE.txt" ];
  isNgx = rel: lib.hasPrefix "out/libnvidia-ngx-dlss.so." rel || lib.hasPrefix "out/libnvidia-ngx-dlssg.so." rel;
  src = builtins.path {
    name = "bine-src";
    path = root;
    filter = path: type:
      let rel = lib.removePrefix (toString root + "/") (toString path);
      in (builtins.elem rel wanted || builtins.elem rel dlssFiles || isNgx rel
        || lib.any (dir: lib.hasPrefix (dir + "/") rel) assetDirs)
        # Other games' saves and prepared images (games/<game>/data) stay out.
        && builtins.match "games/[^/]+/data(/.*)?" rel == null;
  };
  python = pkgs.python3.withPackages (ps: [ ps.pygobject3 ]);
  # FSR 4.1.1 from the user's own AMD DLL (the launcher's button, tools/fsr4cap/build_assets.sh):
  # its two tools built here, so that the package needs no compiler and no network for it. Proton
  # (GE-Proton 10+) and Steam's runtime come from the user's Steam. On NixOS the recording runs
  # on the host (systemd-run --user, below on PATH; umu-launcher from the host's nix-shell).
  dxilSpirv = pkgs.stdenv.mkDerivation {
    pname = "dxil-spirv";
    version = "0-unstable-7dc5278";
    src = pkgs.fetchFromGitHub {
      owner = "HansKristian-Work";
      repo = "dxil-spirv";
      rev = "7dc52786cdb1f53c54dd5c5c2698dff00ea5f0a3";
      fetchSubmodules = true;
      hash = "sha256-vdSMp6QusmVTGpcl9jr+wQUQy5HLWwjr/5TI8ARMWRI=";
    };
    patches = [ ../tools/fsr4cap/dxil-spirv-class-bindings.patch ];
    nativeBuildInputs = [ pkgs.cmake pkgs.ninja pkgs.python3 ];
    # The CLI and the shared library it links (its own install rules set the RUNPATH).
  };
  fsr4capExe = pkgs.runCommand "fsr4cap.exe" {
    nativeBuildInputs = [ pkgs.pkgsCross.mingwW64.buildPackages.gcc ];
  } ''
    f=${../tools/fsr4cap}
    x86_64-w64-mingw32-gcc -std=c11 -O1 -Wall -I$f/ffx/api/include -I$f/ffx/upscalers/include \
      $f/fsr4cap.c $f/capture.c $f/rootsig.c -o $out -ld3d12 -ldxguid -static
  '';
  # Mesa's Vulkan drivers come with the package (RADV and ANV); bbport_vulkan.py adds the host
  # NVIDIA ICD and only its vendor libraries (matching the host's kernel module). Only the two
  # drivers, not the whole Mesa: its OpenGL drivers and LLVM were ~800 MB of the package. RADV
  # without LLVM (it compiles with ACO; LLVM was only an optional backend); the drivers' one
  # reference to Mesa's store path (share/drirc.d, per-application tweaks: none for this game)
  # is removed.
  mesaVulkan = (pkgs.mesa.override {
    galliumDrivers = [ "radeonsi" "iris" "llvmpipe" "zink" ];
    # Dozen (microsoft-experimental) only because the recipe expects its spirv2dxil output.
    vulkanDrivers = [ "amd" "intel" "microsoft-experimental" ];
  }).overrideAttrs (old: {
    mesonFlags = old.mesonFlags ++ [ "-Damd-use-llvm=false" ];
  });
  vulkanDrivers = pkgs.runCommand "bbport-vulkan-drivers" {
    nativeBuildInputs = [ pkgs.removeReferencesTo pkgs.jq ];
  } ''
    mkdir -p $out/lib $out/share/vulkan/icd.d
    for name in radeon intel; do
      cp ${mesaVulkan}/lib/libvulkan_$name.so $out/lib/
      chmod u+w $out/lib/libvulkan_$name.so
      remove-references-to -t ${mesaVulkan} $out/lib/libvulkan_$name.so
      jq ".ICD.library_path = \"$out/lib/libvulkan_$name.so\"" \
        ${mesaVulkan}/share/vulkan/icd.d/''${name}_icd.x86_64.json > $out/share/vulkan/icd.d/''${name}_icd.x86_64.json
    done
    # Mesa's anti-lag layer (VK_AMD_anti_lag: AMD Anti-Lag 2 on any Mesa driver). The game finds
    # it through BB_BUNDLED_VK_LAYER_PATH and switches it on itself (vulkan/platform.cpp).
    # Mesa 26.3 no longer ships it: skipped then.
    mkdir -p $out/share/vulkan/implicit_layer.d
    if [ -e ${mesaVulkan}/lib/libVkLayer_MESA_anti_lag.so ]; then
      cp ${mesaVulkan}/lib/libVkLayer_MESA_anti_lag.so $out/lib/
      chmod u+w $out/lib/libVkLayer_MESA_anti_lag.so
      remove-references-to -t ${mesaVulkan} $out/lib/libVkLayer_MESA_anti_lag.so
      jq ".layer.library_path = \"$out/lib/libVkLayer_MESA_anti_lag.so\"" \
        ${mesaVulkan}/share/vulkan/implicit_layer.d/VkLayer_MESA_anti_lag.json \
        > $out/share/vulkan/implicit_layer.d/VkLayer_MESA_anti_lag.json
    fi
  '';
  icds = lib.concatMapStringsSep ":" (name: "${vulkanDrivers}/share/vulkan/icd.d/${name}")
    [ "radeon_icd.x86_64.json" "intel_icd.x86_64.json" ];
  # MangoHud (its Vulkan layer, XDG_DATA_DIRS) without its 32-bit half: the game is 64-bit.
  # xdg-utils (Perl, ~55 MB) only opens links: the host's xdg-open instead.
  # libdecor without its GTK 3 plugin (as in shell.nix) for MangoHud's glfw: GTK 3, tinysparql, ICU.
  libdecor = pkgs.libdecor.overrideAttrs (old: {
    buildInputs = lib.remove pkgs.gtk3 old.buildInputs;
    mesonFlags = old.mesonFlags ++ [ "-Dgtk=disabled" ];
  });
  mangohud = pkgs.mangohud.override {
    lowerBitnessSupport = false;
    glfw = pkgs.glfw.override { inherit libdecor; };
    xdg-utils = pkgs.writeShellScriptBin "xdg-open" ''
      host=$(command -v xdg-open) && exec "$host" "$@"
      exit 1
    '';
  };
  # The launcher's GTK without GStreamer (video playback: flite, x265, ... ~200 MB), printing and
  # the search indexer, which it never uses; libadwaita on top of it.
  gtk4 = (pkgs.gtk4.override { cupsSupport = false; trackerSupport = false; }).overrideAttrs (old: {
    buildInputs = lib.filter (p: !(lib.hasPrefix "gst-" (p.pname or ""))) old.buildInputs;
    mesonFlags = old.mesonFlags ++ [ "-Dmedia-gstreamer=disabled" ];
    # GTK's demo apps' menu entries and AppStream data: AppImage managers showed the port as
    # "GTK Demo" (org.gtk.Demo4.appdata.xml in the closure).
    postInstall = (old.postInstall or "") + ''
      rm -f $out/share/applications/org.gtk.*.desktop $out/share/metainfo/org.gtk.*.xml
    '';
  });
  libadwaita = pkgs.libadwaita.override { inherit gtk4; };
  # Fonts: bundled DejaVu and Adwaita plus the host's usual font directories, but not the host's
  # /etc/fonts: on NixOS it names fonts in the host's /nix/store, which the AppImage hides behind
  # its own store in some environments (Steam's FHS sandbox), and the launcher showed boxes.
  fontsConf = pkgs.writeText "bbport-fonts.conf" ''
    <?xml version="1.0"?>
    <!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
    <fontconfig>
      <dir>${pkgs.dejavu_fonts}/share/fonts</dir>
      <dir>${pkgs.adwaita-fonts}/share/fonts</dir>
      <dir>/usr/share/fonts</dir>
      <dir>/usr/local/share/fonts</dir>
      <dir prefix="xdg">fonts</dir>
      <cachedir prefix="xdg">bbport/fontconfig</cachedir>
      <include ignore_missing="yes">${pkgs.fontconfig.out}/etc/fonts/conf.d</include>
    </fontconfig>
  '';
  # Environment the closure needs on any host: icon themes, SVG icon loader, fonts (above) and
  # a UTF-8 locale built into glibc.
  common = ''
      --prefix XDG_DATA_DIRS : ${mangohud}/share:${pkgs.adwaita-icon-theme}/share:${pkgs.hicolor-icon-theme}/share:${gtk4}/share/gsettings-schemas/${gtk4.name} \
      --set-default GDK_PIXBUF_MODULE_FILE ${pkgs.librsvg}/${pkgs.gdk-pixbuf.moduleDir}.cache \
      --set-default FONTCONFIG_FILE ${fontsConf} \
      --set-default LC_ALL C.UTF-8 \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.libglvnd pkgs.libx11 pkgs.libxext ]} \
      --set BB_VULKANINFO ${pkgs.vulkan-tools}/bin/vulkaninfo \
      --run '[ -r "''${SSL_CERT_FILE:-}" ] || export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt; [ -d "''${SSL_CERT_DIR:-}" ] || unset SSL_CERT_DIR' \
  '';
  # The release AppImage carries the licences of all three repositories and of the vendored
  # components (packaging/collect-licenses.sh). A bare `nix-build packaging` has no collected
  # tree and keeps at least this repository's files.
  licenseInstall = if licenses != null then ''
    mkdir -p $out/share/licenses
    cp -r ${licenses}/. $out/share/licenses/
  '' else ''
    install -Dm644 LICENSE $out/share/licenses/bine-ps4/LICENSE
    install -Dm644 ADDITIONAL_TERMS.md $out/share/licenses/bine-ps4/ADDITIONAL_TERMS.md
    install -Dm644 NOTICE $out/share/licenses/bine-ps4/NOTICE
    install -Dm644 AUTHORS.md $out/share/licenses/bine-ps4/AUTHORS.md
  '';
in
pkgs.stdenv.mkDerivation {
  pname = "bine";
  version = lib.removeSuffix "\n" (builtins.readFile (root + "/VERSION"));
  inherit src;
  # The hook adds its GTK to the wrapper (typelibs, schemas): ours, not nixpkgs' with GStreamer.
  nativeBuildInputs = [ pkgs.makeShellWrapper (pkgs.wrapGAppsHook3.override { gtk3 = gtk4; }) pkgs.gobject-introspection ];
  buildInputs = [ gtk4 libadwaita pkgs.adwaita-icon-theme pkgs.librsvg ]
    ++ map builtins.storePath runtimePaths;
  dontBuild = true;
  dontConfigure = true;
  # The binaries live under share/ (next to the scripts run.sh expects): strip them too, which
  # also drops the compiler and header paths their debug info would keep in the closure.
  stripDebugList = [ "share/bine/bin/gpu" ];
  # patchelf (RPATH shrinking) corrupts the non-PIE game binary's symbol versions; it finds
  # its library through $ORIGIN/gpu and its other libraries through the build's RUNPATH.
  dontPatchELF = true;
  dontWrapGApps = true; # wrapped once below, together with the launcher's own variables
  installPhase = ''
    runHook preInstall
    d=$out/share/bine
    mkdir -p $d/bin $out/bin
    cp run.sh VERSION LICENSE NOTICE README-PLAYER.md $d/
    # share/licenses/{bine,bine-ps4,bine-sdk,THIRD_PARTY}: the three repositories and every
    # vendored library, including the LGPL core that is compiled into libbbgpu.
    ${licenseInstall}
    # The build's identity (scripts/build_identity.py): the first line of every log.
    if [ -f out/build-id ]; then cp out/build-id $d/; fi
    # The recorded game's shader recipes (gpu/render/shader_rebuild.h; no game code in them).
    if [ -f shader_recipes.bin ]; then cp shader_recipes.bin $d/; fi
    if [ -f image_shapes.txt ]; then cp image_shapes.txt $d/; fi
    cp -r scripts patches launcher games $d/
    # FSR 4 (v07) model shaders: local assets (ignored by git), included when the checkout has
    # them. FSR 4.1.1 is never included.
    if [ -d fsr4_shaders ]; then cp -r fsr4_shaders $d/; fi
    # profiles/<game>.toml: the mod SDK's game knowledge (docs/MODDING.md), found as ./profiles.
    if [ -d profiles ]; then cp -r profiles $d/; fi
    mkdir -p $d/tools
    cp -r tools/fsr4cap $d/tools/
    # The support collector is a normal player command: `bine --collect-logs`.
    install -m755 tools/collect-logs.sh $d/tools/collect-logs.sh
    # bine-sdk (docs/DEV_SDK.md): the public headers, with the API version header next to them
    # so that <bine/sdk.h> works outside a checkout.
    cp -r include $d/
    install -m644 include/bine/mod_api.h $d/include/bine/mod_api.h
    rm -rf $d/tools/fsr4cap/__pycache__
    find $d -name __pycache__ -type d -prune -exec rm -rf {} +
    mkdir -p $d/tools/fsr4cap/bin
    ln -s ${dxilSpirv}/bin/dxil-spirv $d/tools/fsr4cap/bin/dxil-spirv
    install -m644 ${fsr4capExe} $d/tools/fsr4cap/bin/fsr4cap.exe
    # A menu entry and an icon: nix-appimage puts them at the AppImage's root (.desktop,
    # .DirIcon) for AppImage managers (Gear Lever, AppManager).
    install -Dm644 ${./bbport.png} $out/share/icons/hicolor/256x256/apps/bine.png
    mkdir -p $out/share/applications
    cat > $out/share/applications/bine.desktop <<'DESKTOP'
    [Desktop Entry]
    Type=Application
    Name=bine
    Comment=Run your own PS4 game dumps natively on Linux
    Exec=bine
    Icon=bine
    Terminal=false
    Categories=Game;
    StartupWMClass=bine
    DESKTOP
    sed -i 's/^    //' $out/share/applications/bine.desktop
    # AppStream data for software centres and AppImage managers (name, summary, licence).
    mkdir -p $out/share/metainfo
    cat > $out/share/metainfo/bine.appdata.xml <<'METAINFO'
    <?xml version="1.0" encoding="UTF-8"?>
    <component type="desktop-application">
      <id>bine</id>
      <name>bine</name>
      <summary>Run your own PS4 game dumps natively on Linux</summary>
      <metadata_license>CC0-1.0</metadata_license>
      <description>
        <p>bine runs PS4 games natively on a PC: the game's x86-64 code runs directly and the
        PS4 system libraries are replaced by a compatible runtime; graphics are translated to
        Vulkan. No game files are included; point it at your own dump.</p>
      </description>
      <launchable type="desktop-id">bine.desktop</launchable>
      <categories><category>Game</category></categories>
    </component>
    METAINFO
    sed -i 's/^    //' $out/share/metainfo/bine.appdata.xml
    install -m755 out/bb-probe $d/bin/bb-probe
    install -m755 out/bb-gpu-capabilities $d/bin/bb-gpu-capabilities
    install -Dm755 out/gpu/libbbgpu.so $d/bin/gpu/libbbgpu.so
    if [ -f out/gpu/libbine_core.so ]; then
      install -Dm755 out/gpu/libbine_core.so $d/bin/gpu/libbine_core.so
    fi
    # Their debug info names the build environment's headers (the full GCC, Vulkan headers): Nix
    # took those for dependencies, ~300 MB. Symbols stay (crash reports).
    ${pkgs.binutils-unwrapped}/bin/strip --strip-debug $d/bin/bb-probe $d/bin/bb-gpu-capabilities
    if [ -f out/libbbport_dlss.so ]; then
      install -m755 out/libbbport_dlss.so $d/bin/libbbport_dlss.so
      for ngx in out/libnvidia-ngx-dlss.so.* out/libnvidia-ngx-dlssg.so.*; do
        [ -f "$ngx" ] && install -m755 "$ngx" $d/bin/
      done
      [ -f out/NVIDIA-DLSS-LICENSE.txt ] && install -m644 out/NVIDIA-DLSS-LICENSE.txt $d/NVIDIA-DLSS-LICENSE.txt
    fi
    runHook postInstall
  '';
  postFixup = ''
    # bin/bine is a static program (bine-entry.c) that clears the host's LD_PRELOAD (Steam's
    # overlay) and similar before the wrapper's own dynamic programs start.
    mkdir -p $out/libexec
    gcc -O2 -Wall -Werror -static -L${pkgs.glibc.static}/lib -DTARGET="\"$out/libexec/bine\"" \
      ${./bine-entry.c} -o $out/bin/bine
    makeShellWrapper ${python}/bin/python3 $out/libexec/bine \
      "''${gappsWrapperArgs[@]}" \
      ${common}      --add-flags "$out/share/bine/launcher/bbport_vulkan.py ${python}/bin/python3 $out/share/bine/launcher/bbport_launcher.py" \
      --set BB_PREBUILT 1 \
      --set PYTHON ${pkgs.python3}/bin/python3 \
      --set BB_BUNDLED_VK_DRIVER_FILES ${icds} \
      --set BB_BUNDLED_VK_LAYER_PATH ${vulkanDrivers}/share/vulkan/implicit_layer.d \
      --prefix PATH : ${lib.makeBinPath [ pkgs.bash pkgs.coreutils pkgs.util-linux pkgs.procps
                                          pkgs.gawk pkgs.gnused pkgs.gnugrep pkgs.spirv-tools pkgs.p7zip
                                          pkgs.systemdMinimal pkgs.findutils pkgs.gnutar pkgs.gzip
                                          pkgs.pciutils pkgs.vulkan-tools ]} \
      --run 'export BB_DATA_DIR=''${BB_DATA_DIR:-''${XDG_DATA_HOME:-$HOME/.local/share}/bine}; mkdir -p "$BB_DATA_DIR"'
    # The game alone, without the launcher (settings from the data directory's bbport.ini).
    makeShellWrapper ${pkgs.python3}/bin/python3 $out/bin/bine-game \
      ${common}      --add-flags "$out/share/bine/launcher/bbport_vulkan.py ${pkgs.bash}/bin/bash $out/share/bine/run.sh" \
      --set BB_PREBUILT 1 \
      --set PYTHON ${pkgs.python3}/bin/python3 \
      --set BB_BUNDLED_VK_DRIVER_FILES ${icds} \
      --set BB_BUNDLED_VK_LAYER_PATH ${vulkanDrivers}/share/vulkan/implicit_layer.d \
      --prefix PATH : ${lib.makeBinPath [ pkgs.bash pkgs.coreutils pkgs.procps ]} \
      --run 'export BB_DATA_DIR=''${BB_DATA_DIR:-''${XDG_DATA_HOME:-$HOME/.local/share}/bine}; mkdir -p "$BB_DATA_DIR"'
    # The support collector without the launcher; `bine --collect-logs` is the same path.
    makeShellWrapper ${pkgs.bash}/bin/bash $out/bin/bine-collect-logs \
      --run 'export BB_DATA_DIR=''${BB_DATA_DIR:-''${XDG_DATA_HOME:-$HOME/.local/share}/bine}; mkdir -p "$BB_DATA_DIR"' \
      --prefix PATH : ${lib.makeBinPath [ pkgs.bash pkgs.coreutils pkgs.util-linux pkgs.procps
                                          pkgs.gawk pkgs.gnused pkgs.gnugrep pkgs.findutils pkgs.gnutar
                                          pkgs.gzip pkgs.pciutils pkgs.vulkan-tools ]} \
      --add-flags "$out/share/bine/tools/collect-logs.sh"
  '';
  meta.mainProgram = "bine";
}
