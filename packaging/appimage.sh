#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# Builds dist/bine-x86_64.AppImage: the port's current build (run build.sh first), its scripts and
# the launcher, bundled with their Nix closure (nix-appimage: the AppImage mounts its /nix/store
# with user namespaces, available on SteamOS and most desktops). glslang is a dynamic dependency
# of libbbgpu; SPIRV-Tools is static in bb-probe; Lua is compiled into the library. The package also
# carries share/licenses: bine, bine-ps4, bine-sdk and the vendored third-party components.
# Running it opens the launcher; `--play` starts the game with the launcher's saved settings and
# `--collect-logs` writes a support archive (tools/collect-logs.sh). The package also carries the
# bine-sdk headers (include/bine/*.h, docs/DEV_SDK.md).
# Data (generated files, saves, bbport.ini): ~/.local/share/bine (BB_DATA_DIR).
# No FSR 4.1.1 model data is bundled: it is extracted from AMD's DLLs and never ships publicly.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if ! command -v readelf >/dev/null; then
    if [[ -z ${BB_IN_NIX_SHELL:-} ]] && command -v nix-shell >/dev/null; then
        exec env BB_IN_NIX_SHELL=1 nix-shell shell.nix --run "bash packaging/appimage.sh $*"
    fi
fi
[[ -f out/bb-probe && -f out/gpu/libbbgpu.so && -f out/bb-gpu-capabilities && -f out/build-id ]] ||
    { echo 'Build first: bash build.sh' >&2; exit 1; }
# FSR 4 (v07) models are local assets (ignored by git) that release AppImages carry.
# Nix builtins.path does not dereference symlinks outside the source tree, so if fsr4_shaders is
# missing or is a symlink, copy the local assets from BINE_FSR4_SHADERS_DIR or sibling checkouts.
if [[ -L fsr4_shaders ]] || ! compgen -G 'fsr4_shaders/*.spv' > /dev/null; then
    fsr4_src=
    for cand in "${BINE_FSR4_SHADERS_DIR:-}" "$PWD/../bine/fsr4_shaders" "$PWD/../../bine/fsr4_shaders" "$HOME/Games/bine/fsr4_shaders"; do
        if [[ -n $cand && -d $cand ]] && compgen -G "$cand/*.spv" > /dev/null; then
            fsr4_src=$cand
            break
        fi
    done
    [[ -n $fsr4_src ]] ||
        { echo 'No FSR 4 (v07) model shaders (fsr4_shaders/*.spv): run tools/fetch_fsr4_assets.sh first' >&2; exit 1; }
    rm -rf fsr4_shaders
    mkdir -p fsr4_shaders
    cp -rL "$fsr4_src"/. fsr4_shaders/
fi
root=$PWD
# The three repositories' licences and the vendored components' texts, staged outside the Nix
# source tree and passed to packaging/default.nix. bine and bine-sdk are read from the installed
# prefix (WS/.prefix/{core,sdk}) or from the neighbouring checkouts, never copied into this repo.
licenses=$root/out/package-licenses
bash packaging/collect-licenses.sh "$licenses"
expr="import $root/packaging { licenses = $licenses; }"
# The libraries' store paths: for each library a binary needs (NEEDED), the RUNPATH directory it
# is found in (their closures come along). Not every RUNPATH entry: built in nix-shell, the
# binaries list the lib directories of the whole build environment (the full GCC, Vulkan headers,
# SPIRV-Tools, ...), hundreds of MB the game never loads.
needed_dirs() {
    local elf=$1 lib dir
    local -a rpath
    mapfile -t rpath < <(readelf -d "$elf" | sed -n 's/.*R\{0,1\}U\{0,1\}N\{0,1\}PATH.*\[\(.*\)\]/\1/p' | tr ':' '\n')
    for lib in $(readelf -d "$elf" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
        for dir in "${rpath[@]}"; do
            [[ $dir == /nix/store/* && -e $dir/$lib ]] && { echo "$dir"; break; }
        done
    done
}
{
    echo '['
    for elf in out/bb-probe out/bb-gpu-capabilities out/gpu/libbbgpu.so \
        $(ls out/gpu/libbine_core.so out/libbbport_dlss.so 2>/dev/null); do
        needed_dirs "$elf"
    done | grep -o '^/nix/store/[^/]*' | sort -u | grep -v -- '-nix-shell$' | sed 's/.*/  "&"/'
    echo ']'
} > packaging/runtime-paths.nix
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Pin to 6cdc3f8 (right before 3f60392/a75cdc5, where the overlay fallback on SteamOS hosts
# without /nix/store bind-mounted appdir/nix onto mountroot/nix/store instead of mountroot/nix).
(cd "$work" && nix bundle --impure --bundler github:ralismark/nix-appimage/6cdc3f8faa6e37ba2c5d745803b16125688b6b88 \
    --expr "$expr")
appimage=$(find "$work" -maxdepth 1 -name '*.AppImage' -print -quit)
[[ -n $appimage ]] || { echo 'nix bundle produced no AppImage' >&2; exit 1; }
mkdir -p dist
install -m755 "$appimage" dist/bine-x86_64.AppImage
# A GC root for the package: nix-collect-garbage keeps it, and with it the outputs built here from
# source (the Vulkan-only Mesa, GTK 4 without GStreamer, libadwaita, SDL3, glslang, SPIRV-Tools),
# so the next AppImage does not build them again (only a nixpkgs update does).
nix-build --impure --expr "$expr" -o out/nix-roots/bine > /dev/null
closure=$(nix-store -qR out/nix-roots/bine)
grep -qi -- '-glslang-' <<< "$closure" ||
    { echo "The package closure has no glslang: the AppImage would not translate shaders on SteamOS" >&2; exit 1; }
# SPIRV-Tools is linked statically into bb-probe; libbbgpu imports spvValidate from it. The
# validator's entry point is the reliable marker: the old check grepped for "SPIRV-Tools -O",
# which is only the text of the BB_SHADER_OPT description in gpu/shim/bb_env_vars.def and says
# nothing about the binary.
readelf --dyn-syms -W out/gpu/libbbgpu.so |
    awk '$4 == "FUNC" && $7 == "UND" && $8 == "spvValidate" { found = 1 } END { exit !found }' ||
    { echo 'libbbgpu.so does not import the SPIRV-Tools validator (spvValidate)' >&2; exit 1; }
# SPIRV-Tools is static in the bb-probe executable; libbbgpu imports spvValidate from it.
# Check .dynsym and a defined Ndx, not .symtab: only an exported definition is resolvable.
readelf --dyn-syms -W out/bb-probe |
    awk '$4 == "FUNC" && $7 != "UND" && $8 == "spvValidate" { found = 1 } END { exit !found }' ||
    { echo 'bb-probe does not define/export the SPIRV-Tools validator (spvValidate)' >&2; exit 1; }
if grep -q -- '-fsr4_411' <<< "$closure"; then
    echo 'FSR 4.1.1 model data is in the package closure: public builds must not ship it' >&2
    exit 1
fi
ls -lh dist/bine-x86_64.AppImage
