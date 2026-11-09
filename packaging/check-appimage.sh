#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# Checks a built AppImage without starting a game:
#   - glslang and SPIRV-Tools are inside the bundle (SteamOS has neither),
#   - the Lua runtime is linked into libbbgpu (it is compiled in, not a system library),
#   - no FSR 4.1.1 model data is bundled,
#   - the support collector and the bine-sdk headers (include/bine/*.h) are bundled,
#   - `bine --collect-logs` runs and produces a non-empty archive.
# BINE_CHECK_NO_RUN=1 stops after the file checks.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if ! command -v strings >/dev/null; then
    if [[ -z ${BB_IN_NIX_SHELL:-} ]] && command -v nix-shell >/dev/null; then
        exec env BB_IN_NIX_SHELL=1 nix-shell shell.nix --run "bash packaging/check-appimage.sh $*"
    fi
fi
app=${1:-dist/bine-x86_64.AppImage}
[[ -f $app ]] || { echo "No AppImage: $app" >&2; exit 1; }
app=$(realpath "$app")
work=$(mktemp -d)
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
(cd "$work" && "$app" --appimage-extract > /dev/null)
root=$work/squashfs-root
[[ -d $root/nix/store ]] || { echo 'The AppImage has no /nix/store' >&2; exit 1; }
for lib in libglslang.so libSPIRV.so; do
    find "$root/nix/store" -name "$lib*" -print -quit | grep -q . ||
        { echo "Missing $lib in the AppImage" >&2; exit 1; }
done
libbbgpu=$(find "$root/nix/store" -path '*/share/bine/bin/gpu/libbbgpu.so' -print -quit)
[[ -n $libbbgpu ]] || { echo 'No libbbgpu.so in the AppImage' >&2; exit 1; }
# grep -q closes the pipe early; with pipefail that would turn strings' SIGPIPE into a failure.
strings "$libbbgpu" > "$work/libbbgpu.strings"
grep -q 'Lua 5\.4' "$work/libbbgpu.strings" ||
    { echo 'libbbgpu.so has no embedded Lua 5.4 runtime' >&2; exit 1; }
# SPIRV-Tools is static in libbbgpu (its shared archive is not the one pkg-config links).
grep -q 'SPIRV-Tools -O' "$work/libbbgpu.strings" ||
    { echo 'libbbgpu.so has no SPIRV-Tools optimizer' >&2; exit 1; }
for file in tools/collect-logs.sh include/bine/sdk.h include/bine/dev_module.h \
    include/bine/dev_inspector.h include/bine/mod_api.h; do
    find "$root/nix/store" -path "*/share/bine/$file" -print -quit | grep -q . ||
        { echo "Missing $file in the AppImage" >&2; exit 1; }
done
if find "$root" -path '*fsr4_411*' -print -quit | grep -q .; then
    echo 'FSR 4.1.1 model data is in the AppImage' >&2; exit 1
fi
if find "$root" -name 'libbbnet20.so' -print -quit | grep -q .; then
    echo 'The online module libbbnet20.so is in the AppImage: bine has no online code' >&2; exit 1
fi
if ! find "$root" -path '*/share/bine/fsr4_shaders/*.spv' -print -quit | grep -q .; then
    echo 'The AppImage has no FSR 4 (v07) model shaders: release builds carry them' >&2; exit 1
fi
[[ -x $root/AppRun ]] || { echo 'No AppRun in the AppImage' >&2; exit 1; }
if [[ ${BINE_CHECK_NO_RUN:-0} == 1 ]]; then
    echo "OK: $app (files only)"
    exit 0
fi
mkdir -p "$work/home" "$work/data" "$work/config" "$work/out"
env HOME="$work/home" XDG_CONFIG_HOME="$work/config" BB_DATA_DIR="$work/data" \
    APPIMAGE_EXTRACT_AND_RUN=1 TMPDIR="$work" "$app" --collect-logs --no-hardware \
    --out "$work/out" > "$work/collect.log" 2>&1 ||
    { cat "$work/collect.log" >&2; echo 'bine --collect-logs failed' >&2; exit 1; }
archive=$(find "$work/out" -name 'bine-support-*.tar.gz' -print -quit)
[[ -n $archive && -s $archive ]] ||
    { cat "$work/collect.log" >&2; echo 'bine --collect-logs made no archive' >&2; exit 1; }
tar -tzf "$archive" | grep -q '^\./summary.txt$' ||
    { echo 'The support archive has no summary.txt' >&2; exit 1; }
echo "OK: $app"
echo "collect-logs archive: $(basename "$archive") ($(stat -c %s "$archive") bytes)"
