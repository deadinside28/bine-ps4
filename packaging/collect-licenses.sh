#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Collect the licence tree the AppImage ships into OUT (default out/package-licenses):
#
#   bine/       LGPL-3.0-or-later core (LICENSE, COPYING, COPYING.LESSER, NOTICE,
#               ADDITIONAL_TERMS.md, AUTHORS.md)
#   bine-ps4/   GPL-3.0-or-later frontend (LICENSE, ADDITIONAL_TERMS.md, NOTICE, AUTHORS.md)
#   bine-sdk/   0BSD public headers (LICENSE, AUTHORS.md)
#   THIRD_PARTY/NOTICE and the vendored components' licence texts.
#
# The bine and bine-sdk files are not copies kept in this repository: they are read from the
# installed prefix (WS/.prefix/{core,sdk}) or from the neighbouring checkouts. Override the
# locations with BINE_CORE_DIR / BINE_SDK_DIR (repository roots or install prefixes) or with
# BINE_CORE_LICENSE_DIR / BINE_SDK_LICENSE_DIR (directories that contain LICENSE). For the
# core's vendored third-party licences, BINE_CORE_REPO points at the bine checkout when the
# installed prefix carries no source tree.
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:-$root/out/package-licenses}
out=$(mkdir -p -- "$out" && CDPATH= cd -- "$out" && pwd)
[[ -n $out && $out != / ]] || { echo 'collect-licenses: refusing to clear /' >&2; exit 1; }
[[ $out != "$root" && $out != "$(dirname -- "$root")" ]] ||
    { echo 'collect-licenses: refusing to clear the repository' >&2; exit 1; }
rm -rf -- "$out"
mkdir -p -- "$out"

# A repository root or an install prefix that carries a licence: prefer share/licenses/<kind>,
# then the root itself. build_all.sh installs the core and SDK into WS/.prefix/{core,sdk}; the
# repositories are the fallback while those installs do not ship the licence files.
find_license_dir() {
    local kind=$1 dir candidate f ok
    local -a required
    case $kind in
        bine) required=(LICENSE NOTICE ADDITIONAL_TERMS.md AUTHORS.md) ;;
        bine-sdk) required=(LICENSE AUTHORS.md) ;;
        *) required=(LICENSE) ;;
    esac
    shift
    for dir in "$@"; do
        [[ -n $dir && -d $dir ]] || continue
        for candidate in "$dir/share/licenses/$kind" "$dir/share/doc/$kind" "$dir"; do
            ok=1
            for f in "${required[@]}"; do
                [[ -f $candidate/$f ]] || { ok=0; break; }
            done
            if [[ $kind == bine && ! -f $candidate/LICENSES/GPL-3.0-or-later.txt &&
                  ( ! -f $candidate/COPYING || ! -f $candidate/COPYING.LESSER ) ]]; then
                ok=0
            fi
            if (( ok )); then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
    done
    return 1
}

core_dir=$(find_license_dir bine \
    "${BINE_CORE_LICENSE_DIR:-}" "${BINE_CORE_DIR:-}" \
    "$root/../.prefix/core" "$root/../bine") || {
    echo 'collect-licenses: no bine LICENSE (tried BINE_CORE_DIR, .prefix/core, ../bine)' >&2
    exit 1
}
sdk_dir=$(find_license_dir bine-sdk \
    "${BINE_SDK_LICENSE_DIR:-}" "${BINE_SDK_DIR:-}" \
    "$root/../.prefix/sdk" "$root/../bine-sdk") || {
    echo 'collect-licenses: no bine-sdk LICENSE (tried BINE_SDK_DIR, .prefix/sdk, ../bine-sdk)' >&2
    exit 1
}

# The core's vendored third-party licences live in its checkout, not in the installed prefix.
core_src=
for dir in "${BINE_CORE_REPO:-}" "$core_dir" "${BINE_CORE_DIR:-}" "$root/../bine"; do
    [[ -n $dir && -d $dir/gpu/third_party ]] && { core_src=$dir; break; }
done
[[ -n $core_src ]] || {
    echo 'collect-licenses: no bine checkout with gpu/third_party (set BINE_CORE_REPO)' >&2
    exit 1
}

copy_component() { # src dest file...
    local src=$1 dest=$2 f
    shift 2
    mkdir -p -- "$dest"
    for f in "$@"; do
        [[ -f $src/$f ]] || { echo "collect-licenses: missing $src/$f" >&2; exit 1; }
        install -m644 -- "$src/$f" "$dest/$f"
    done
    # Older core checkouts keep both GNU texts in COPYING files.
    for f in "$src"/COPYING*; do
        [[ -f $f ]] && install -m644 -- "$f" "$dest/"
    done
    return 0
}

copy_component "$core_dir" "$out/bine" LICENSE NOTICE ADDITIONAL_TERMS.md AUTHORS.md
copy_component "$root" "$out/bine-ps4" LICENSE ADDITIONAL_TERMS.md NOTICE AUTHORS.md
copy_component "$sdk_dir" "$out/bine-sdk" LICENSE AUTHORS.md
if [[ -f $core_dir/LICENSES/GPL-3.0-or-later.txt ]]; then
    # Current core ships LGPL in LICENSE and GPL in LICENSES/.
    install -Dm644 "$core_dir/LICENSES/GPL-3.0-or-later.txt" "$out/bine/LICENSES/GPL-3.0-or-later.txt"
fi

# Vendored components: component|SPDX licence|source root|path in source|name in THIRD_PARTY.
# The fsr-vulkan tree is identical in bine and bine-ps4 today; both copies are listed so a
# future divergence cannot silently drop one of them.
license_files=(
    "fsr-vulkan|MIT|$root|gpu/third_party/fsr-vulkan/LICENSE.txt|LICENSE.txt"
    "fsr-vulkan|MIT|$root|gpu/third_party/fsr-vulkan/NOTICE.md|NOTICE.md"
    "fsr-vulkan|MIT|$root|gpu/third_party/fsr-vulkan/upstream/ffx-1.1.4/sdk/LICENSE.txt|ffx-1.1.4-LICENSE.txt"
    "fsr-vulkan-core|MIT|$core_src|gpu/third_party/fsr-vulkan/LICENSE.txt|LICENSE.txt"
    "sirit|BSD-3-Clause|$core_src|gpu/third_party/sirit/LICENSE.txt|LICENSE.txt"
    "SPIRV-Headers|MIT|$core_src|gpu/third_party/sirit/externals/SPIRV-Headers/LICENSE|LICENSE"
    "Dear-ImGui|MIT|$root|gpu/third_party/imgui/LICENSE.txt|LICENSE.txt"
    "GLFW-ImGui-example|Zlib|$root|gpu/third_party/imgui/examples/libs/glfw/COPYING.txt|COPYING.txt"
    "Lua|MIT|$root|gpu/third_party/lua/LICENSE|LICENSE"
    "SMAA|MIT|$root|gpu/third_party/smaa/LICENSE.txt|LICENSE.txt"
    "cpp-httplib|MIT|$root|gpu/third_party/httplib/LICENSE|LICENSE"
    "wepoll|BSD-2-Clause|$root|gpu/third_party/wepoll/LICENSE|LICENSE"
    "LibAtrac9|MIT|$root|third_party/LibAtrac9/LICENSE|LICENSE"
    "DLSS-bridge|MIT|$core_src|gpu/dlss_bridge/LICENSE.txt|LICENSE.txt"
    "DejaVu-fonts|Bitstream-Vera|$root|gpu/third_party/fonts/LICENSE-DejaVu.txt|LICENSE-DejaVu.txt"
    "Mesa-GCN-tables|MIT|$root|tools/gcn_gen/LICENSE-MESA-MIT.txt|LICENSE-MESA-MIT.txt"
    "Mesa-ACO-tables|MIT|$root|tools/gcn_gen/LICENSE-ACO-MIT.txt|LICENSE-ACO-MIT.txt"
)

declare -A component_license=()
components=()
for entry in "${license_files[@]}"; do
    IFS='|' read -r component spdx src path name <<< "$entry"
    [[ -f $src/$path ]] || { echo "collect-licenses: missing $src/$path" >&2; exit 1; }
    mkdir -p -- "$out/THIRD_PARTY/$component"
    install -m644 -- "$src/$path" "$out/THIRD_PARTY/$component/$name"
    if [[ -z ${component_license[$component]:-} ]]; then
        component_license[$component]=$spdx
        components+=("$component")
    fi
done

{
    cat <<'EOF'
bine third-party notices
========================

This AppImage bundles the bine runtime built from three repositories:

  bine      GNU Lesser General Public License 3.0 or later (LGPL-3.0-or-later), with the
            additional terms under GPLv3 section 7 in ADDITIONAL_TERMS.md.
  bine-ps4  GNU General Public License 3.0 or later (GPL-3.0-or-later), with the
            additional terms under GPLv3 section 7 in ADDITIONAL_TERMS.md.
  bine-sdk  BSD Zero Clause License (0BSD).

The licences of these three components are in ../bine, ../bine-ps4 and ../bine-sdk.

Vendored components
-------------------
These components are vendored by bine or bine-ps4 and, where used by this build, are compiled
into or shipped with the AppImage. Their licence texts are kept verbatim in this directory.

EOF
    for component in "${components[@]}"; do
        printf '  %-24s %s\n' "$component" "${component_license[$component]}"
        find "$out/THIRD_PARTY/$component" -maxdepth 1 -type f \
            -printf "      THIRD_PARTY/$component/%f\n" | sort
    done
    cat <<'EOF'

Vendored header-only components
-------------------------------
These source trees carry their licence notices in the files themselves; they have no separate
LICENSE file:

  AMD FidelityFX FSR1 shaders and headers (bine-ps4/gpu/third_party/amd-fsr1)       MIT
  AMD FidelityFX API 2.4 headers (bine-ps4/gpu/third_party/ffx-api-2.4)            MIT
  half precision header (bine-ps4/gpu/third_party/half)                            MIT
  Mesa GCN register/opcode headers (bine-ps4/gpu/third_party/gcn)                  MIT

Nix-provided runtime components
-------------------------------
The AppImage also mounts a Nix closure with the libraries and command-line tools the port uses.
They keep their own licences; the identifiers below come from nixpkgs metadata and are a
summary, not a replacement for the licence texts shipped by those packages:

  Mesa (RADV and ANV Vulkan drivers)                                               MIT
  SDL3                                                                             zlib
  FFmpeg libraries (libavformat/libavcodec/libavutil/libswscale/libswresample)    LGPL-2.1-or-later
  glslang                                                                          Apache-2.0
  SPIRV-Tools                                                                      Apache-2.0
  SPIRV-Cross                                                                      Apache-2.0
  Vulkan loader and Vulkan-Headers                                                 Apache-2.0
  VulkanMemoryAllocator                                                            MIT
  fmt                                                                              MIT
  xxHash                                                                           BSD-2-Clause
  Zydis                                                                            MIT
  Boost headers                                                                    BSL-1.0
  magic_enum                                                                       MIT
  tsl::robin_map                                                                   MIT
  miniz                                                                            MIT
  OpenSSL                                                                          Apache-2.0
  zlib                                                                             zlib
  GTK 4 (LGPL-2.0-or-later) and libadwaita (LGPL-2.1-or-later)                     LGPL-2.x-or-later
  MangoHud                                                                         MIT
  Python 3                                                                         PSF-2.0
  DejaVu fonts (Bitstream Vera) and Adwaita fonts (OFL-1.1)                        free / OFL-1.1
  X11, libxcb, Wayland and ALSA                                                    MIT / X11 / LGPL-2.1-or-later
  Command-line tools (bash, coreutils, findutils, grep, sed, gawk, tar, gzip,      GPL/LGPL/BSD family;
  util-linux, procps, pciutils, systemdMinimal, p7zip)                            see nixpkgs metadata

The complete closure is the set of store paths under the AppImage's nix/store; each path keeps
its upstream licence, and the exact revisions are in the store path names. Transitive
dependencies keep their upstream licences as well.
EOF
} > "$out/THIRD_PARTY/NOTICE"

printf 'licences: %s\n' "$out"
