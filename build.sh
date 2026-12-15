#!/usr/bin/env bash
set -euo pipefail

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            cat <<'USAGE'
Usage: ./build.sh [options]

Builds bine-ps4 using the standalone root CMakeLists.txt.

Environment variables:
  BINE_SDK_DIR                Path to bine-sdk checkout or install prefix
  BINE_CORE_DIR               Path to installed BineCore prefix (required when full engine is ON)
  BBCPU_DIR                   Path to a bbcpu checkout (native arm64: the guest's code runs in it)
  BINE_BUILD_DIR              CMake build directory (default: <repo>/out/build)
  BINE_PS4_BUILD_FULL_ENGINE  Build libbbgpu.so + bb-probe in addition to libbine_ps4.so (default: ON)
  BB_LTO                      Link-time optimization of the GPU library (default: ON)
  BB_PGO                      GCC profile-guided optimization: off, gen, use (default: off)
  BB_PGO_DIR                  GCC profile directory (default: <repo>/pgo-data)
  CMAKE_BUILD_TYPE            CMake build type (default: RelWithDebInfo)
USAGE
            exit 0
            ;;
    esac
done

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${BINE_BUILD_DIR:-$ROOT/out/build}"
# The tests read the checkout's examples and profiles, as in the monorepo.
export BB_TEST_SOURCE_DIR="$ROOT"

GENERATOR=()
if command -v ninja >/dev/null 2>&1; then
    GENERATOR=(-G Ninja)
fi

CMAKE_ARGS=(
    -S "$ROOT"
    -B "$BUILD_DIR"
    "${GENERATOR[@]}"
    "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-RelWithDebInfo}"
    "-DBINE_PS4_BUILD_FULL_ENGINE=${BINE_PS4_BUILD_FULL_ENGINE:-ON}"
)
if [[ -n "${BINE_SDK_DIR:-}" ]]; then
    CMAKE_ARGS+=("-DBINE_SDK_DIR=$BINE_SDK_DIR")
fi
if [[ -n "${BBCPU_DIR:-}" ]]; then
    CMAKE_ARGS+=("-DBBCPU_DIR=$BBCPU_DIR")
fi
if [[ -n "${BINE_CORE_DIR:-}" ]]; then
    CMAKE_ARGS+=("-DBINE_CORE_DIR=$BINE_CORE_DIR")
fi
if [[ -n "${BB_LTO:-}" ]]; then
    CMAKE_ARGS+=("-DBB_LTO=$BB_LTO")
fi
CMAKE_ARGS+=("-DBB_PGO=${BB_PGO:-off}" "-DBB_PGO_DIR=${BB_PGO_DIR:-$ROOT/pgo-data}")

cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR"

# packaging/appimage.sh consumes the layout the monorepo build.sh produces: out/bb-probe,
# out/bb-gpu-capabilities, out/gpu/libbbgpu.so and out/build-id.
mkdir -p "$ROOT/out/gpu"
for artifact in bb-probe bb-gpu-capabilities sema-test; do
    [[ -f "$BUILD_DIR/$artifact" ]] && cp -f "$BUILD_DIR/$artifact" "$ROOT/out/"
done
[[ -f "$BUILD_DIR/libbbgpu.so" ]] && cp -f "$BUILD_DIR/libbbgpu.so" "$ROOT/out/gpu/"
if [[ -n "${BINE_CORE_DIR:-}" ]]; then
    for _core_lib in "$BINE_CORE_DIR/lib64/libbine_core.so" "$BINE_CORE_DIR/lib/libbine_core.so" "$BINE_CORE_DIR/libbine_core.so"; do
        if [[ -f "$_core_lib" ]]; then
            cp -fL "$_core_lib" "$ROOT/out/gpu/libbine_core.so"
            break
        fi
    done
fi
if [[ -f "$ROOT/scripts/build_identity.py" ]]; then
    python3 "$ROOT/scripts/build_identity.py" create --root "$ROOT" --out "$ROOT/out/build-id"
fi
