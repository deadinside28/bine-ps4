#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# Builds and runs the Vulkan vertex-throughput microbenchmark in a Windows native build tree.
# Usage: bash tools/win-bench/build.sh [WIN_NATIVE_DIR]   (default: <repo>/out/win-native)
set -e
if [[ -n ${1:-} ]]; then
    dir=$1
else
    dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/out/win-native
fi
cd "$dir/bench"
clang -O2 vp_bench.c -o vp_bench.exe -lvulkan-1
./vp_bench.exe 0
./vp_bench.exe 15
