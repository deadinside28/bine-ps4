#!/usr/bin/env bash
# Offline CPU analysis + bounded AOT experiment. This does not launch the game.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
game=${1:-../game_files/CUSA03173}
result_dir=${BB_RECOMP_OUT:-out/recompiler}
llvm_dir=${BB_LLVM_BIN:-}
llc_tool=${llvm_dir:+$llvm_dir/}llc
nm_tool=${llvm_dir:+$llvm_dir/}llvm-nm
dump_tool=${llvm_dir:+$llvm_dir/}llvm-objdump
lld_tool=${BB_LLD:-ld.lld}
qemu_tool=${BB_QEMU_AARCH64:-qemu-aarch64}
cc_tool=${CC:-cc}
for tool in cmake ninja python3 "$llc_tool" "$nm_tool" "$dump_tool" "$lld_tool" "$qemu_tool" "$cc_tool"; do
    command -v "$tool" >/dev/null || { echo "Missing $tool; use recompiler/shell.nix." >&2; exit 1; }
done
mkdir -p "$result_dir"
cmake -S recompiler -B "$result_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C "$result_dir/build"
python3 recompiler/analyze.py "$game" --out "$result_dir" --scanner "$result_dir/build/bb-cpu-scan"
python3 recompiler/lift.py --out "$result_dir"
for arch in x86_64 aarch64; do
    "$llc_tool" -mtriple="$arch-unknown-linux-gnu" -filetype=obj -O2 -relocation-model=pic \
        "$result_dir/leaves.ll" -o "$result_dir/leaves-$arch.o"
    unresolved=$("$nm_tool" --undefined-only "$result_dir/leaves-$arch.o")
    [[ -z $unresolved ]] || { echo "Unexpected compiler helper in $arch: $unresolved" >&2; exit 1; }
    "$dump_tool" -d "$result_dir/leaves-$arch.o" > "$result_dir/leaves-$arch.asm"
done
"$cc_tool" -shared "$result_dir/leaves-x86_64.o" -o "$result_dir/leaves-x86_64.so"
python3 recompiler/verify.py "$game" --out "$result_dir" --arm-harness
"$llc_tool" -mtriple=aarch64-unknown-linux-gnu -filetype=obj -O2 \
    "$result_dir/arm-check.ll" -o "$result_dir/arm-check.o"
"$lld_tool" -m aarch64elf -static --entry=_start "$result_dir/leaves-aarch64.o" \
    "$result_dir/arm-check.o" -o "$result_dir/arm-check"
python3 recompiler/check_arm.py --out "$result_dir" --qemu "$qemu_tool"
python3 recompiler/report.py --out "$result_dir"
