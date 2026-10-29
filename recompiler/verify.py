#!/usr/bin/env python3
"""Compare AOT integer leaves against the original x86-64 instruction bytes.

The detached original routines are executable only after the conservative
register-only lifter accepts them. No game initialization, files, or saves run.
ARM output is checked structurally here; --arm-harness emits a freestanding
test executable source whose expected values come from original x86 execution.
"""
import argparse
import ctypes
import json
import mmap
from pathlib import Path
import platform
import random
import struct

from image import Image, ROOT
from lift import Lifter

MASK = (1 << 64) - 1
BOUNDARIES = (0, 1, 2, 3, 6, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128,
              255, 256, 32767, 32768, 65535, 65536, 0x7FFFFFFF, 0x80000000,
              0xFFFFFFFF, 0x100000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000,
              0xFFFFFFFFFFFFFFFE, MASK)


def vectors(rng, count):
    yield from ((value,) * 6 for value in BOUNDARIES)
    for i in range(6):
        for value in BOUNDARIES:
            args = [0] * 6
            args[i] = value
            yield tuple(args)
    for _ in range(count):
        yield tuple(rng.getrandbits(64) for _ in range(6))


def arm_harness(out, functions, cases):
    # Native function addresses in a test table, not guest-PC dispatch.
    declarations = [f'declare i64 @{f["symbol"]}(i64, i64, i64, i64, i64, i64)' for f in functions]
    pointers = ", ".join(f'ptr @{f["symbol"]}' for f in functions)
    rows = ["%Case { " + ", ".join("i64 " + str(value) for value in row) + " }" for row in cases]
    count = len(cases)
    text = "\n".join(declarations) + f"""
%Case = type {{ i64, i64, i64, i64, i64, i64, i64, i64 }}
@functions = private constant [{len(functions)} x ptr] [{pointers}]
@cases = private constant [{count} x %Case] [
""" + ",\n".join(rows) + f"""
]
define i32 @check() {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %ok ]
  %row = getelementptr [{count} x %Case], ptr @cases, i64 0, i64 %i
  %id = load i64, ptr %row
  %slot = getelementptr [{len(functions)} x ptr], ptr @functions, i64 0, i64 %id
  %fn = load ptr, ptr %slot
"""
    for i in range(6):
        text += f"  %p{i} = getelementptr %Case, ptr %row, i32 0, i32 {i + 1}\n  %a{i} = load i64, ptr %p{i}\n"
    text += "  %expected_ptr = getelementptr %Case, ptr %row, i32 0, i32 7\n  %expected = load i64, ptr %expected_ptr\n"
    args = ", ".join(f"i64 %a{i}" for i in range(6))
    text += f"""  %result = call i64 %fn({args})
  %matches = icmp eq i64 %result, %expected
  br i1 %matches, label %ok, label %fail
ok:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, {count}
  br i1 %done, label %pass, label %loop
pass:
  ret i32 0
fail:
  ret i32 1
}}
define void @_start() noreturn {{
entry:
  %result = call i32 @check()
  %exit_code = zext i32 %result to i64
  call void asm sideeffect "mov x8, #93; svc #0", "{{x0}},~{{x8}},~{{memory}}"(i64 %exit_code)
  unreachable
}}
"""
    (out / "arm-check.ll").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "out/recompiler")
    parser.add_argument("--random", type=int, default=2000)
    parser.add_argument("--arm-random", type=int, default=128)
    parser.add_argument("--arm-harness", action="store_true")
    args = parser.parse_args()
    if platform.machine() != "x86_64":
        parser.error("original-code differential check requires x86-64")
    image = Image(args.game / "eboot.bin")
    inventory = json.loads((args.out / "inventory.json").read_text())
    if image.info["sha256"] != inventory["source_sha256"]:
        raise ValueError("game executable changed since analysis")
    for name, machine in (("x86_64", 62), ("aarch64", 183)):
        data = (args.out / f"leaves-{name}.o").read_bytes()
        if data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", data, 16) != (1, machine):
            raise ValueError(f"wrong object format/architecture for {name}")
    manifest = json.loads((args.out / "lift.json").read_text())
    selected = manifest["functions"]
    candidates = {f["address"]: f for f in map(json.loads, (args.out / "candidates.jsonl").read_text().splitlines())}
    library = ctypes.CDLL(str((args.out / "leaves-x86_64.so").resolve()))
    abi = ctypes.CFUNCTYPE(ctypes.c_uint64, *([ctypes.c_uint64] * 6))
    rng, cases, checks = random.Random(0xBB109), [], 0
    for index, f in enumerate(selected):
        # Recheck the contract before making any original bytes executable.
        Lifter(candidates[f["address"]]).lift()
        code = image.code(f["address"], f["size"])
        original_map = mmap.mmap(-1, len(code), prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        original_map.write(code)
        original_address = ctypes.addressof(ctypes.c_char.from_buffer(original_map))
        original = abi(original_address)
        lifted = getattr(library, f["symbol"])
        lifted.argtypes, lifted.restype = [ctypes.c_uint64] * 6, ctypes.c_uint64
        for n, values in enumerate(vectors(rng, args.random)):
            expected, actual = original(*values), lifted(*values)
            if expected != actual:
                mismatch = dict(address=hex(f["address"]), inputs=values, original=expected, lifted=actual)
                (args.out / "mismatch.json").write_text(json.dumps(mismatch, indent=2) + "\n")
                raise AssertionError(mismatch)
            checks += 1
            if args.arm_harness and n < len(BOUNDARIES) * 7 + args.arm_random:
                cases.append((index, *values, expected))
        original_map.close()
    if args.arm_harness:
        arm_harness(args.out, selected, cases)
    result = dict(functions=len(selected), comparisons=checks, mismatches=0, seed="0xbb109",
                  source_sha256=image.info["sha256"], x86_64="original vs AOT passed",
                  aarch64="ELF object checked; execution pending", arm_harness_cases=len(cases),
                  limitations="RAX result only, integer leaves only; not full ABI/state or whole-game validation")
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
