#!/usr/bin/env python3
"""Execute the freestanding AArch64 differential corpus and record its result."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

from image import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out/recompiler")
    parser.add_argument("--qemu", default="qemu-aarch64")
    args = parser.parse_args()
    binary = args.out / "arm-check"
    data = binary.read_bytes()
    if data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", data, 16) != (2, 183):
        raise ValueError("expected freestanding AArch64 ELF executable")
    phoff = struct.unpack_from("<Q", data, 32)[0]
    entsize, count = struct.unpack_from("<HH", data, 54)
    if entsize != 56 or any(struct.unpack_from("<I", data, phoff + n * entsize)[0] == 3 for n in range(count)):
        raise ValueError("unexpected program headers/dynamic interpreter")
    version = subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0]
    subprocess.run([args.qemu, str(binary)], check=True, timeout=60)
    result = json.loads((args.out / "verification.json").read_text())
    result["aarch64"] = "passed under QEMU user-mode; ARM hardware not tested"
    result["aarch64_comparisons"] = result["arm_harness_cases"]
    result["aarch64_mismatches"] = 0
    result["qemu"] = version
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
