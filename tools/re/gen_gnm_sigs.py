#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Generates gpu/gnm_lib/bbport_gnm_signatures.inc: libGnm function signatures.

One database entry is a function of a known SDK build (the 1.09 Bloodborne eboot): an address
range relative to the function's entry, a byte pattern with wildcards for everything that moves
between images (calls, RIP-relative operands, absolute data addresses), a key window that is
compared first, a whole-instruction prologue a guest trampoline may move, and an optional anchor
(a nearby function with a unique signature and the reference distance to it) for functions whose
own bytes are not unique. The same file is consumed by the C++ matcher and by
tools/re/gnm_coverage.py.

Usage (from the repository root, in nix-shell):
  python3 tools/re/gen_gnm_sigs.py [--game DIR] [--out FILE] [--asm FILE]
The eboot is expected as a plaintext SELF or ELF (scripts/prepare.parse_self reads it). `objdump`
is used for instruction boundaries; --asm can name a cached listing instead.
"""
import os
import argparse
import bisect
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import prepare  # noqa: E402


def load_image(game: pathlib.Path):
    data = (game / "eboot.bin").read_bytes()
    elf, header, ph, segments, missing = prepare.parse_self(data)
    loads = [p for p in ph if p["type"] in (1, 0x61000010)]
    size = max(p["vaddr"] + p["memsz"] for p in loads)
    image = bytearray(size)
    for p in loads:
        image[p["vaddr"]:p["vaddr"] + p["filesz"]] = prepare.span(elf, p["offset"], p["filesz"])
    # procparam: size, magic, count, sdk_version (the same value probe.c prints).
    sdk = 0
    proc = [p for p in ph if p["type"] == 0x61000001]
    if proc:
        sdk = int.from_bytes(image[proc[0]["vaddr"] + 16:proc[0]["vaddr"] + 24], "little")
    return image, elf, sdk


def function_sizes(elf_path: pathlib.Path, lo: int, hi: int):
    """{start: size} from .eh_frame_hdr, through the existing callgraph tool."""
    tool = pathlib.Path(__file__).with_name("callgraph.py")
    out = elf_path.with_suffix(".cg.txt")
    subprocess.run([sys.executable, str(tool), str(elf_path), hex(lo), hex(hi), str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    sizes = {}
    for line in out.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].startswith("0x"):
            sizes[int(parts[0], 16)] = int(parts[2])
    out.unlink(missing_ok=True)
    return sizes


def known_functions(table: pathlib.Path, names: pathlib.Path):
    """Offsets the hook table and the naming file know, with their prologue bytes."""
    funcs = {}
    for line in table.read_text().splitlines():
        m = re.match(r"^\{(0x[0-9a-f]+), (\d+), \{([^}]*)\}", line)
        if m:
            funcs[int(m.group(1), 16)] = {}
    names_by_offset = {}
    for line in names.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].startswith("0x"):
            names_by_offset[int(parts[0], 16)] = parts[1].strip()
    for offset in names_by_offset:
        funcs.setdefault(offset, {})
    for offset, info in funcs.items():
        info["name"] = names_by_offset.get(offset, "")
    return funcs


def disassemble(image_path: pathlib.Path, lo: int, hi: int, starts, cache: pathlib.Path | None):
    if cache and cache.exists():
        text = cache.read_text()
    else:
        text = subprocess.run(
            ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel",
             "--insn-width=16", "--adjust-vma=0", f"--start-address={hex(lo)}",
             f"--stop-address={hex(hi)}", str(image_path)],
            check=True, stdout=subprocess.PIPE, text=True).stdout
        if cache:
            cache.write_text(text)
    ins = re.compile(r"^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t(.*)$")
    sorted_starts = sorted(starts)
    code = {}
    for line in text.splitlines():
        m = ins.match(line)
        if not m:
            continue
        address = int(m.group(1), 16)
        k = bisect.bisect_right(sorted_starts, address) - 1
        if k < 0 or address >= sorted_starts[k] + 64:
            continue
        code[address] = (bytes.fromhex(m.group(2).replace(" ", "")),
                         m.group(3).strip().lower())
    return code


IMM = re.compile(r"0x([0-9a-f]+)")


def mask_instruction(data: bytes, text: str, image_size: int) -> bytes:
    """0xff where a byte is the same in every build, 0x00 where it moves."""
    mask = bytearray(b"\xff" * len(data))
    mnemonic = text.split(None, 1)[0] if text else ""
    # Relative branches and calls: the displacement is the tail of the instruction.
    if (mnemonic == "call" or mnemonic == "jmp" or mnemonic.startswith("j")) and \
            text.split(None, 1)[1:] and "ptr" not in text and "rip" not in text:
        rel = 4 if len(data) >= 5 else 1
        mask[-rel:] = b"\x00" * rel
    # RIP-relative operands carry a 32-bit displacement at the end.
    if "rip" in text:
        mask[-4:] = b"\x00" * 4
    # Absolute data addresses (globals the function reads or writes), never code offsets.
    if mnemonic in ("mov", "movabs", "lea"):
        values = [int(x, 16) for x in IMM.findall(text)]
        if values and 0x100000 <= values[-1] < image_size and "rip" not in text:
            width = 8 if mnemonic == "movabs" or len(data) > 10 else 4
            mask[-width:] = b"\x00" * width
    return bytes(mask)


def function_pattern(code, start: int, size: int, image_size: int, limit: int = 64):
    """Bytes of the function from its entry, masked; whole instructions only."""
    length = min(size, limit)
    if length < 4:
        return None
    data = bytearray()
    mask = bytearray()
    at = start
    while len(data) < length:
        if at not in code:
            break
        raw, text = code[at]
        if len(data) + len(raw) > length:
            # Keep a whole instruction only; a partial one cannot be compared.
            break
        data += raw
        mask += mask_instruction(raw, text, image_size)
        at += len(raw)
    if len(data) < 4:
        return None
    return bytes(data), bytes(mask)


def hook_prologue(code, start: int, size: int, image_size: int):
    """A >= 5-byte whole-instruction prologue with nothing position-dependent."""
    data = bytearray()
    at = start
    while len(data) < 5 and at < start + size:
        if at not in code:
            return None
        raw, text = code[at]
        mnemonic = text.split(None, 1)[0] if text else ""
        if ("rip" in text or mnemonic in ("call", "ret", "loop", "int3", "(bad)") or
                mnemonic == "jmp" or mnemonic.startswith("j")):
            return None
        data += raw
        at += len(raw)
    if len(data) < 5 or len(data) > 15:
        return None
    return bytes(data)


def choose_key(data: bytes, mask: bytes):
    """The first 8 (else 4) concrete byte window; a key the matcher can hash on."""
    for key_len in (8, 4):
        for delta in range(0, len(data) - key_len + 1):
            if all(mask[delta + i] == 0xFF for i in range(key_len)):
                return delta, key_len
    return None


def main():
    root = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=os.path.join(os.environ.get("BB_GAME_FILES", "../game_files"), "CUSA03173"))
    ap.add_argument("--out", default=str(root / "gpu/gnm_lib/bbport_gnm_signatures.inc"))
    ap.add_argument("--asm", default=None, help="cached objdump listing")
    args = ap.parse_args()
    game = pathlib.Path(args.game)
    image, elf, sdk = load_image(game)
    image_path = pathlib.Path("/tmp/opencode/gnm_sigs.image")
    image_path.write_bytes(image)
    elf_path = pathlib.Path("/tmp/opencode/gnm_sigs.elf")
    elf_path.write_bytes(elf)
    funcs = known_functions(root / "gpu/shim/bbport_gnm_table.inc",
                            root / "tools/re/gnm_names.txt")
    lo = min(funcs) - 0x10
    hi = max(funcs) + 0x100
    sizes = function_sizes(elf_path, lo, hi)
    code = disassemble(image_path, lo, hi, funcs.keys(),
                       pathlib.Path(args.asm) if args.asm else None)
    entries = []
    for offset, info in sorted(funcs.items()):
        size = sizes.get(offset)
        if size is None or offset not in code:
            print(f"skip 0x{offset:07x}: no size or no instructions", file=sys.stderr)
            continue
        pat = function_pattern(code, offset, size, len(image))
        if pat is None:
            print(f"skip 0x{offset:07x}: no pattern", file=sys.stderr)
            continue
        data, mask = pat
        key = choose_key(data, mask)
        if key is None:
            print(f"skip 0x{offset:07x}: no concrete key window", file=sys.stderr)
            continue
        hook = hook_prologue(code, offset, size, len(image))
        entries.append(dict(offset=offset, name=info["name"], data=data, mask=mask,
                            delta=key[0], key_len=key[1], hook=hook, size=size,
                            anchor=0, anchor_delta=0))
    # Find every aligned place each signature occurs in the reference image. One pass over the
    # image; the key window makes candidate function starts cheap to find.
    key_maps = {}
    for index, e in enumerate(entries):
        key = e["data"][e["delta"]:e["delta"] + e["key_len"]]
        key_maps.setdefault((e["delta"], e["key_len"]), {}).setdefault(key, []).append(index)
    counts = [0] * len(entries)
    first = [0] * len(entries)
    step = 16
    for q in range(0, len(image) - 64, step):
        for (delta, key_len), table in key_maps.items():
            value = bytes(image[q + delta:q + delta + key_len])
            for index in table.get(value, ()):
                e = entries[index]
                if q + len(e["data"]) > len(image):
                    continue
                if all(e["mask"][i] == 0 or image[q + i] == e["data"][i]
                       for i in range(len(e["data"]))):
                    counts[index] += 1
                    first[index] = q
    unique = [counts[i] == 1 and first[i] == entries[i]["offset"] for i in range(len(entries))]
    # Anchors: the nearest uniquely matched function, by reference distance. Every entry gets
    # one, so a target image where a signature is ambiguous can still be placed by context.
    for e in entries:
        best = None
        for other, ou in zip(entries, unique):
            if not ou or other is e:
                continue
            distance = e["offset"] - other["offset"]
            if abs(distance) <= 0x20000 and (best is None or abs(distance) < abs(best[1])):
                best = (other["offset"], distance)
        e["anchor"] = best[0] if best else 0
        e["anchor_delta"] = best[1] if best else 0
    unique_count = sum(unique)
    anchor_count = sum(1 for e, u in zip(entries, unique) if not u and e["anchor"])
    hookable = sum(1 for e in entries if e["hook"])
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("// Generated by tools/re/gen_gnm_sigs.py from the CUSA03173 1.09 eboot; do not edit.\n")
        f.write(f"// {len(entries)} libGnm functions, {unique_count} with a unique signature, "
                f"{anchor_count} by anchor context, {hookable} with a movable prologue.\n")
        f.write("// {bb_offset, name, sdk, align, flags, delta, key_len, length, hook_length, "
                "anchor, anchor_delta, pattern, mask, hook_bytes}\n")
        f.write("// flags: 1 unique signature, 2 anchor context, 4 movable prologue.\n")
        for i, e in enumerate(entries):
            flags = (1 if unique[i] else 0) | (2 if e["anchor"] else 0) | (4 if e["hook"] else 0)
            name = e["name"].replace('"', "'")
            hook = e["hook"].hex() if e["hook"] else ""
            f.write(f'{{0x{e["offset"]:x}, "{name}", 0x{sdk:08x}, 16, {flags}, {e["delta"]}, '
                    f'{e["key_len"]}, {len(e["data"])}, {len(e["hook"]) if e["hook"] else 0}, '
                    f'0x{e["anchor"]:x}, {e["anchor_delta"]}, "{e["data"].hex()}", '
                    f'"{e["mask"].hex()}", "{hook}"}},\n')
    print(f"{len(entries)} functions: {unique_count} unique, {anchor_count} anchored, "
          f"{hookable} hookable -> {out}")


if __name__ == "__main__":
    main()
