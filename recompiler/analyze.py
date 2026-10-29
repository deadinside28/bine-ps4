#!/usr/bin/env python3
"""Reproducible inventory and CFG evidence for Bloodborne CPU recompilation."""
import argparse
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from image import Image, ROOT, sfo
from prepare import nid


def describe(image, out):
    functions = image.functions()
    image_size = max(p["vaddr"] + p["memsz"] for p in image.loads)
    flat = bytearray(image_size)
    for p in image.loads:
        flat[p["vaddr"]:p["vaddr"] + p["filesz"]] = image.data[p["offset"]:p["offset"] + p["filesz"]]
    info = image.info
    imports = [s for s in info["symbols"] if s["name"] and not s["section"]]
    exports = [s for s in info["symbols"] if s["section"]]
    relocation_types = Counter(r[1] for r in info["relocs"])
    starts = {f["address"] for f in functions}
    code_pointers = [dict(slot=slot, target=addend) for slot, kind, _, addend in info["relocs"]
                     if kind == 8 and addend in starts]
    overlaps, gaps, covered_end, union_bytes = 0, [], None, 0
    for f in functions:
        a, b = f["address"], f["address"] + f["size"]
        if covered_end is None:
            union_bytes += b - a
        elif a < covered_end:
            overlaps += 1
            union_bytes += max(0, b - covered_end)
        else:
            union_bytes += b - a
            if a > covered_end:
                gaps.append((covered_end, a))
        covered_end = max(covered_end or 0, b)
    inventory = dict(source=str(image.path.resolve()), source_sha256=info["sha256"],
                     source_bytes=image.path.stat().st_size,
                     image_sha256=hashlib.sha256(flat).hexdigest(), image_bytes=image_size,
                     architecture="x86-64", elf_type=hex(info["header"][1]), entry=info["header"][4],
                     section_headers=info["header"][12], program_headers=info["ph"],
                     missing_optional_segments=info["missing"],
                     unwind_ranges=len(functions), unwind_range_union_bytes=union_bytes,
                     overlapping_unwind_ranges=overlaps,
                     unwind_ranges_with_lsda=sum(bool(f["lsda"]) for f in functions),
                     executable_segment_bytes=sum(p["filesz"] for p in image.executable),
                     relocations=len(info["relocs"]), relocation_types=dict(relocation_types),
                     relocation_code_pointers=len(code_pointers), imports=len(imports), exports=len(exports),
                     import_libraries=dict(Counter(s["identity"][1][0] for s in imports)),
                     largest_ranges=sorted(functions, key=lambda f: f["size"], reverse=True)[:15],
                     largest_unwind_gaps=sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:15])
    out.mkdir(parents=True, exist_ok=True)
    (out / "eboot.elf").write_bytes(image.data)
    (out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (out / "unwind.json").write_text(json.dumps(functions, separators=(",", ":")) + "\n")
    (out / "imports.json").write_text(json.dumps(imports, indent=2) + "\n")
    (out / "code-pointers.json").write_text(json.dumps(code_pointers, separators=(",", ":")) + "\n")
    with (out / "ranges.tsv").open("w") as stream:
        for f in functions:
            stream.write(f'{f["address"]}\t{f["size"]}\t{image.offset(f["address"], f["size"])}\n')
    return inventory, functions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "out/recompiler")
    parser.add_argument("--scanner", type=Path, default=ROOT / "out/recompiler/build/bb-cpu-scan")
    args = parser.parse_args()
    image = Image(args.game / "eboot.bin")
    inventory, functions = describe(image, args.out)
    inventory["sfo"] = sfo((args.game / "sce_sys/param.sfo").read_bytes())
    (args.out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    subprocess.run([str(args.scanner), str(args.out / "eboot.elf"), str(args.out / "ranges.tsv"),
                    str(args.out / "functions.jsonl"), str(args.out / "candidates.jsonl"),
                    str(args.out / "scan.json")], check=True)
    scan = json.loads((args.out / "scan.json").read_text())
    # Import thunks and CRT routines need additional seeds: PLT has no FDEs.
    direct_targets = set()
    with (args.out / "functions.jsonl").open() as stream:
        for line in stream:
            for edge in json.loads(line)["edges"]:
                if edge["kind"] == "call":
                    direct_targets.add(edge["target"])
    starts = {f["address"] for f in functions}
    all_starts = sorted(starts | direct_targets)
    invalid_targets = []
    extra_ranges = []
    for address in sorted(direct_targets - starts):
        ph = next((p for p in image.executable
                   if p["vaddr"] <= address < p["vaddr"] + p["filesz"]), None)
        if ph is None:
            invalid_targets.append(address)
            continue
        pos = bisect.bisect_right(all_starts, address)
        end = min(ph["vaddr"] + ph["filesz"], address + 65536,
                  all_starts[pos] if pos < len(all_starts) else ph["vaddr"] + ph["filesz"])
        extra_ranges.append((address, end - address, image.offset(address)))
    with (args.out / "extra-ranges.tsv").open("w") as stream:
        for row in extra_ranges:
            stream.write("\t".join(map(str, row)) + "\n")
    subprocess.run([str(args.scanner), str(args.out / "eboot.elf"), str(args.out / "extra-ranges.tsv"),
                    str(args.out / "extra-functions.jsonl"), str(args.out / "extra-candidates.jsonl"),
                    str(args.out / "extra-scan.json")], check=True)
    symbols_by_slot = {slot: image.info["symbols"][symbol]
                       for slot, kind, symbol, _ in image.info["relocs"] if kind in (6, 7)}
    fatal = {nid(name): name for name in ("__stack_chk_fail", "abort", "exit", "_exit")}
    thunks, noreturn = [], []
    with (args.out / "extra-functions.jsonl").open() as stream:
        for line in stream:
            f = json.loads(line)
            if f["instructions"] != 1 or len(f["edges"]) != 1:
                continue
            edge = f["edges"][0]
            op = edge.get("operand", {})
            if edge["kind"] != "indirect_jump" or op.get("base") != "rip" or op.get("index") != "none":
                continue
            slot = edge["site"] + edge["length"] + op["disp"]
            symbol = symbols_by_slot.get(slot)
            if symbol is None:
                continue
            thunks.append(dict(address=f["address"], slot=slot, symbol=symbol["name"], identity=symbol["identity"]))
            identity = symbol["identity"]
            if identity and identity[0] in fatal and identity[1][0] in ("libc", "libkernel", "libSceLibcInternal"):
                noreturn.append(dict(address=f["address"], name=fatal[identity[0]], identity=identity))
    (args.out / "import-thunks.json").write_text(json.dumps(thunks, indent=2) + "\n")
    (args.out / "noreturn.json").write_text(json.dumps(noreturn, indent=2) + "\n")
    (args.out / "noreturn.tsv").write_text("".join(f'{f["address"]}\n' for f in noreturn))
    if noreturn:
        # Do not decode inline jump tables after calls that provably cannot return.
        subprocess.run([str(args.scanner), str(args.out / "eboot.elf"), str(args.out / "ranges.tsv"),
                        str(args.out / "functions.jsonl"), str(args.out / "candidates.jsonl"),
                        str(args.out / "scan.json"), str(args.out / "noreturn.tsv")], check=True)
        scan = json.loads((args.out / "scan.json").read_text())
    imports_by_slot = {slot: image.info["symbols"][symbol]["name"]
                       for slot, kind, symbol, _ in image.info["relocs"] if kind in (6, 7)}
    known_calls, new_targets, resolved_imports = 0, Counter(), 0
    indirect_forms = Counter()
    with (args.out / "functions.jsonl").open() as stream:
        for line in stream:
            f = json.loads(line)
            for e in f["edges"]:
                if e["kind"] == "call":
                    if e["target"] in starts:
                        known_calls += 1
                    else:
                        new_targets[e["target"]] += 1
                elif e["kind"] in ("indirect_call", "indirect_jump"):
                    op = e["operand"]
                    indirect_forms[(e["kind"], op["type"], op.get("base", ""))] += 1
                    if op["type"] == "mem" and op["base"] == "rip" and op["index"] == "none":
                        slot = e["site"] + e["length"] + op["disp"]
                        resolved_imports += slot in imports_by_slot
    scan["direct_calls_to_unwind_starts"] = known_calls
    scan["decoded_import_thunks"] = len(thunks)
    scan["initial_invalid_direct_call_targets"] = invalid_targets
    scan["extra_ranges"] = len(extra_ranges)
    scan["indirect_sites_to_import_slots"] = resolved_imports
    scan["distinct_direct_call_targets_outside_unwind_starts"] = len(new_targets)
    scan["direct_call_targets_outside_unwind_starts"] = sorted(new_targets.items())
    scan["indirect_forms"] = [{"kind": k[0], "operand": k[1], "base": k[2], "count": v}
                              for k, v in sorted(indirect_forms.items())]
    scan["unwind_coverage_is_complete"] = False
    (args.out / "scan.json").write_text(json.dumps(scan, indent=2) + "\n")
    issues = []
    with (args.out / "functions.jsonl").open() as stream:
        for line in stream:
            f = json.loads(line)
            if f["invalid"] or f["conflicts"] or f["falloff"]:
                issues.append({key: f[key] for key in ("address", "size", "invalid", "first_invalid", "conflicts", "falloff")})
    (args.out / "cfg-issues.json").write_text(json.dumps(issues, indent=2) + "\n")
    bundled = []
    for name in ("libc.prx", "libSceFios2.prx"):
        m = Image(args.game / "sce_module" / name)
        fdes = m.functions()
        bundled.append(dict(name=name, source_sha256=m.info["sha256"],
                            source_bytes=m.path.stat().st_size,
                            unwind_ranges=len(fdes), executable_bytes=sum(p["filesz"] for p in m.executable),
                            imports=sum(bool(s["name"]) and not s["section"] for s in m.info["symbols"]),
                            tls=[p for p in m.info["ph"] if p["type"] == 7]))
    (args.out / "bundled-modules.json").write_text(json.dumps(bundled, indent=2) + "\n")
    print(json.dumps({"source_sha256": inventory["source_sha256"], "image_sha256": inventory["image_sha256"],
                      "unwind_ranges": inventory["unwind_ranges"], "instructions": scan["instructions"],
                      "indirect_calls": scan["indirect_calls"], "indirect_jumps": scan["indirect_jumps"],
                      "invalid_sites": scan["invalid_sites"], "output": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
