#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""libGnm signature coverage over eboot images, without launching a game.

Reads the generated table (gpu/gnm_lib/bbport_gnm_signatures.inc) and the plaintext SELF/ELF
dump of each game's eboot, finds each signature in an executable segment, and reports what the
runtime matcher would identify. The matching rules are the C++ matcher's:
  * a signature is compared at every 16-byte-aligned offset of an executable range;
  * a match accepted by its own bytes must be the only one for that signature;
  * an entry whose own bytes are ambiguous is placed by an anchor (a uniquely matched function
    and the reference distance), then its pattern is checked at the predicted address.

Usage:
  python3 tools/re/gnm_coverage.py [--games-root DIR] [--json FILE] [TITLE ...]
"""
import os
import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare  # noqa: E402

DEFAULT_TITLES = ["CUSA03173", "CUSA00004", "CUSA01176", "CUSA00606"]
DRIVER_SOURCE = ROOT / "gpu/platform/gnm/gnm_driver.cpp"
# Needed draw-path methods that some games call through libSceGnmDriver instead of linking the
# command-buffer code into the eboot. There is no signature to port for those: the HLE exports
# already handle them, so they count as covered by import.
NEEDED_IMPORTS = {
    "dcb.drawIndex": "sceGnmDrawIndex",
    "dcb.drawIndexAuto": "sceGnmDrawIndexAuto",
    "dcb.drawIndexOffset": "sceGnmDrawIndexOffset",
    "dcb.drawIndexIndirect": "sceGnmDrawIndexIndirect",
    "dcb.drawIndirect": "sceGnmDrawIndirect",
    "dcb.dispatch": "sceGnmDispatchDirect",
    "dcb.dispatchIndirect": "sceGnmDispatchIndirect",
}
LINE = re.compile(r'^\{(0x[0-9a-f]+), "([^"]*)", 0x([0-9a-f]+), (\d+), (\d+), (\d+), (\d+), '
                  r'(\d+), (\d+), (0x[0-9a-f]+), (-?\d+), "([0-9a-f]*)", "([0-9a-f]*)", '
                  r'"([0-9a-f]*)"\},$')
COVERAGE_LINE = re.compile(r'^\{(0x[0-9a-f]+), "([^"]*)", (kCoveredInline|kCoveredAtUse|'
                           r'kNotNeeded)\},$')


def load_coverage(path):
    """The reasons in bbport_gnm_coverage.inc, keyed by (sdk, name); the C++ line uses them."""
    rows = {}
    path = pathlib.Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            m = COVERAGE_LINE.match(line.strip())
            if m:
                rows[(int(m.group(1), 16), m.group(2))] = m.group(3)
    return rows


def load_table(paths):
    entries = []
    for path in paths:
        path = pathlib.Path(path)
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            m = LINE.match(line)
            if not m:
                continue
            entries.append(dict(
                bb_offset=int(m.group(1), 16), name=m.group(2), sdk=int(m.group(3), 16),
                align=int(m.group(4)), flags=int(m.group(5)), delta=int(m.group(6)),
                key_len=int(m.group(7)), length=int(m.group(8)), hook_len=int(m.group(9)),
                anchor=int(m.group(10), 16), anchor_delta=int(m.group(11)),
                data=bytes.fromhex(m.group(12)), mask=bytes.fromhex(m.group(13)),
            ))
    if not entries:
        raise SystemExit(f"no signatures in {paths}")
    return entries


def load_needed(path):
    """{reference offset, name} lines: the functions a game's draw path needs."""
    if not path:
        return []
    entries = []
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].startswith("0x"):
            entries.append((int(parts[0], 16), parts[1].strip()))
    return entries


def export_names():
    """NID -> sceGnm* name from the HLE export table (the game imports the NID)."""
    names = {}
    for line in DRIVER_SOURCE.read_text().splitlines():
        m = re.match(r'\s*\{"([^"#]+)",(.*)\}\s*,?\s*$', line)
        if not m:
            continue
        found = re.search(r'Fn\((sceGnm\w+)\)', m.group(2)) or \
            re.search(r'"(sceGnm\w+)"', m.group(2))
        if found:
            names[m.group(1)] = found.group(1)
    return names


def imported_nids(path):
    """The NIDs the eboot imports (undefined symbols of the SELF's dynamic table)."""
    elf, _header, ph, _segments, _missing = prepare.parse_self(
        (pathlib.Path(path) / "eboot.bin").read_bytes())
    dynamic = next((p for p in ph if p["type"] == 2), None)
    library = next((p for p in ph if p["type"] == 0x61000000), None)
    if dynamic is None or library is None:
        return set()
    tags = {}
    for pos in range(dynamic["offset"], dynamic["offset"] + dynamic["filesz"], 16):
        tag, value = prepare.unpack("<QQ", elf, pos)
        if tag == 0:
            break
        tags[tag] = value
    blob = prepare.span(elf, library["offset"], library["filesz"])
    strings = prepare.span(blob, tags[0x61000035], tags[0x61000037])
    symbols = prepare.span(blob, tags[0x61000039], tags[0x6100003f])
    nids = set()
    for pos in range(0, len(symbols), 24):
        name, _info, _other, section, _value, _size = prepare.unpack("<IBBHQQ", symbols, pos)
        if section != 0:
            continue
        end = strings.find(b"\0", name)
        nids.add(strings[name:end].decode("ascii", "replace").split("#", 1)[0])
    return nids


def needed_coverage(needed, table, matched, hits, sdk, imports=frozenset(),
                    exports=None, coverage=None):
    """How many draw-path functions this image covers, in its code, through an import, or by the
    hand-checked reason (inline / learned at first bind / not used by this game)."""
    found, unique, context, by_import = 0, 0, 0, 0
    imported = []
    missing = []
    by_reason = {"kCoveredInline": 0, "kCoveredAtUse": 0, "kNotNeeded": 0}
    exports = exports or {}
    coverage = coverage or {}
    for offset, name in needed:
        best = None
        for index in matched:
            entry = table[index]
            if entry["name"] != name:
                continue
            if best is None or (entry["sdk"] == sdk and table[best]["sdk"] != sdk):
                best = index
        if best is None:
            import_name = NEEDED_IMPORTS.get(name)
            if import_name and any(exports.get(nid) == import_name for nid in imports):
                by_import += 1
                imported.append(name)
                continue
            reason = coverage.get((sdk, name))
            if reason:
                by_reason[reason] += 1
                continue
            missing.append(name)
            continue
        found += 1
        if len(hits[best]) == 1:
            unique += 1
        else:
            context += 1
    return found, unique, context, by_import, imported, missing, by_reason


def load_game(path: pathlib.Path):
    elf, header, ph, segments, missing = prepare.parse_self((path / "eboot.bin").read_bytes())
    loads = [p for p in ph if p["type"] in (1, 0x61000010)]
    size = max(p["vaddr"] + p["memsz"] for p in loads)
    image = bytearray(size)
    for p in loads:
        image[p["vaddr"]:p["vaddr"] + p["filesz"]] = prepare.span(elf, p["offset"], p["filesz"])
    ranges = [(p["vaddr"], p["vaddr"] + p["memsz"]) for p in loads if p["flags"] & 1]
    sdk = 0
    proc = [p for p in ph if p["type"] == 0x61000001]
    if proc:
        sdk = int.from_bytes(image[proc[0]["vaddr"] + 16:proc[0]["vaddr"] + 24], "little")
    return image, ranges, sdk


def identify(image, ranges, entries):
    """The runtime matcher: signature pass, then the anchor-context pass."""
    key_maps = {}
    for index, e in enumerate(entries):
        key = e["data"][e["delta"]:e["delta"] + e["key_len"]]
        key_maps.setdefault((e["delta"], e["key_len"]), {}).setdefault(key, []).append(index)
    hits = [[] for _ in entries]
    for lo, hi in ranges:
        q = (lo + 15) & ~15
        while q + 64 <= hi:
            for (delta, key_len), table in key_maps.items():
                value = bytes(image[q + delta:q + delta + key_len])
                for index in table.get(value, ()):
                    e = entries[index]
                    if q + e["length"] > hi:
                        continue
                    if all(e["mask"][i] == 0 or image[q + i] == e["data"][i]
                           for i in range(e["length"])):
                        hits[index].append(q)
            q += 16
    matched = {}
    unique_at = {}
    for index, offsets in enumerate(hits):
        if len(offsets) == 1:
            matched[index] = offsets[0]
            unique_at[offsets[0]] = index
    context = 0
    for index, e in enumerate(entries):
        if index in matched or not e["anchor"]:
            continue
        anchor_index = next((i for i, x in enumerate(entries) if x["bb_offset"] == e["anchor"]), None)
        if anchor_index is None or anchor_index not in matched:
            continue
        candidate = matched[anchor_index] + e["anchor_delta"]
        # A foreign-SDK variant may uniquely cover the same function while this entry's own
        # bytes are ambiguous; the shared name says the overlap is intended.
        occupant = unique_at.get(candidate)
        same_function = (occupant is not None and e["name"] and
                         entries[occupant]["name"] == e["name"])
        if candidate % 16 or candidate < 0 or (occupant is not None and not same_function):
            continue
        if not any(lo <= candidate and candidate + e["length"] <= hi for lo, hi in ranges):
            continue
        if all(e["mask"][i] == 0 or image[candidate + i] == e["data"][i]
               for i in range(e["length"])):
            matched[index] = candidate
            context += 1
    return matched, hits, context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-root", default=os.environ.get("BB_GAME_FILES", "../game_files"))
    ap.add_argument("--table", default=None,
                    help="generated table (default: gpu/gnm_lib/bbport_gnm_signatures.inc "
                         "and bbport_gnm_variants.inc)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--needed", default=str(ROOT / "tools/re/gnm_needed.txt"),
                    help="draw-path functions to count by name (default: tools/re/gnm_needed.txt)")
    ap.add_argument("titles", nargs="*", default=DEFAULT_TITLES)
    args = ap.parse_args()
    tables = [args.table] if args.table else [
        ROOT / "gpu/gnm_lib/bbport_gnm_signatures.inc",
        ROOT / "gpu/gnm_lib/bbport_gnm_variants.inc"]
    entries = load_table(tables)
    coverage = load_coverage(ROOT / "gpu/gnm_lib/bbport_gnm_coverage.inc")
    needed = load_needed(args.needed)
    exports = export_names()
    root = pathlib.Path(args.games_root)
    report = {"signatures": len(entries), "games": {}}
    sdk_names = {e["sdk"] for e in entries}
    print(f"signatures: {len(entries)} ({len(sdk_names)} SDK variants: "
          + ", ".join(f"0x{s:08x}" for s in sorted(sdk_names)) + ")")
    print("own = entries recorded for the game's SDK; foreign = entries from other SDK "
          "variants that still match its bytes")
    print(f"{'game':<10} {'sdk':<10} {'own':>7} {'foreign':>7} {'unique':>6} {'ctx':>4} "
          f"{'ambig':>5} {'named':>7} {'hookable':>9}")
    for title in args.titles:
        path = root / title
        if not (path / "eboot.bin").exists():
            print(f"{title:<10} no eboot.bin")
            continue
        image, ranges, sdk = load_game(path)
        matched, hits, context = identify(image, ranges, entries)
        imports = imported_nids(path) if needed else set()
        (needed_found, needed_unique, needed_context, needed_import, needed_import_names,
         needed_missing, needed_reasons) = needed_coverage(needed, entries, matched, hits, sdk,
                                                           imports, exports, coverage)
        own = [i for i, e in enumerate(entries) if e["sdk"] == sdk]
        foreign = [i for i, e in enumerate(entries) if e["sdk"] != sdk]
        own_found = sum(1 for i in own if i in matched)
        foreign_found = sum(1 for i in foreign if i in matched)
        named = [i for i, e in enumerate(entries) if e["name"]]
        named_found = sum(1 for i in named if i in matched)
        hookable = [i for i, e in enumerate(entries) if e["hook_len"] >= 5]
        hookable_found = sum(1 for i in hookable if i in matched)
        ambiguous = sum(1 for offsets in hits if len(offsets) > 1)
        missing = [i for i in own if i not in matched]
        print(f"{title:<10} 0x{sdk:08x} {own_found:>3}/{len(own):<3} "
              f"{foreign_found:>3}/{len(foreign):<3} {len(matched) - context:>6} {context:>4} "
              f"{ambiguous:>5} {named_found:>3}/{len(named):<2} "
              f"{hookable_found:>4}/{len(hookable):<4}")
        if needed:
            covered = needed_found + needed_import + sum(needed_reasons.values())
            print(f"  needed {covered}/{len(needed)} covered ({needed_found} in image: "
                  f"{needed_unique} unique, {needed_context} by anchor; "
                  f"{needed_import} by import; "
                  f"{needed_reasons['kCoveredInline']} inline, "
                  f"{needed_reasons['kCoveredAtUse']} learned at first bind, "
                  f"{needed_reasons['kNotNeeded']} not used)"
                  + (f"; missing: {', '.join(needed_missing)}" if needed_missing else
                     "; missing: none"))
            if needed_import_names:
                print(f"  covered by import: {', '.join(needed_import_names)}")
        game = dict(signatures=len(entries), sdk=f"0x{sdk:08x}",
                    own=len(own), own_found=own_found,
                    foreign=len(foreign), foreign_found=foreign_found,
                    found=len(matched), unique=len(matched) - context,
                    context=context, ambiguous=ambiguous, missing=len(missing),
                    named_found=named_found, named=len(named), hookable_found=hookable_found,
                    hookable=len(hookable), exec_ranges=[[hex(a), hex(b)] for a, b in ranges],
                    needed=len(needed), needed_found=needed_found,
                    needed_unique=needed_unique, needed_context=needed_context,
                    needed_import=needed_import, needed_import_names=needed_import_names,
                    needed_reasons=needed_reasons,
                    needed_missing=needed_missing)
        if title == "CUSA03173":
            # Foreign-SDK variants carry their own image's offsets; only an entry recorded for
            # this SDK may be checked against the reference address.
            wrong = [dict(offset=hex(entries[i]["bb_offset"]), matched=hex(off),
                          name=entries[i]["name"])
                     for i, off in matched.items()
                     if entries[i]["sdk"] == sdk and off != entries[i]["bb_offset"]]
            game["reference_offset_mismatches"] = wrong
            if wrong:
                print(f"  reference offsets differ: {len(wrong)} (first: {wrong[:3]})")
        if missing:
            sample = [dict(offset=hex(entries[i]["bb_offset"]), name=entries[i]["name"],
                           anchor=hex(entries[i]["anchor"]),
                           hits=len(hits[i])) for i in missing[:12]]
            game["missing_sample"] = sample
            for item in sample:
                print(f"  missing {item['offset']} {item['name'] or '(unnamed)'} "
                      f"anchor={item['anchor']} hits={item['hits']}")
        report["games"][title] = game
        del image
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
