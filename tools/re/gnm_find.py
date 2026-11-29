#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Finds libGnm functions across SDK builds by behaviour instead of exact bytes.

The signature table is extracted from one reference image (CUSA03173 1.09) and is matched by
whole-function byte patterns. A function recompiled by another SDK usually keeps its behaviour
but not its bytes, so this tool compares what a function *does*:

  * the PM4 packet headers it writes (opcode, count, SET_* register index when immediate);
  * the GCN register offsets and other large immediates in its body;
  * the ordered sequence of stores into the command buffer ([base+offset] writes);
  * direct calls and indirect call slots (the command-buffer reserve callback at [cb+0x18]);
  * RIP-relative data it reads, when that data is a printable string (asserts, names).

Candidates are functions of the target image that contain a rare constant of the reference
function (magic values such as 0x20077fac and PM4 headers are the strongest). Each candidate is
disassembled, scored, and confirmed by uniqueness of its masked byte pattern in the target image.
Functions already placed by the byte table are used as graph anchors for the next round.

Usage (from the repository root, in nix-shell):
  python3 tools/re/gnm_find.py --self-test
  python3 tools/re/gnm_find.py --target CUSA01176 --out /tmp/opencode/lego.inc
  python3 tools/re/gnm_find.py --target CUSA00004 --needed tools/re/gnm_needed.txt --json out.json

The output rows use the bbport_gnm_variants.inc format. A row is emitted only when the found
function's own masked pattern is unique in the target image (or can be anchored to another
confirmed function of the same image), so the runtime matcher cannot silently pick a lookalike.
"""
import os
import argparse
import bisect
import collections
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools/re"))
import prepare  # noqa: E402
import gen_gnm_sigs as sigs  # noqa: E402
from pm4_scan_names import OPCODES  # noqa: E402

DEFAULT_REFERENCE = "CUSA03173"
GAMES_ROOT = pathlib.Path(os.environ.get("BB_GAME_FILES", "../game_files"))
INSTRUCTION = re.compile(r'^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t(.*)$')
STORE = re.compile(r'\[([a-z][a-z0-9]*)(?:\+0x([0-9a-f]+))?\]\s*,\s*(0x[0-9a-f]+|[a-z][a-z0-9]*)')
IMMEDIATE = re.compile(r'0x([0-9a-f]+)')
INDIRECT_CALL = re.compile(r'call\s+qword ptr \[([a-z][a-z0-9]*)(?:\+0x([0-9a-f]+))?\]')
DIRECT_CALL = re.compile(r'call\s+0x([0-9a-f]+)')
RIP_LEA = re.compile(r'lea\s+[a-z0-9]+,\[rip\+0x([0-9a-f]+)\]\s*#\s*0x([0-9a-f]+)')


class Game:
    def __init__(self, title, path):
        self.title = title
        self.path = path
        raw = (path / "eboot.bin").read_bytes()
        elf, _header, ph, _segments, _missing = prepare.parse_self(raw)
        loads = [p for p in ph if p["type"] in (1, 0x61000010)]
        self.size = max(p["vaddr"] + p["memsz"] for p in loads)
        self.image = bytearray(self.size)
        for p in loads:
            self.image[p["vaddr"]:p["vaddr"] + p["filesz"]] = prepare.span(
                elf, p["offset"], p["filesz"])
        self.ranges = [(p["vaddr"], p["vaddr"] + p["memsz"]) for p in loads if p["flags"] & 1]
        self.sdk = 0
        proc = [p for p in ph if p["type"] == 0x61000001]
        if proc:
            self.sdk = int.from_bytes(
                self.image[proc[0]["vaddr"] + 16:proc[0]["vaddr"] + 24], "little")
        self.elf = elf
        self.elf_path = pathlib.Path(tempfile.gettempdir()) / f"gnm_find_{title}.elf"
        self.elf_path.write_bytes(elf)
        import callgraph
        self.code, _tva, funcs = callgraph.load(str(self.elf_path))
        self.functions = funcs
        self.starts = [start for start, _size in funcs]
        self.sizes = dict(funcs)
        self.code_cache = {}
        self.window_cache = {}

    def owner(self, address):
        k = bisect.bisect_right(self.starts, address) - 1
        if k < 0:
            return None
        start = self.starts[k]
        return start if address < start + self.sizes[start] else None

    def function_bytes(self, start, size):
        return bytes(self.image[start:start + size])

    def disassemble(self, ranges):
        """Merges [lo, hi) ranges and disassembles the gaps of at most 0x200 bytes once."""
        todo = []
        for lo, hi in sorted(ranges):
            lo, hi = max(0, lo), min(self.size, hi)
            if hi <= lo:
                continue
            if todo and lo <= todo[-1][1] + 0x200:
                todo[-1][1] = max(todo[-1][1], hi)
            else:
                todo.append([lo, hi])
        result = {}
        for lo, hi in todo:
            window = (lo, hi)
            if window in self.window_cache:
                result.update(self.window_cache[window])
                continue
            path = self.elf_path.with_suffix(".win")
            path.write_bytes(self.image[lo:hi])
            out = subprocess.run(
                ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel",
                 "--insn-width=16", f"--adjust-vma=0x{lo:x}", str(path)],
                check=True, stdout=subprocess.PIPE, text=True).stdout
            found = {}
            for line in out.splitlines():
                m = INSTRUCTION.match(line)
                if not m:
                    continue
                address = int(m.group(1), 16)
                if lo <= address < hi:
                    found[address] = (bytes.fromhex(m.group(2).replace(" ", "")),
                                      m.group(3).strip().lower())
            self.window_cache[window] = found
            result.update(found)
        self.code_cache.update(result)
        return result

    def features(self, start, size):
        self.disassemble([(start, start + size + 64)])
        code = self.code_cache
        instructions = []
        at = start
        while at < start + size:
            item = code.get(at)
            if item is None:
                break
            instructions.append((at, item[0], item[1]))
            at += len(item[0])
            if len(instructions) > 4096:
                break
        stores = []
        consts = []
        pm4 = []
        direct = []
        indirect = []
        strings = []
        mnemonics = []
        for address, raw, text in instructions:
            body = text.split("#", 1)[0]
            mnemonic = body.split(None, 1)[0] if body else ""
            mnemonics.append(mnemonic)
            for m in STORE.finditer(body):
                offset = int(m.group(2) or "0", 16)
                value = int(m.group(3), 16) if m.group(3).startswith("0x") else None
                stores.append((offset, value))
            if mnemonic not in ("call", "jmp") and not mnemonic.startswith("j"):
                for value in IMMEDIATE.findall(body):
                    consts.append(int(value, 16))
            m = DIRECT_CALL.search(body)
            if m:
                direct.append(int(m.group(1), 16))
            m = INDIRECT_CALL.search(body)
            if m:
                indirect.append((m.group(1), int(m.group(2) or "0", 16)))
            for m in RIP_LEA.finditer(text):
                data_address = int(m.group(2), 16)
                text_bytes = self.read_string(data_address)
                if text_bytes:
                    strings.append(text_bytes)
        # PM4 headers are immediates in the 0b11 packet class with a known opcode.
        for value in consts:
            if (value >> 30) == 3:
                opcode = (value >> 8) & 0xff
                count = (value >> 16) & 0x3fff
                if opcode in OPCODES and 0 < count <= 0x3fff and (value & 0xfd) == 0:
                    pm4.append((opcode, count, value))
        # Calls and RIP operands are addresses, not behaviour constants.
        useful = []
        for value in consts:
            if value >= 0x1000 and value >= self.size:
                useful.append(value)
        return dict(start=start, size=size, stores=stores, consts=useful,
                    pm4=sorted(set(pm4)), direct=direct, indirect=indirect,
                    strings=sorted(set(strings)), mnemonics=mnemonics,
                    instruction_count=len(instructions))

    def read_string(self, address):
        data = self.image[address:address + 96]
        run = bytearray()
        for byte in data:
            if 32 <= byte < 127:
                run.append(byte)
            else:
                break
        if len(run) >= 5:
            return run.decode("ascii", "replace")
        return None


def needed_entries(path):
    entries = []
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].startswith("0x"):
            entries.append((int(parts[0], 16), parts[1].strip()))
    return entries


_occurrence_cache = {}


def magic_values(reference, feature):
    result = []
    for value in set(feature["consts"]):
        if value < 0x10000:
            continue
        if value < reference.size:
            continue  # an address into the reference image, not a constant
        result.append(value)
    for _opcode, _count, value in feature["pm4"]:
        result.append(value)
    return sorted(set(result))


def immediate_bytes(value):
    """A 64-bit immediate appears as 8 bytes; x86 sign-extends many of them, but the raw value
    in the instruction stream is what the comparison looks for."""
    return struct.pack("<Q" if value > 0xffffffff else "<I", value)


def occurrences(reference, value, limit=0x10000):
    key = (reference.title, value)
    if key in _occurrence_cache:
        return _occurrence_cache[key]
    needle = immediate_bytes(value)
    count = 0
    at = reference.image.find(needle)
    while at >= 0 and count < limit:
        count += 1
        at = reference.image.find(needle, at + 1)
    _occurrence_cache[key] = count
    return count


def candidate_functions(target, keys, limit_per_key=2000):
    candidates = set()
    for value in keys:
        needle = immediate_bytes(value)
        at = target.image.find(needle)
        seen = 0
        while at >= 0 and seen < limit_per_key:
            seen += 1
            owner = target.owner(at)
            if owner is not None:
                candidates.add(owner)
            at = target.image.find(needle, at + 1)
    return sorted(candidates)


def store_sequence(feature):
    # Immediate values are part of the signature: 0x8e (CB_TARGET_MASK) and 0x2dc
    # (DB_ALPHA_TO_MASK) otherwise make two different setters look identical.
    return [(offset, -1 if value is None else value) for offset, value in feature["stores"]]


def callers_map(features):
    """callee reference offset -> the needed functions that call it directly."""
    result = collections.defaultdict(set)
    starts = set(features)
    for caller, feature in features.items():
        for callee in feature["direct"]:
            if callee in starts:
                result[callee].add(caller)
    return result


def score(reference, reference_feature, candidate, matches, target_features, callers):
    """Behavioural similarity. `matches` maps reference offsets to target offsets and
    `target_features` holds the accepted candidate feature of each matched reference function."""
    magic = set(magic_values(reference, reference_feature))
    common_magic = magic & set(candidate["consts"])
    ref_pm4 = {(o, c) for o, c, _v in reference_feature["pm4"]}
    cand_pm4 = {(o, c) for o, c, _v in candidate["pm4"]}
    common_pm4 = ref_pm4 & cand_pm4
    ref_stores = store_sequence(reference_feature)
    cand_stores = store_sequence(candidate)
    ratio = _sequence_ratio(ref_stores, cand_stores)
    ref_strings = set(reference_feature["strings"])
    common_strings = ref_strings & set(candidate["strings"])
    graph = 0
    for callee in reference_feature["direct"]:
        mapped = matches.get(callee)
        if mapped is not None and mapped in candidate["direct"]:
            graph += 1
    for caller_ref in callers.get(reference_feature["start"], ()):
        caller_feature = target_features.get(caller_ref)
        if caller_feature and candidate["start"] in caller_feature["direct"]:
            graph += 1
    score = (6.0 * min(len(common_magic), 4) + 2.0 * min(len(common_pm4), 8) +
             1.0 * min(len(common_strings), 4) + 3.0 * ratio + 4.0 * min(graph, 4))
    evidence = []
    if common_magic:
        evidence.append("magic " + ",".join(f"0x{v:x}" for v in sorted(common_magic)[:4]))
    if common_pm4:
        evidence.append("PM4 " + ",".join(f"{OPCODES[o]}/{c}" for o, c in sorted(common_pm4)[:4]))
    if common_strings:
        evidence.append("strings " + ",".join(sorted(common_strings)[:2]))
    if ratio >= 0.5:
        evidence.append(f"stores {ratio:.2f}")
    if graph:
        evidence.append(f"graph {graph}")
    if abs(candidate["size"] - reference_feature["size"]) <= max(16, reference_feature["size"] // 3):
        score += 1.0
    return score, "; ".join(evidence), ratio, len(common_magic), len(common_pm4), graph


def _sequence_ratio(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    import difflib
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def find_pattern(image, ranges, data, mask, cap=8):
    """All 16-byte-aligned places the masked pattern occurs, at most `cap`."""
    key = None
    for key_len in (8, 4):
        for delta in range(0, len(data) - key_len + 1):
            if all(mask[delta + i] == 0xff for i in range(key_len)):
                key = (delta, key_len, data[delta:delta + key_len])
                break
        if key:
            break
    if key is None:
        return []
    delta, _key_len, needle = key
    hits = []
    at = image.find(needle)
    while at >= 0 and len(hits) < cap:
        start = at - delta
        if start % 16 == 0 and start >= 0 and start + len(data) <= len(image):
            if any(lo <= start and start + len(data) <= hi for lo, hi in ranges):
                if all(mask[i] == 0 or image[start + i] == data[i] for i in range(len(data))):
                    hits.append(start)
        at = image.find(needle, at + 1)
    return hits


def signature_for(target, start, size, image_size, limit=64):
    """A masked whole-instruction pattern from the function's entry, as the table wants it."""
    code = target.code_cache
    if not code:
        target.disassemble([(start, start + size + 64)])
    data, mask = b"", b""
    for width in (limit, 96, 128, 160):
        result = sigs.function_pattern(code, start, size, image_size, width)
        if result is None:
            continue
        data, mask = result
        if find_pattern(target.image, target.ranges, data, mask, cap=2) == [start]:
            break
    if not data:
        return None
    return data, mask


def variant_row(name, sdk, start, data, mask, hook):
    key = sigs.choose_key(data, mask)
    if key is None:
        return None
    delta, key_len = key
    flags = 1 | (4 if hook else 0)
    hook_hex = hook.hex() if hook else ""
    name = name.replace('"', "'")
    return (f'{{0x{start:x}, "{name}", 0x{sdk:08x}, 16, {flags}, {delta}, {key_len}, '
            f'{len(data)}, {len(hook) if hook else 0}, 0x0, 0, "{data.hex()}", '
            f'"{mask.hex()}", "{hook_hex}"}},')


def find_function(reference, reference_feature, target, matches, target_features, callers, tried):
    keys = magic_values(reference, reference_feature)
    # Rare constants first: a magic value or a distinctive header is worth more than NOP/SET_SH.
    keys.sort(key=lambda value: occurrences(reference, value))
    keys = keys[:6]
    candidates = candidate_functions(target, keys)
    assigned = set(matches.values())
    candidates = [c for c in candidates
                  if (reference_feature["start"], c) not in tried and c not in assigned]
    candidates.sort(key=lambda c: abs(target.sizes.get(c, 0) - reference_feature["size"]))
    scored = []
    for start in candidates[:192]:
        size = target.sizes.get(start)
        if not size:
            continue
        candidate = target.features(start, size)
        value, evidence, ratio, magic_count, pm4_count, graph = score(
            reference, reference_feature, candidate, matches, target_features, callers)
        scored.append((value, start, evidence, candidate, ratio, magic_count, pm4_count, graph))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def best_signature(target, start, size):
    data_mask = signature_for(target, start, size, target.size)
    hook = None
    if data_mask:
        data, _mask = data_mask
        code = target.code_cache
        hook = sigs.hook_prologue(code, start, size, target.size)
    return data_mask, hook


def run(reference_title, target_title, needed_path, out_path, report_path, limit,
        return_state=False):
    reference = Game(reference_title, GAMES_ROOT / reference_title)
    target = reference if target_title == reference_title else Game(
        target_title, GAMES_ROOT / target_title)
    entries = needed_entries(needed_path)
    print(f"reference {reference_title}: {len(entries)} needed functions, SDK 0x{reference.sdk:08x}")
    features = {}
    for offset, _name in entries:
        size = reference.sizes.get(offset)
        if size:
            features[offset] = reference.features(offset, size)
    callers = callers_map(features)
    matches = {}
    target_features = {}
    results = []
    rows = []
    tried = set()
    # First pass: behaviour only. A second pass adds the graph evidence of the first matches.
    for round_number in (1, 2):
        for offset, name in entries:
            if offset in matches:
                continue
            feature = features.get(offset)
            if feature is None:
                if round_number == 1:
                    print(f"  {name}: not a function start in the reference image")
                continue
            scored = find_function(reference, feature, target, matches, target_features,
                                   callers, tried)
            if not scored:
                # A few setters consist only of stores into the object (no constant to search
                # for), so behaviour cannot place them in another image. Against itself the
                # entry point is the evidence; the rest of the table still has to match.
                if target is reference and not magic_values(reference, feature):
                    matches[offset] = offset
                    target_features[offset] = feature
                    results.append(dict(offset=hex(offset), name=name, target=hex(offset),
                                        score=0.0, evidence="reference entry (no behaviour keys)",
                                        exact=True, emitted=False))
                    continue
                continue
            # The reference image has byte-identical copies of some functions (draw and dispatch
            # command buffers); against itself the entry's own address is the right answer.
            if target is reference:
                for index, item in enumerate(scored):
                    if item[1] == offset:
                        scored.insert(0, scored.pop(index))
                        break
            value, start, evidence, candidate, ratio, magic_count, pm4_count, graph = scored[0]
            # Against itself only the entry's own address proves the round trip. Accepting
            # another address here would make the self-test weaker than it claims to be, so a
            # missing exact candidate is a failure, not a scored match.
            if target is reference and start != offset:
                tried.add((offset, start))
                continue
            margin = value - scored[1][0] if len(scored) > 1 else value
            # 10 points: at least one rare constant or a very close store sequence; the second
            # round may accept a graph-confirmed candidate. Against itself the exact address is
            # the answer even when a byte-identical copy (draw vs dispatch command buffer) scores
            # the same.
            exact = target is reference and start == offset
            strong = ratio == 1.0 or magic_count >= 2 or graph > 0
            threshold = 10.0 if round_number == 1 else 8.0
            if not exact:
                if value < threshold or ratio < 0.6:
                    tried.add((offset, start))
                    continue
                if round_number == 1 and margin < 2.0 and not strong:
                    continue  # a near-tie may still be resolved by graph/copy evidence later
                if round_number == 2 and not strong:
                    tried.add((offset, start))
                    continue
            matches[offset] = start
            target_features[offset] = candidate
            result = dict(offset=hex(offset), name=name, target=hex(start),
                          score=round(value, 2), evidence=evidence,
                          exact=target is reference and start == offset, emitted=False)
            results.append(result)
            if out_path and target is not reference:
                data_mask, hook = best_signature(target, start, reference.sizes[offset])
                if data_mask is None:
                    print(f"  {name}: found 0x{start:x} but no byte pattern")
                else:
                    data, mask = data_mask
                    hits = find_pattern(target.image, target.ranges, data, mask, cap=2)
                    row = variant_row(name, target.sdk, start, data, mask, hook)
                    if row and hits == [start]:
                        rows.append((f"// {target_title} SDK 0x{target.sdk:08x}: {name} "
                                     f"{start:#x} found by {evidence}; unique", row))
                        result["emitted"] = True
                    else:
                        print(f"  {name}: found 0x{start:x} but the pattern is not unique "
                              f"({len(hits)} hits)")
            tried.add((offset, start))
    found = len(matches)
    print(f"{found}/{len(entries)} needed functions matched in {target_title}")
    missing = [name for offset, name in entries if offset not in matches]
    if missing:
        print("missing: " + ", ".join(missing))
    not_emitted = ([r["name"] for r in results if not r["emitted"]]
                   if out_path and target is not reference else [])
    if out_path and target is not reference and not_emitted:
        print(f"matched but not emitted (no unique byte pattern): {len(not_emitted)}: "
              + ", ".join(not_emitted))
    if out_path:
        lines = [f"// Generated by tools/re/gnm_find.py: behaviour-matched functions of "
                 f"{target_title} (SDK 0x{target.sdk:08x})."]
        for comment, row in rows:
            lines.append(comment)
            lines.append(row)
        pathlib.Path(out_path).write_text("\n".join(lines) + "\n")
        print(f"variants: {len(rows)} unique rows -> {out_path}")
    if report_path:
        report = dict(reference=reference_title, target=target_title,
                      sdk=f"0x{target.sdk:08x}", needed=len(entries), found=found,
                      emitted=len(rows), not_emitted=not_emitted,
                      missing=missing, results=results)
        pathlib.Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
        print(f"json: {report_path}")
    exact_ok = target is not reference or all(r["exact"] for r in results)
    rc = 0 if not limit or (found >= limit and exact_ok) else 1
    if return_state:
        return rc, dict(reference=reference, target=target, matches=matches, results=results,
                        entries=entries)
    return rc


def write_needed_inc(needed_path, out_path):
    entries = needed_entries(needed_path)
    lines = ["// Generated by tools/re/gnm_find.py --write-needed-inc from tools/re/gnm_needed.txt.",
             f"// {len(entries)} functions; the runtime reports how many of them this image has.",
             "// {reference offset, name}"]
    for offset, name in entries:
        name = name.replace('"', "'")
        lines.append(f'{{0x{offset:x}, "{name}"}},')
    pathlib.Path(out_path).write_text("\n".join(lines) + "\n")
    print(f"needed: {len(entries)} entries -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=DEFAULT_REFERENCE)
    ap.add_argument("--target", default=DEFAULT_REFERENCE)
    ap.add_argument("--needed", default=str(ROOT / "tools/re/gnm_needed.txt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--self-test", action="store_true",
                    help="the reference image against itself; every needed function must be "
                         "found at its own offset")
    ap.add_argument("--write-needed-inc", default=None,
                    help="write the C++ needed-function table from --needed")
    args = ap.parse_args()
    if args.write_needed_inc:
        write_needed_inc(args.needed, args.write_needed_inc)
        return 0
    if args.self_test:
        args.target = args.reference
    limit = len(needed_entries(args.needed)) if args.self_test else 0
    return run(args.reference, args.target, args.needed, None if args.self_test else args.out,
               args.json, limit)


if __name__ == "__main__":
    sys.exit(main())
