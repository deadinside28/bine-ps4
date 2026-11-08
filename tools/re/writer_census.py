#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Groups a BB_WRITER_CENSUS_FILE by game function and classifies the writers.

The writer census records one line per site: source (libc/file/dma/direct), 'g' or 'h' (guest or
host address), the caller (declared copies) or the faulting instruction (direct), and its event and
byte counts. Guest addresses are image offsets of the eboot (0x800000000 at run time, 0 in the
ELF): function starts come from .eh_frame_hdr (tools/re/callgraph.py), callers from a direct-call
scan, and the body is disassembled by objdump to tell a SIMD copy/fill loop from scalar stores and
unpacking.

Usage (from the repository root, in nix-shell):
  python3 tools/re/writer_census.py --census out/writer_bb.txt --elf out/eboot.elf
"""
import argparse
import bisect
import collections
import pathlib
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import callgraph  # noqa: E402

VECTOR_STORE = re.compile(
    r'\bv?mov(?:ups|upd|dqu|dqa|aps|apd|ntdq|ntps)\s+[^,]*\[[^\]]*\]\s*,', re.I)
SCALAR_STORE = re.compile(
    r'\bmov\w*\s+(?:byte|word|dword|qword)\s+ptr\s*\[[^\]]+\]\s*,', re.I)
REP_STORE = re.compile(r'\brep(?:e|ne)?\s+(?:movs|stos)', re.I)
BACKWARD_JUMP = re.compile(r'^\s*([0-9a-f]+):\s*(j[a-z]+)\s+([0-9a-f]+)(?:\s|$)')
BITOP = re.compile(r'\b(shr|shl|sar|sal|and|or|xor|not|rol|ror)\b', re.I)

COPY_KINDS = ('copy/fill (rep movs/stos)', 'copy/fill (SIMD store loop)')


def load_functions(elf):
    code, tva, funcs = callgraph.load(elf)
    starts = [start for start, _size in funcs]
    sizes = dict(funcs)

    def owner(vaddr):
        k = bisect.bisect_right(starts, vaddr) - 1
        return starts[k] if k >= 0 and vaddr < starts[k] + sizes[starts[k]] else None

    callers = collections.defaultdict(set)
    for match in re.finditer(b'[\xe8\xe9]', code):
        i = match.start()
        if i + 5 > len(code):
            continue
        rel = struct.unpack_from('<i', code, i + 1)[0]
        target = tva + i + 5 + rel
        if target not in sizes:
            continue
        source = owner(tva + i)
        if source is not None:
            callers[target].add(source)
    return starts, sizes, owner, callers


def raw_text(elf):
    """A PS4 SELF eboot is an ELF with program headers but no sections (e_type 0xfe10):
    objdump refuses it, so hand it the executable PT_LOAD as a raw image."""
    data = pathlib.Path(elf).read_bytes()
    if len(data) < 64 or data[:4] != b'\x7fELF':
        return None
    e_type, = struct.unpack_from('<H', data, 16)
    if e_type in (2, 3):
        return None
    phoff, = struct.unpack_from('<Q', data, 0x20)
    phnum, = struct.unpack_from('<H', data, 0x38)
    for i in range(phnum):
        p_type, _flags, off, vaddr, _paddr, filesz = struct.unpack_from(
            '<IIQQQQ', data, phoff + 56 * i)
        if p_type == 1 and _flags & 1:
            import tempfile
            raw = tempfile.NamedTemporaryFile(
                prefix='writer_census_', suffix='.text', delete=False)
            raw.write(data[off:off + filesz])
            raw.close()
            return raw.name, vaddr
    return None


def disassemble(image, start, size, tva=None):
    if tva is not None:
        command = ['objdump', '-D', '-b', 'binary', '-m', 'i386:x86-64', '-M', 'intel',
                   '--no-show-raw-insn', f'--adjust-vma={tva}',
                   f'--start-address={start}', f'--stop-address={start + size}', image]
    else:
        command = ['objdump', '-d', '-M', 'intel', '--no-show-raw-insn',
                   f'--start-address={start}', f'--stop-address={start + size}', image]
    try:
        return subprocess.run(command, capture_output=True, text=True, check=False).stdout.splitlines()
    except FileNotFoundError:
        return []


class Classifier:
    def __init__(self, elf, sizes):
        self.elf = elf
        self.sizes = sizes
        self.cache = {}
        raw = raw_text(elf)
        self.image, self.tva = raw if raw else (elf, None)

    def get(self, function):
        if function not in self.sizes:
            return 'no function map', 0, 0
        if function not in self.cache:
            lines = disassemble(self.image, function, self.sizes[function], self.tva)
            vector = sum(1 for line in lines if VECTOR_STORE.search(line))
            scalar = sum(1 for line in lines
                         if SCALAR_STORE.search(line) and not VECTOR_STORE.search(line))
            rep = sum(1 for line in lines if REP_STORE.search(line))
            bitops = sum(1 for line in lines if BITOP.search(line))
            backward = False
            for line in lines:
                match = BACKWARD_JUMP.search(line)
                if match and int(match.group(3), 16) < int(match.group(1), 16):
                    backward = True
                    break
            if rep:
                kind = 'copy/fill (rep movs/stos)'
            elif vector and backward:
                kind = 'copy/fill (SIMD store loop)'
            elif vector:
                kind = 'SIMD stores'
            elif scalar >= 8:
                kind = 'constant stores'
            elif bitops >= 8 and scalar >= 2:
                kind = 'unpack/decode'
            else:
                kind = 'other'
            self.cache[function] = (kind, vector, scalar)
        return self.cache[function]


def read_census(path):
    records = []
    for line in pathlib.Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        source, kind, key, events, written = parts
        records.append((source, kind, int(key, 0), int(events), int(written)))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--census', required=True)
    parser.add_argument('--elf', required=True)
    parser.add_argument('--base', type=lambda value: int(value, 0), default=0x800000000)
    parser.add_argument('--top', type=int, default=20)
    args = parser.parse_args()

    _starts, sizes, owner, callers = load_functions(args.elf)
    classifier = Classifier(args.elf, sizes)
    records = read_census(args.census)

    groups = collections.defaultdict(lambda: [0, 0])  # (source, function or None) -> events, bytes
    host = collections.defaultdict(lambda: [0, 0])
    unmapped = collections.defaultdict(lambda: [0, 0])
    total_events = collections.Counter()
    total_bytes = collections.Counter()
    for source, kind, key, events, written in records:
        total_events[source] += events
        total_bytes[source] += written
        if kind != 'g':
            host[source][0] += events
            host[source][1] += written
            continue
        vaddr = key - args.base if key >= args.base else key
        function = owner(vaddr)
        if function is None:
            unmapped[source][0] += events
            unmapped[source][1] += written
            continue
        groups[(source, function)][0] += events
        groups[(source, function)][1] += written

    def table(source, order, count):
        keys = [key for (src, key) in groups if src == source]
        keys.sort(key=lambda key: groups[(source, key)][order], reverse=True)
        print(f'\n## {source}: {len(keys)} functions, {total_events[source]} events, '
              f'{total_bytes[source] / (1024 * 1024):.1f} MiB')
        print('| function | events | MiB | avg B | callers | kind | vector stores |')
        print('|---|---|---|---|---|---|---|')
        for key in keys[:count]:
            events, written = groups[(source, key)]
            kind, vector, _scalar = classifier.get(key)
            average = written / events if events else 0
            print(f'| 0x{key:x} | {events} | {written / (1024 * 1024):.2f} | {average:.0f} | '
                  f'{len(callers.get(key, ()))} | {kind} | {vector} |')

    for source in ('libc', 'file', 'dma', 'direct'):
        table(source, 1, args.top)
    for source in ('libc', 'direct'):
        table(source, 0, args.top)

    print('\n## Coverage')
    for source in ('libc', 'file', 'dma', 'direct'):
        copy = 0
        ranked_copy = []
        ranked_all = []
        for (src, key), (_events, written) in groups.items():
            if src != source:
                continue
            ranked_all.append(written)
            kind, _vector, _scalar = classifier.get(key)
            if kind in COPY_KINDS:
                copy += written
                ranked_copy.append(written)
        ranked_all.sort(reverse=True)
        ranked_copy.sort(reverse=True)
        top5 = sum(ranked_copy[:5])
        top5_all = sum(ranked_all[:5])
        total = total_bytes[source]
        percent = 100.0 * top5 / total if total else 0.0
        percent_all = 100.0 * top5_all / total if total else 0.0
        print(f'{source}: copy/fill {copy / (1024 * 1024):.1f} of '
              f'{total / (1024 * 1024):.1f} MiB, top-5 loop-like copy/fill {percent:.1f}%, '
              f'top-5 functions by bytes {percent_all:.1f}%')
    host_total = sum(written for _events, written in host.values())
    unmapped_total = sum(written for _events, written in unmapped.values())
    print(f'outside the function map: host {host_total / (1024 * 1024):.1f} MiB, '
          f'guest {unmapped_total / (1024 * 1024):.1f} MiB')
    for source, (events, written) in sorted(host.items()):
        print(f'host callers ({source}): {events} events, {written / (1024 * 1024):.1f} MiB')
    for source, (events, written) in sorted(unmapped.items()):
        print(f'unmapped guest ({source}): {events} events, {written / (1024 * 1024):.1f} MiB')


if __name__ == '__main__':
    main()
