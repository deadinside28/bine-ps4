#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The generated GCN ISA table must keep the pre-ACO compatibility numbers and formats.

The generator verifies each opcode against Mesa ACO at generation time; this test freezes the
previous (LLVM-derived) table's complete content, so a later regeneration cannot silently move a
number or change a format. Comments and line order are not part of the contract.
"""
import hashlib
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLE = ROOT / "gpu" / "gcn" / "isa_table.inc"

# Sorted GCN_OP/GCN_FORM lines of the previous table (929 opcodes + 342 forms).
# 2026-11-02: BUFFER_WBINVL1/WBINVL1_SC take no operands (0 sources, 0 destinations, Any), as
# upstream shadPS4 6752d8b1 found; the old format's Undefined types failed ApplyFormat's assert.
LEGACY_SHA256 = "2e535043cc82a43ca02ae3b2d75cd82717233be2b372b5fbb8e4b7450afbb816"
OPCODES = 929
FORMS = 342


def canonical_lines():
    lines = []
    for raw in TABLE.read_text(encoding="utf-8").splitlines():
        line = raw.split("//", 1)[0].strip()
        if line.startswith(("GCN_OP(", "GCN_FORM(")):
            lines.append(line)
    return lines


class GcnIsaTableTest(unittest.TestCase):
    def test_numbers_and_formats_match_legacy(self):
        lines = canonical_lines()
        self.assertEqual(sum(line.startswith("GCN_OP(") for line in lines), OPCODES)
        self.assertEqual(sum(line.startswith("GCN_FORM(") for line in lines), FORMS)
        digest = hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()
        self.assertEqual(digest, LEGACY_SHA256)


if __name__ == "__main__":
    unittest.main()
