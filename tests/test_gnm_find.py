#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The behaviour matcher must round-trip the reference image and report coverage correctly."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/re"))
import gnm_coverage  # noqa: E402
import gnm_find  # noqa: E402

_REF_ENV = os.environ.get("BINE_BB_REF_DIR", "")
REFERENCE = pathlib.Path(_REF_ENV) if _REF_ENV else None
NEEDED = ROOT / "tools/re/gnm_needed.txt"


class FindTest(unittest.TestCase):
    def test_immediate_bytes_keeps_64_bit_values(self):
        # A qword immediate crashed struct.pack("<I") before the behaviour search ran.
        self.assertEqual(gnm_find.immediate_bytes(0xffffffffffffffff),
                         b"\xff" * 8)
        self.assertEqual(gnm_find.immediate_bytes(0x20077fac),
                         bytes.fromhex("ac7f0720"))

    @unittest.skipUnless(REFERENCE is not None and (REFERENCE / "eboot.bin").exists(), "reference eboot not installed")
    def test_self_test_finds_every_needed_function(self):
        entries = gnm_find.needed_entries(NEEDED)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            report_path = pathlib.Path(tmp) / "report.json"
            rc = gnm_find.run("CUSA03173", "CUSA03173", NEEDED, None, report_path,
                              len(entries))
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn(f"{len(entries)}/{len(entries)} needed functions matched",
                          out.getvalue())
            # Every match must be the entry's own address and appear in the report: the
            # no-behaviour-key fallback used to be counted but left out of results.
            report = json.loads(report_path.read_text())
            self.assertEqual(len(report["results"]), len(entries))
            self.assertTrue(all(item["exact"] for item in report["results"]))


class CoverageTest(unittest.TestCase):
    def test_a_function_matched_once_is_unique(self):
        table = [dict(name="dcb.setViewport", sdk=0x2000071)]
        hits = [[0x1000]]
        found, unique, context, by_import, imported, missing, reasons = \
            gnm_coverage.needed_coverage(
                [(0x10, "dcb.setViewport")], table, {0: 0x1000}, hits, 0x2000071)
        self.assertEqual((found, unique, context, by_import, imported, missing),
                         (1, 1, 0, 0, [], []))
        self.assertEqual(sum(reasons.values()), 0)

    def test_ambiguous_match_is_counted_by_anchor(self):
        table = [dict(name="dcb.setViewport", sdk=0x2000071)]
        hits = [[0x1000, 0x2000]]
        found, unique, context, by_import, imported, missing, reasons = \
            gnm_coverage.needed_coverage(
                [(0x10, "dcb.setViewport")], table, {0: 0x1000}, hits, 0x2000071)
        self.assertEqual((found, unique, context), (1, 0, 1))
        self.assertEqual(sum(reasons.values()), 0)

    def test_draw_import_counts_as_covered(self):
        exports = {"HlTPoZ-oY7Y": "sceGnmDrawIndex"}
        found, unique, context, by_import, imported, missing, reasons = \
            gnm_coverage.needed_coverage(
                [(0x10, "dcb.drawIndex")], [], {}, [], 0x4080071, {"HlTPoZ-oY7Y"}, exports)
        self.assertEqual((found, by_import, imported, missing),
                         (0, 1, ["dcb.drawIndex"], []))
        self.assertEqual(sum(reasons.values()), 0)
        self.assertEqual(gnm_coverage.NEEDED_IMPORTS["dcb.drawIndex"], "sceGnmDrawIndex")

    def test_coverage_reason_covers_a_missing_function(self):
        coverage = {(0x4080071, "Texture.initAs2d"): "kCoveredAtUse"}
        found, unique, context, by_import, imported, missing, reasons = \
            gnm_coverage.needed_coverage(
                [(0x10, "Texture.initAs2d")], [], {}, [], 0x4080071, frozenset(), {},
                coverage)
        self.assertEqual((found, missing), (0, []))
        self.assertEqual(reasons, {"kCoveredInline": 0, "kCoveredAtUse": 1, "kNotNeeded": 0})


if __name__ == "__main__":
    unittest.main()
