# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import isa_coverage  # noqa: E402


FIXTURE = ROOT / "tests/fixtures/amd_isa_sample.xml"
USAGE_FIXTURE = ROOT / "tests/fixtures/isa_usage_sample.txt"


class IsaCoverageTest(unittest.TestCase):
    def test_parse_fixture_xml(self) -> None:
        by_enc = isa_coverage.parse_amd_isa_xml(FIXTURE)
        self.assertEqual(by_enc["SOP1"], ["S_MOV_B32"])
        self.assertEqual(by_enc["SOPK"], ["S_CBRANCH_I_FORK", "S_MOVK_I32"])
        self.assertEqual(by_enc["SMRD"], ["S_LOAD_DWORD", "S_STORE_DWORD"])
        self.assertEqual(by_enc["VOP3"], ["V_ADD_F32", "V_CMP_LT_F32"])
        self.assertEqual(by_enc["FLAT"], ["FLAT_LOAD_DWORD"])

    def test_extract_v2_supported_distinguishes_decode_only(self) -> None:
        supported = isa_coverage.extract_v2_supported(ROOT)
        for name in (
            "S_MOV_B32",
            "S_ADD_U32",
            "S_BARRIER",
            "S_SENDMSG",
            "S_LOAD_DWORD",
            "V_ADD_F32",
            "V_CMP_LT_F32",
            "DS_READ_B32",
            "BUFFER_LOAD_DWORD",
            "TBUFFER_LOAD_FORMAT_X",
            "IMAGE_SAMPLE",
            "V_INTERP_P1_F32",
            "EXP",
        ):
            self.assertIn(name, supported)

        for unsupported in (
            "V_CVT_OFF_F32_I4",
            "V_CMP_LT_F16",
            "DS_GWS_INIT",
            "DS_ADD_SRC2_U32",
            "S_CBRANCH_I_FORK",
            "S_CBRANCH_G_FORK",
            "S_CBRANCH_JOIN",
            "S_STORE_DWORD",
            "FLAT_LOAD_DWORD",
        ):
            self.assertNotIn(unsupported, supported)

    def test_compute_coverage_and_markdown_report(self) -> None:
        by_enc = isa_coverage.parse_amd_isa_xml(FIXTURE)
        supported = isa_coverage.extract_v2_supported(ROOT)
        coverages = {c.encoding: c for c in isa_coverage.compute_coverage(by_enc, supported)}

        self.assertEqual(coverages["SOPK"].total, 2)
        self.assertEqual(coverages["SOPK"].supported, ("S_MOVK_I32",))
        self.assertEqual(coverages["SOPK"].missing, ("S_CBRANCH_I_FORK",))

        self.assertEqual(coverages["VOP1"].total, 2)
        self.assertEqual(coverages["VOP1"].supported, ("V_MOV_B32",))
        self.assertEqual(coverages["VOP1"].missing, ("V_CVT_OFF_F32_I4",))

        self.assertEqual(coverages["VOPC"].total, 2)
        self.assertEqual(coverages["VOPC"].supported, ("V_CMP_LT_F32",))
        self.assertEqual(coverages["VOPC"].missing, ("V_CMP_LT_F16",))

        self.assertEqual(coverages["FLAT"].total, 1)
        self.assertEqual(coverages["FLAT"].supported, ())
        self.assertEqual(coverages["FLAT"].missing, ("FLAT_LOAD_DWORD",))

        report = isa_coverage.format_markdown_report(list(coverages.values()), FIXTURE.name)
        self.assertIn("| Encoding | Total | Supported | Unsupported | Coverage |", report)
        self.assertIn("| **Total** | **24** | **18** | **6** | **75.0%** |", report)
        self.assertIn("`V_CVT_OFF_F32_I4`", report)
        self.assertIn("`FLAT_LOAD_DWORD`", report)

    def test_cli_runs_on_fixture(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/isa_coverage.py"), "--xml", str(FIXTURE)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("# GCN v2 ISA Coverage Report (`amd_isa_sample.xml`)", proc.stdout)
        self.assertIn("| EXP | 1 | 1 | 0 | 100.0% |", proc.stdout)

    def test_usage_on_fixture(self) -> None:
        by_enc = isa_coverage.parse_isa_table(ROOT / "gpu/gcn/isa_table.inc")
        known = set().union(*by_enc.values())
        supported = isa_coverage.extract_v2_supported(ROOT)
        usage = isa_coverage.collect_usage(USAGE_FIXTURE, known)
        self.assertEqual(usage.files_scanned, 1)
        self.assertEqual(usage.total_instructions, 7)
        self.assertEqual(usage.opcode_counts["V_CVT_OFF_F32_I4"], 1)
        self.assertEqual(usage.opcode_counts["FLAT_LOAD_DWORD"], 1)
        report = isa_coverage.format_usage_report(usage, supported, USAGE_FIXTURE.name)
        self.assertIn("Total instructions: **7**", report)
        self.assertIn("| `FLAT_LOAD_DWORD` | 1 | 1 |", report)
        self.assertIn("| `V_CVT_OFF_F32_I4` | 1 | 1 |", report)
        self.assertNotIn("| `V_ADD_F32`", report)

    def test_cli_usage_on_fixture(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/isa_coverage.py"),
                "--usage",
                str(USAGE_FIXTURE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("# GCN v2 ISA Usage Report (`isa_usage_sample.txt`)", proc.stdout)
        self.assertIn("`V_CVT_OFF_F32_I4`", proc.stdout)


if __name__ == "__main__":
    unittest.main()
