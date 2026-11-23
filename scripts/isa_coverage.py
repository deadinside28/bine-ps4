#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compare AMD machine-readable ISA XML against bine's GCN v2 translator coverage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


ENCODINGS: tuple[str, ...] = (
    "SOP1",
    "SOP2",
    "SOPC",
    "SOPK",
    "SOPP",
    "SMRD",
    "VOP1",
    "VOP2",
    "VOP3",
    "VOPC",
    "VINTRP",
    "DS",
    "MUBUF",
    "MTBUF",
    "MIMG",
    "EXP",
    "FLAT",
)

XML_ENCODING_MAP: dict[str, str] = {
    "ENC_SOP1": "SOP1",
    "ENC_SOP2": "SOP2",
    "ENC_SOPC": "SOPC",
    "ENC_SOPK": "SOPK",
    "ENC_SOPP": "SOPP",
    "ENC_SMEM": "SMRD",
    "ENC_SMRD": "SMRD",
    "ENC_VOP1": "VOP1",
    "ENC_VOP2": "VOP2",
    "ENC_VOP3": "VOP3",
    "ENC_VOPC": "VOPC",
    "ENC_VINTRP": "VINTRP",
    "ENC_DS": "DS",
    "ENC_MUBUF": "MUBUF",
    "ENC_MTBUF": "MTBUF",
    "ENC_MIMG": "MIMG",
    "ENC_EXP": "EXP",
    "ENC_FLAT": "FLAT",
}

_GCN_OP_RE = re.compile(r"^\s*GCN_OP\(\s*(\w+)\s*,\s*\d+\s*,\s*(\w+)\s*,")
_NAME_CMP_RE = re.compile(
    r'(?:\bname|std::string_view\s*\(\s*inst\.name\s*\))\s*(?:==|!=)\s*"([A-Z0-9_]+)"'
)


@dataclass(frozen=True)
class EncodingCoverage:
    encoding: str
    total: int
    supported: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def unsupported_count(self) -> int:
        return len(self.missing)

    @property
    def coverage_pct(self) -> float:
        if self.total == 0:
            return 0.0
        return (len(self.supported) * 100.0) / self.total


def parse_isa_table(table_path: Path) -> dict[str, set[str]]:
    """Parse gpu/gcn/isa_table.inc into {encoding: {opcode_names}}."""
    by_encoding: dict[str, set[str]] = {}
    with table_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            match = _GCN_OP_RE.match(line)
            if match:
                enc, name = match.group(1), match.group(2)
                by_encoding.setdefault(enc, set()).add(name)
    return by_encoding


def _extract_name_comparisons(cpp_path: Path) -> set[str]:
    text = cpp_path.read_text(encoding="utf-8")
    return set(_NAME_CMP_RE.findall(text))


def _is_vopc_supported(name: str) -> bool:
    if not name.startswith("V_CMP"):
        return False
    if "_F16" in name:
        return False
    if "_CLASS_F32" in name or "_CLASS_F64" in name:
        return True
    return any(
        suffix in name
        for suffix in ("_F32", "_F64", "_I32", "_U32", "_I64", "_U64")
    )


def extract_v2_supported(repo_root: Path) -> set[str]:
    """Extract instruction names that have an actual translation path in gpu/shader/v2."""
    by_enc = parse_isa_table(repo_root / "gpu/gcn/isa_table.inc")
    decodable = set().union(*by_enc.values()) if by_enc else set()

    v2_root = repo_root / "gpu/shader/v2"
    supported: set[str] = set()

    # Scalar ALU (SOP1/SOP2/SOPC/SOPK): explicit names + pattern-matched families.
    scalar_names = _extract_name_comparisons(v2_root / "ir/scalar.cpp")
    supported.update(scalar_names & decodable)
    for name in decodable:
        if name.startswith(("S_CMPK_", "S_CMP_")) or "SAVEEXEC" in name:
            supported.add(name)

    # Vector ALU (VOP1/VOP2/VOP3/VOPC): explicit names minus explicit fallback, plus V_CMP*.
    vector_names = _extract_name_comparisons(v2_root / "ir/vector.cpp")
    vector_names.discard("V_CVT_OFF_F32_I4")  # calls EmitFallback(inst, "cvt-off")
    supported.update(vector_names & decodable)
    for name in decodable:
        if _is_vopc_supported(name):
            supported.add(name)

    # Flow control (SOPP + indirect SOP1 jumps) from cfg/build.cpp and ir/translate.cpp.
    cfg_names = _extract_name_comparisons(v2_root / "cfg/build.cpp")
    for rejected in ("S_CBRANCH_I_FORK", "S_CBRANCH_G_FORK", "S_CBRANCH_JOIN"):
        cfg_names.discard(rejected)
    supported.update(cfg_names & decodable)

    translate_names = _extract_name_comparisons(v2_root / "ir/translate.cpp")
    supported.update((translate_names & {"S_BARRIER", "S_SENDMSG"}) & decodable)

    # Scalar memory (SMRD): S_DCACHE_INV, S_MEMTIME, S_LOAD_*, S_BUFFER_LOAD_*.
    for name in by_enc.get("SMRD", set()):
        if name in {"S_DCACHE_INV", "S_MEMTIME"} or name.startswith(
            ("S_LOAD_", "S_BUFFER_LOAD_")
        ):
            supported.add(name)

    # Vector buffer memory (MUBUF/MTBUF): loads, stores, atomics, and cache invalidates.
    for enc in ("MUBUF", "MTBUF"):
        for name in by_enc.get(enc, set()):
            if (
                "_LOAD" in name
                or "_STORE" in name
                or "_ATOMIC" in name
                or name in {"BUFFER_WBINVL1", "BUFFER_WBINVL1_SC"}
            ):
                supported.add(name)

    # Image memory (MIMG).
    mimg_prefixes = (
        "IMAGE_GATHER",
        "IMAGE_SAMPLE",
        "IMAGE_LOAD",
        "IMAGE_STORE",
        "IMAGE_ATOMIC",
        "IMAGE_GET_RESINFO",
        "IMAGE_GET_LOD",
    )
    for name in by_enc.get("MIMG", set()):
        if name.startswith(mimg_prefixes):
            supported.add(name)

    # Data share (DS): all decoded DS_* except DS_GWS_* and *_SRC2_*.
    for name in by_enc.get("DS", set()):
        if not name.startswith("DS_GWS_") and "SRC2" not in name:
            supported.add(name)

    # Vector interpolation (VINTRP) and Export (EXP).
    supported.update(by_enc.get("VINTRP", set()))
    supported.update(by_enc.get("EXP", set()))

    return supported


def parse_amd_isa_xml(xml_path: Path) -> dict[str, list[str]]:
    """Parse AMD machine-readable ISA XML into {encoding: [sorted_instruction_names]}."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    by_enc: dict[str, set[str]] = {enc: set() for enc in ENCODINGS}

    for inst in root.findall(".//Instructions/Instruction"):
        name = inst.findtext("InstructionName")
        if not name:
            continue
        name = name.strip()
        for enc_elem in inst.findall("./InstructionEncodings/InstructionEncoding"):
            raw_enc = enc_elem.findtext("EncodingName")
            if not raw_enc:
                continue
            mapped = XML_ENCODING_MAP.get(raw_enc.strip())
            if mapped is not None:
                by_enc[mapped].add(name)

    return {enc: sorted(names) for enc, names in by_enc.items()}


def compute_coverage(
    xml_by_enc: dict[str, list[str]], supported_names: set[str]
) -> list[EncodingCoverage]:
    """Compute per-encoding coverage against supported instruction names."""
    results: list[EncodingCoverage] = []
    for enc in ENCODINGS:
        names = xml_by_enc.get(enc, [])
        sup = tuple(n for n in names if n in supported_names)
        mis = tuple(n for n in names if n not in supported_names)
        results.append(
            EncodingCoverage(
                encoding=enc,
                total=len(names),
                supported=sup,
                missing=mis,
            )
        )
    return results


def format_markdown_report(
    coverages: list[EncodingCoverage],
    xml_label: str,
    *,
    include_missing_lists: bool = True,
) -> str:
    """Format a markdown coverage report by encoding."""
    lines: list[str] = [
        f"# GCN v2 ISA Coverage Report (`{xml_label}`)",
        "",
        "| Encoding | Total | Supported | Unsupported | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    total_all = 0
    sup_all = 0
    unsup_all = 0
    for cov in coverages:
        total_all += cov.total
        sup_all += len(cov.supported)
        unsup_all += cov.unsupported_count
        lines.append(
            f"| {cov.encoding} | {cov.total} | {len(cov.supported)} | "
            f"{cov.unsupported_count} | {cov.coverage_pct:.1f}% |"
        )
    pct_all = (sup_all * 100.0 / total_all) if total_all else 0.0
    lines.append(
        f"| **Total** | **{total_all}** | **{sup_all}** | **{unsup_all}** | **{pct_all:.1f}%** |"
    )

    if include_missing_lists:
        lines.append("")
        lines.append("## Missing Instructions by Encoding")
        for cov in coverages:
            lines.append("")
            lines.append(
                f"### {cov.encoding} ({cov.unsupported_count} unsupported / {cov.total} total)"
            )
            if not cov.missing:
                lines.append("- _None (100% covered)_")
            else:
                lines.append(", ".join(f"`{name}`" for name in cov.missing))

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a markdown ISA coverage report for bine's GCN v2 translator."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        required=True,
        help="Path to AMD machine-readable ISA XML file.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to bine repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only print the summary table without per-encoding missing lists.",
    )
    args = parser.parse_args(argv)

    xml_by_enc = parse_amd_isa_xml(args.xml)
    supported = extract_v2_supported(args.repo)
    coverages = compute_coverage(xml_by_enc, supported)
    sys.stdout.write(
        format_markdown_report(
            coverages,
            args.xml.name,
            include_missing_lists=not args.summary_only,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
