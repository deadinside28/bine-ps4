#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compare AMD machine-readable ISA XML against bine's GCN v2 translator coverage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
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
_GCN_MNEMONIC_RE = re.compile(r"^(?:(?:S|V|DS|BUFFER|TBUFFER|IMAGE|FLAT)_[A-Z0-9_]+|EXP)$")
_COUNT_OP_RE = re.compile(r"^\s*(\d+)\s+([A-Za-z][A-Za-z0-9_]+)\s*$")
_OP_COUNT_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]+)\s*[,:\t ]+\s*(\d+)\s*$")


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
    # The v2 core (gpu/shader) is a separate repository after the split; the PS4 frontend's
    # coverage is still meaningful without its flow-control file.
    if not cpp_path.is_file():
        return set()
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
    """Extract instruction names that have an actual translation path in the v2 translator."""
    by_enc = parse_isa_table(repo_root / "gpu/gcn/isa_table.inc")
    decodable = set().union(*by_enc.values()) if by_enc else set()

    v2_core_root = repo_root / "gpu/shader/v2"
    v2_ps4_root = repo_root / "gpu/platforms/ps4/shader/v2"
    supported: set[str] = set()

    # Scalar ALU (SOP1/SOP2/SOPC/SOPK): explicit names + pattern-matched families.
    scalar_names = _extract_name_comparisons(v2_ps4_root / "ir/scalar.cpp")
    supported.update(scalar_names & decodable)
    for name in decodable:
        if name.startswith(("S_CMPK_", "S_CMP_")) or "SAVEEXEC" in name:
            supported.add(name)

    # Vector ALU (VOP1/VOP2/VOP3/VOPC): explicit names minus explicit fallback, plus V_CMP*.
    vector_names = _extract_name_comparisons(v2_ps4_root / "ir/vector.cpp")
    vector_names.discard("V_CVT_OFF_F32_I4")  # calls EmitFallback(inst, "cvt-off")
    supported.update(vector_names & decodable)
    for name in decodable:
        if _is_vopc_supported(name):
            supported.add(name)

    # Flow control (SOPP + indirect SOP1 jumps) from decode/gcn_cfg_adapter.cpp and ir/translate.cpp.
    cfg_names = _extract_name_comparisons(
        v2_ps4_root / "decode/gcn_cfg_adapter.cpp"
    ) | _extract_name_comparisons(v2_core_root / "cfg/build.cpp")
    for rejected in ("S_CBRANCH_I_FORK", "S_CBRANCH_G_FORK", "S_CBRANCH_JOIN"):
        cfg_names.discard(rejected)
    supported.update(cfg_names & decodable)

    translate_names = _extract_name_comparisons(v2_ps4_root / "ir/translate.cpp")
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


@dataclass(frozen=True)
class UsageStats:
    files_scanned: int
    total_instructions: int
    opcode_counts: dict[str, int]
    opcode_files: dict[str, int]


def _is_opcode_token(token: str, known_opcodes: set[str]) -> bool:
    upper = token.upper()
    return upper in known_opcodes or bool(_GCN_MNEMONIC_RE.match(upper))


def parse_usage_file(path: Path, known_opcodes: set[str]) -> dict[str, int]:
    """Parse opcode frequencies from a JSON histogram, count table, or disassembly file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    counts: dict[str, int] = {}

    if path.suffix.lower() == ".json":
        data = json.loads(text)
        raw = data.get("opcodes", data) if isinstance(data, dict) else {}
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(key, str) and isinstance(val, int) and val > 0:
                    name = key.strip().upper()
                    if _is_opcode_token(name, known_opcodes):
                        counts[name] = counts.get(name, 0) + val
        return counts

    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].split(";", 1)[0].split("#", 1)[0].strip()
        if not line:
            continue
        m_count_op = _COUNT_OP_RE.match(line)
        if m_count_op and _is_opcode_token(m_count_op.group(2), known_opcodes):
            name = m_count_op.group(2).upper()
            counts[name] = counts.get(name, 0) + int(m_count_op.group(1))
            continue
        m_op_count = _OP_COUNT_RE.match(line)
        if m_op_count and _is_opcode_token(m_op_count.group(1), known_opcodes):
            name = m_op_count.group(1).upper()
            counts[name] = counts.get(name, 0) + int(m_op_count.group(2))
            continue
        for tok in re.split(r"[\s,]+", line):
            tok_clean = tok.strip(":[]()")
            if tok_clean and _is_opcode_token(tok_clean, known_opcodes):
                name = tok_clean.upper()
                counts[name] = counts.get(name, 0) + 1
                break

    return counts


def collect_usage(usage_path: Path, known_opcodes: set[str]) -> UsageStats:
    """Collect opcode counts and per-file presence from a file or directory."""
    if usage_path.is_file():
        if usage_path.suffix.lower() == ".json":
            data = json.loads(usage_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict) and isinstance(data.get("opcodes"), dict):
                counts: dict[str, int] = {}
                files_map: dict[str, int] = {}
                raw_affected = data.get("programs_affected")
                for key, val in data["opcodes"].items():
                    if isinstance(key, str) and isinstance(val, int) and val > 0:
                        name = key.strip().upper()
                        if _is_opcode_token(name, known_opcodes):
                            counts[name] = counts.get(name, 0) + val
                            if isinstance(raw_affected, dict) and isinstance(raw_affected.get(key), int):
                                files_map[name] = raw_affected[key]
                            else:
                                files_map[name] = 1
                files_scanned = data["programs"] if isinstance(data.get("programs"), int) else 1
                return UsageStats(
                    files_scanned=files_scanned,
                    total_instructions=sum(counts.values()),
                    opcode_counts=counts,
                    opcode_files=files_map,
                )
        files = [usage_path]
    elif usage_path.is_dir():
        files = sorted(p for p in usage_path.rglob("*") if p.is_file())
    else:
        raise FileNotFoundError(f"Usage path does not exist: {usage_path}")

    opcode_counts: dict[str, int] = {}
    opcode_files: dict[str, int] = {}
    total_instructions = 0

    for file_path in files:
        file_counts = parse_usage_file(file_path, known_opcodes)
        for name, count in file_counts.items():
            opcode_counts[name] = opcode_counts.get(name, 0) + count
            opcode_files[name] = opcode_files.get(name, 0) + 1
            total_instructions += count

    return UsageStats(
        files_scanned=len(files),
        total_instructions=total_instructions,
        opcode_counts=opcode_counts,
        opcode_files=opcode_files,
    )


def format_usage_report(
    usage: UsageStats,
    supported_names: set[str],
    label: str,
) -> str:
    """Format a markdown report of used vs unsupported instructions."""
    unsupported = sorted(
        ((name, count) for name, count in usage.opcode_counts.items() if name not in supported_names),
        key=lambda item: (-item[1], item[0]),
    )
    supported_used = [
        (name, count) for name, count in usage.opcode_counts.items() if name in supported_names
    ]
    unsupported_insts = sum(count for _, count in unsupported)
    total_unique = len(usage.opcode_counts)
    sup_unique = len(supported_used)
    unsup_unique = len(unsupported)
    inst_cov_pct = (
        ((usage.total_instructions - unsupported_insts) * 100.0 / usage.total_instructions)
        if usage.total_instructions
        else 100.0
    )

    lines: list[str] = [
        f"# GCN v2 ISA Usage Report (`{label}`)",
        "",
        f"- Files scanned: **{usage.files_scanned}**",
        f"- Total instructions: **{usage.total_instructions}**",
        f"- Unique opcodes used: **{total_unique}** "
        f"(supported: **{sup_unique}**, unsupported: **{unsup_unique}**)",
        f"- Instruction-weighted coverage: **{inst_cov_pct:.2f}%** "
        f"({usage.total_instructions - unsupported_insts} / {usage.total_instructions})",
        "",
        "## Unsupported Instructions Used",
        "",
    ]

    if not unsupported:
        lines.append("- _None (100% of used instructions are supported)_")
    else:
        lines.extend(
            [
                "| Opcode | Count | Files Affected | Share |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, count in unsupported:
            files_cnt = usage.opcode_files.get(name, 0)
            share = (count * 100.0 / usage.total_instructions) if usage.total_instructions else 0.0
            lines.append(f"| `{name}` | {count} | {files_cnt} | {share:.3f}% |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a markdown ISA coverage report for bine's GCN v2 translator."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=None,
        help="Path to AMD machine-readable ISA XML file.",
    )
    parser.add_argument(
        "--usage",
        type=Path,
        default=None,
        help="Path to a shader disassembly/usage file or directory.",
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

    if args.xml is None and args.usage is None:
        parser.error("at least one of --xml or --usage is required")

    supported = extract_v2_supported(args.repo)
    outputs: list[str] = []

    if args.xml is not None:
        xml_by_enc = parse_amd_isa_xml(args.xml)
        coverages = compute_coverage(xml_by_enc, supported)
        outputs.append(
            format_markdown_report(
                coverages,
                args.xml.name,
                include_missing_lists=not args.summary_only,
            )
        )

    if args.usage is not None:
        by_enc = parse_isa_table(args.repo / "gpu/gcn/isa_table.inc")
        known_opcodes = set().union(*by_enc.values()) if by_enc else set()
        if args.xml is not None:
            for names in xml_by_enc.values():
                known_opcodes.update(names)
        usage = collect_usage(args.usage, known_opcodes)
        outputs.append(format_usage_report(usage, supported, args.usage.name))

    sys.stdout.write("\n".join(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
