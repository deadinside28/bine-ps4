# gcn tables: sources, licences, regeneration

`tools/gen_gcn_tables.py` generates `gpu/gcn/regs_gfx7.inc`,
`gpu/gcn/regs_gfx7_check.h`, the field blocks of `gpu/gcn/regs_*.h`, and
`gpu/gcn/isa_table.inc`.  The generated files are checked in; the build does not
need the source databases.

## Register database

* `src/amd/registers/gfx7.json` from Mesa, MIT.  Downloaded from
  <https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/amd/registers/gfx7.json>
  (SHA-256 `22fdc2fa9ceb139b6c9ecdff4ed5e90d2b42f7c700ab4d18f3d742996b506af8`).
  Mesa's `regdb.py` carries `SPDX-License-Identifier: MIT`; the JSON is one of
  the register description files that tool consumes.
* The file describes byte offsets (`map.at`, context registers at `0x28000` =
  word `0xA000`), every field's inclusive bit range and the enums.  The
  generator uses those bits and offsets directly.

## ISA database

The opcode numbers come from Mesa ACO's GFX7 column, which is AMD's
machine-readable description for exactly this generation:

* `src/amd/compiler/aco_opcodes.py` from Mesa `mesa-25.1.5` (2025-07-02),
  MIT, Copyright (c) 2018 Valve Corporation
  (SHA-256 `27278b88f096658321a2631e873aed9b28b8355e9db04b87798f483194765b49`,
  <https://gitlab.freedesktop.org/mesa/mesa/-/raw/mesa-25.1.5/src/amd/compiler/aco_opcodes.py>).
  The generator loads ACO's `instructions` table and reads `instr.op.gfx7`;
  `SMEM` is the hardware `SMRD` encoding.

Bine keeps its historical GCN3 mnemonic spellings and formats: `V_CMP_T_*` /
`V_CMP_NE_*` are ACO's `v_cmp_tru_*` / `v_cmp_lg_*`, and a VOP3 form of a
VOP1/VOP2 opcode has no `_e64` suffix (ACO's spelling).  The generator tries
the bine name, the aliases, the `_e64`/`_e32` forms and an explicit
`ACO_ALIASES` map (e.g. bine's `V_ADD_I32` is ACO's `v_add_co_u32`).  A name
hit with a different number is an error; there is no fallback to an unrelated
opcode that happens to use the same number.

ACO only defines GFX7 numbers for instructions that exist on GFX7.  VI/PS4
extensions and later-generation encodings keep their previous compatibility
number and are marked `not a GFX7 opcode` / `not in Mesa ACO` in the table;
their numbers are not ACO GFX7 numbers.  For the current table the generator
reports: 929 opcodes (771 by ACO name, 9 explicit aliases with an `// ACO:`
note, 63 not GFX7, 86 absent) and 342 forms (239 by ACO, 103 kept).  All 929
opcode numbers and all 342 form numbers are identical to the previous
LLVM-derived table; only the comments and the source header changed.
`tests/test_gcn_table.py` freezes the complete sorted 1271-line content
(929 opcodes + 342 forms) by SHA-256, so a later regeneration cannot silently
move a number or change a format; comments and line order are not part of it.

## Regeneration

```fish
set PY (nix-shell -p python3 --run 'command -v python3')
$PY tools/gen_gcn_tables.py --mesa /tmp/opencode/mesa-src/src/amd/registers/gfx7.json \
    --aco /tmp/opencode/mesa-src/src/amd/compiler/aco_opcodes.py \
    --write --isa
$PY tools/gen_gcn_tables.py --check-old
```

`--check-old` validates the checked-in `gpu/gcn/regs_gfx7.inc` macros and the
`gpu/gcn/regs_*.h` headers against `SPECS` and the Mesa database directly (the
compatibility contract: field positions may not move; trailing bitfield
allocation padding may grow).  `regs_gfx7_check.h` adds `static_assert`s for
block sizes and register word offsets.  There is no pre-generation copy of the
headers: `regs_gfx7.inc` is the single source of the field layouts, and the
headers must use its `GCN_FIELDS_*` macros.
