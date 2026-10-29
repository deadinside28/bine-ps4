# Bloodborne CPU static recompilation experiment

This directory contains an offline binary analyzer and a deliberately bounded
AOT proof for Linux x86-64 and AArch64. It does **not** build or launch the full
game on ARM. Existing `bbport` runs original game CPU code directly on x86-64.

From `bbport/`, with your plaintext CUSA03173 dump:

```bash
nix-shell recompiler/shell.nix --run 'bash recompiler/run.sh ../game_files/CUSA03173'
```

The pipeline extracts an ELF using the existing checked SELF reader, decodes
FDE/CIE unwind records, traverses instructions using Zydis, resolves discovered
import thunks, and stops after known fatal noreturn calls. Indirect jump successors
and exception landing pads remain unresolved. `cfg-issues.json` lists open issues.

The proof translates only straight-line integer leaves with no memory or calls
to LLVM SSA. It rejects unknown inputs and unsupported semantics, compiles the
same IR to both target ISAs, compares x86 AOT RAX results with original bytes,
and executes a freestanding ARM test corpus under QEMU. There is no runtime
instruction interpreter or JIT in the generated routines.

Outputs, including all game-derived code, stay under `out/recompiler/`.
The measured report is `out/recompiler/analysis.ru.md`; a checked snapshot is
[the CPU analysis](../docs/CPU_RECOMPILATION_ANALYSIS.ru.md).
Source game files, production runtime, renderer, launcher and saves are unchanged.

Dependencies: GCC, CMake, Ninja, Python 3, Zydis 4, LLVM 21, LLD, QEMU user-mode.
Override installed tools with `BB_LLVM_BIN`, `BB_LLD`, `BB_QEMU_AARCH64` and `CC`;
override the output directory with `BB_RECOMP_OUT`.
