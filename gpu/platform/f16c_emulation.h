// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the PS4's CPU (AMD Jaguar) has F16C; Intel CPUs before Haswell and AMD CPUs before
// Bulldozer do not. A game's own code may use VCVTPH2PS/VCVTPS2PH directly (inFAMOUS: 13 sites in
// eboot), so on a CPU without F16C each site is replaced at load by a jump to a trampoline that
// emulates it and runs the following whole instructions. The conversions follow the hardware's
// rounding (immediate imm8[2:0], or MXCSR.RC when it is 4), NaN quieting, overflow to infinity or
// the largest finite value depending on the rounding mode, and VEX's zeroing of the destination's
// upper bits. The guest's MXCSR exception flags are not raised by the emulation. Sites whose
// following instructions cannot be copied stay native and are counted as unhookable: the loader
// stops before the game runs when the CPU cannot execute them.
//
// BB_FORCE_F16C_EMU=1 does the same on a CPU that has F16C, so a run can be compared against the
// native instructions.
#pragma once

#include <cstddef>
#include <cstdint>

namespace Platform {

/// True when CPUID 01h ECX bit 29 (F16C) is set.
bool F16cSupported();

/// The guest's register file as the emulator sees it: the sixteen 256-bit YMM registers (the low
/// 128 bits are the XMM registers), the general registers and MXCSR. Only the registers an F16C
/// instruction names are changed.
struct F16cRegisters {
    std::uint64_t gpr[16]; // RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8..R15
    std::uint8_t ymm[16][32];
    std::uint32_t mxcsr;
};

/// Decodes one instruction at [code, code + size) at guest address `rip` and, when it is a
/// supported VCVTPH2PS/VCVTPS2PH, applies it to `registers`. False: not an F16C instruction, an
/// unsupported operand form, or an unreadable memory operand (FS/GS).
bool EmulateF16cInstruction(const std::uint8_t* code, std::size_t size, std::uintptr_t rip,
                            F16cRegisters* registers);

struct F16cPatchResult {
    std::uint64_t sites = 0;      // F16C instructions found in the code
    std::uint64_t installed = 0;  // sites replaced by a trampoline
    std::uint64_t unhookable = 0; // sites that stayed native
};

/// On a CPU without F16C (or with BB_FORCE_F16C_EMU=1): scans [code, code + size), replaces each
/// VCVTPH2PS/VCVTPS2PH by a trampoline and runs the following whole instructions. On a CPU with
/// F16C and without the switch it only counts the sites. `installed` is zero then.
F16cPatchResult PatchF16cSites(std::uint8_t* code, std::uint64_t size);

/// Execution counts of the installed trampolines and their sites (stderr).
void ReportF16cStats();

} // namespace Platform
