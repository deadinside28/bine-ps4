// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the PS4's CPU (AMD Jaguar) has SSE4a, Intel CPUs do not. The game's own code uses
// EXTRQ/INSERTQ/MOVNTSD/MOVNTSS directly (inFAMOUS: 96 EXTRQ sites in eboot), so on a CPU without
// SSE4a each site is replaced at load by a jump to a trampoline that emulates it and runs the
// following whole instructions: the same bit field operations on the low quadword, with the
// destination's upper quadword cleared as AMD's implementations do. Sites whose next instructions
// cannot be copied (RIP-relative addressing, another SSE4a) stay native and are emulated by the
// SIGILL handler: Zydis decodes the faulting instruction, RIP moves past it, no red zone. These are
// legacy SSE instructions: like the faulting instruction they leave the upper 128 bits of the
// destination YMM alone (only VEX-encoded instructions clear them), and writing the 16 bytes of the
// context's XMM does exactly that.
//
// BB_FORCE_SSE4A_EMU=1 does the same on a CPU that has SSE4a (all sites become trampolines,
// unhookable ones UD2) so a run can be compared against the native instructions.
#pragma once

#include <cstdint>

namespace Platform {

/// True when CPUID 80000001h ECX bit 6 (SSE4a) is set.
bool Sse4aSupported();

/// Handles SIGILL: when RIP is an SSE4a instruction (or a site PatchSse4aSites() patched), emulates
/// it and advances RIP. False for every other illegal instruction.
bool HandleSse4aIllegalInstruction(void* context);

/// On a CPU without SSE4a (or with BB_FORCE_SSE4A_EMU=1): replaces each EXTRQ/INSERTQ in
/// [code, code + size) with a jump to a trampoline that emulates it and runs the following whole
/// instructions; sites that cannot be hooked stay native and fall back to the SIGILL handler.
void InstallSse4aSites(std::uint8_t* code, std::uint64_t size);

/// With BB_FORCE_SSE4A_EMU=1: records and replaces the SSE4a instructions that InstallSse4aSites()
/// could not hook with UD2 and NOP padding (the SIGILL fallback). The image's final page protection
/// is set after this.
void PatchSse4aSites(std::uint8_t* code, std::uint64_t size);

/// Execution counts of the handler (stderr): the total, then the busiest sites.
void ReportSse4aStats();

} // namespace Platform
