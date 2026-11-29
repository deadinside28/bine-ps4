// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Native arm64: the guest's code runs in bbcpu, which executes F16C (VCVTPH2PS, VCVTPS2PH) and
// SSE4a (EXTRQ, INSERTQ) itself, so the host-CPU emulators (f16c_emulation.cpp,
// sse4a_emulation.cpp: trampolines and SIGILL handling for x86 CPUs without them) have nothing to do.
#include "platform/f16c_emulation.h"
#include "platform/sse4a_emulation.h"

namespace Platform {
bool F16cSupported() { return true; }
bool EmulateF16cInstruction(const std::uint8_t*, std::size_t, std::uintptr_t, F16cRegisters*) { return false; }
F16cPatchResult PatchF16cSites(std::uint8_t*, std::uint64_t) { return {}; }
void ReportF16cStats() {}
bool Sse4aSupported() { return true; }
bool HandleSse4aIllegalInstruction(void*) { return false; }
void InstallSse4aSites(std::uint8_t*, std::uint64_t) {}
void PatchSse4aSites(std::uint8_t*, std::uint64_t) {}
void ReportSse4aStats() {}
} // namespace Platform
