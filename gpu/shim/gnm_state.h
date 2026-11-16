// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: draw state collected from the game's libGnm calls (BB_GNM_SHADOW), compared with the
// register state the command processor rebuilt from the submitted PM4. The hook side only copies
// the arguments of the busiest setters into a per-command-buffer block; the GPU thread compares
// that block with its own registers at each direct draw and reports the differences.
#pragma once

#include <cstdint>

namespace BbGnmShadow {

/// BB_GNM_SHADOW=1. False when off; every entry point below then returns immediately.
bool Enabled();

/// BB_GNM_READY_PROBE=1: the Ready-draw coverage probe. All libGnm command buffer methods are
/// observed and the packets each call writes are folded into the per-command-buffer state; only
/// draws BbGnmReady admitted are counted, per field group. Off by default and separate from
/// BB_GNM_SHADOW (which keeps its hand-written setters and all-draw comparison).
bool ReadyProbeEnabled();

/// Once, from PatchImage, before any game code runs (the image is still writable).
void Init(unsigned char* image, std::uint64_t size);

/// Whether the libGnm function at `offset` needs the observing hook for the shadow state.
bool WantsOffset(std::uint64_t offset);

/// Hook exit, game thread: `args` are rdi..r9 at the entry of the call, [before, after) is what
/// the call wrote into its command buffer. Copies the arguments into the buffer's shadow state;
/// a draw call also stores a state snapshot under the address of the draw packet it wrote.
void RecordCall(std::uint64_t offset, std::uint64_t cb, const std::uint64_t* args,
                std::uint64_t before, std::uint64_t after);

/// GPU thread, at a direct draw: finds the snapshot by the draw packet's guest address and reads
/// the command processor's register file (`Gcn::Regs::reg_array`). Counts matches per field.
/// `ready_admitted` marks a draw BbGnmReady admitted; the Ready probe then counts its field
/// coverage, other draws are ignored by the probe (the BB_GNM_SHADOW comparison is unchanged).
void CompareDraw(std::uint64_t packet, std::uint32_t op, const std::uint32_t* words,
                 const std::uint32_t* reg_array, bool ready_admitted = false);

/// GPU thread, when the command processor applies a register packet: remembers the packet address
/// so a mismatch can name the API function that last wrote the register (BB_GNM_OBSERVE).
void NoteRegisterPacket(std::uint32_t first_reg, std::uint32_t count, std::uint64_t packet);

/// Hook cost sample: TSC ticks of one sampled call (the hooks time one call in 16).
void NoteHookCost(std::uint64_t cycles);

/// Every 5 s from the census report thread; `tsc_hz` calibrates NoteHookCost. Exchanges the
/// interval counters, so a report covers the time since the previous one.
void Report(double tsc_hz);

#if defined(BB_GNM_STATE_TEST)
namespace Test {
/// A fresh shadow state for one test (no env, no image).
void Reset();
void SetEnabled(bool enabled);
/// The 16 SPI_SHADER_USER_DATA base values the game's setPointerInUserData reads.
std::uint64_t Compared();
std::uint64_t FullMatch();
std::uint64_t Mismatches(unsigned group);
} // namespace Test
#endif

} // namespace BbGnmShadow
