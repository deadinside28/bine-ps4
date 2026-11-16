// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_TRAP_TABLES: the 64 KiB chunks that hold the SRT words of a Ready draw are the
// game's own resource-cache memory: the CP scan sees the words' pointers through intercepted
// libGnm calls, but the game writes their contents itself (its job system, libc copies). No
// owner trapped that memory, so a write between the CP scan and the GPU's read of the table was
// invisible and ChunksAllTrapped refused the draw (cp_rej untrap). This owner traps the whole
// chunk for writes (WriteTraps::Table); a write fault, or an announced libc copy that lands on
// it, first waits for the queued Ready draws that read anything in the chunk (v2_ready_reads.cpp)
// and then lifts the reason (the runtime bumps the chunk's epoch on the lift). The next CP scan
// arms the chunks the new draws name again.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace Vulkan {

class Rasterizer;

namespace V2ReadyTableTraps {

/// BB_V2_READY_TRAP_TABLES (latched; default off).
[[nodiscard]] bool Enabled();

/// Traps every whole 64 KiB chunk that [address, address + size) touches and the game may write.
/// Idempotent, no mprotect where the reason is already there; chunks that are not mapped whole or
/// not writable are skipped (a draw over them stays untrapped).
void Arm(VAddr address, u64 size);

/// A write fault at `address` (the fault precedes the store): lifts its chunk for the CPU. Waits
/// for the Ready draws that read the chunk first unless the fault is on a GPU-side thread (their
/// own ordered writes waited already). False when the page does not hold the Table reason.
bool OnFault(Rasterizer& rasterizer, VAddr address);

/// A libc copy announced before it lands (Rasterizer::OnCpuWrite): a write the port hears of
/// needs no fault; it takes the same wait and lift for every Table chunk of [address, size).
void BeforeAnnouncedWrite(Rasterizer& rasterizer, VAddr address, u64 size);

struct Summary {
    u64 armed = 0;          ///< chunks whose arm changed a page's protection
    u64 already = 0;        ///< arm calls over a chunk that was trapped already
    u64 skipped = 0;        ///< not a whole writable mapping (left untrapped)
    u64 faults = 0;         ///< write faults handled for the Table reason
    u64 announced = 0;      ///< libc copies that lifted a chunk before their store
    u64 lifts = 0;          ///< chunks lifted (fault or announced)
    u64 waits = 0;          ///< waits on this owner's paths (guest writes: producer + GPU)
    u64 wait_skips = 0;     ///< writes on GPU-side/helper threads: no wait (their own ordering)
    u64 wait_cycles = 0;
    u64 lift_cycles = 0;
    u64 arm_cycles = 0;
};

Summary GetSummary();
void Report();

} // namespace V2ReadyTableTraps
} // namespace Vulkan
