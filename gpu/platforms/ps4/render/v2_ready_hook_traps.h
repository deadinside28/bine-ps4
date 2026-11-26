// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_TRAP_ON_HOOK: the table traps of a Ready draw are armed once per chunk on the
// intercepted dcb.setPointerInUserData, not on the admission scan for every draw. The hook runs
// on the game thread before the submission and therefore before the fold publishes the draw's
// admission; a write the game makes to the table after that point faults instead of landing
// unseen. =shadow arms both ways and compares the chunks the scan armed with the hook's; =1 drops
// the scan's per-draw arm and leaves the trap as the only owner.
#pragma once

#include "platform/ps4_core_api.h"

namespace Vulkan::V2ReadyHookTraps {

enum class Mode : u8 {
    Off = 0,
    Shadow = 1,
    On = 2,
};

/// BB_V2_READY_TRAP_ON_HOOK=off|shadow|1, read once.
[[nodiscard]] Mode GetMode() noexcept;

/// Whether the admission scan still arms the draw's chunks itself: true when the hook is off or
/// only shadowing; false in =1, where the hook owns every arm.
[[nodiscard]] bool ScanArms() noexcept;

/// Whether the scan compares its chunks with the hook's (shadow only).
[[nodiscard]] bool ScanCompares() noexcept;

/// The largest table/root read the Ready publications name, and whether any stage published.
void PublishedRange(u64& bytes, bool& known) noexcept;

/// Fold/pipeline thread, once per published Ready stage: the span its table roots and resource
/// table words can be read at, relative to the pointer the game wrote. Monotonic max.
void NotePublishedRange(u64 bytes) noexcept;

/// Game thread, at dcb.setPointerInUserData(pointer): arm every 64 KiB chunk the table at
/// `pointer` may be read from. Deduplicated by the chunk's epoch; off is one cached branch.
void ArmPointer(VAddr pointer) noexcept;

/// Submission thread, for one chunk the admission scan armed: shadow comparison (was it already
/// armed by the hook, in the same epoch, before this scan?) and timing.
void NoteScanArm(VAddr address, u64 size) noexcept;

void Report();

#if defined(BB_READY_HOOK_TRAPS_TEST)
namespace Test {
void Reset();
void SetMode(Mode mode);
} // namespace Test
#endif

} // namespace Vulkan::V2ReadyHookTraps
