// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: how the GPU side reaches the game's memory. The GPU uses the game's direct
// memory where it is (its chunks are exported to or imported by Vulkan) and keeps what it reads
// often in VRAM copies; writers announce their writes (no page protection). A driver that cannot
// do this stops the game with the reason (GuestMemoryUnusable).
#pragma once

#include "common/types.h"

namespace VideoCore {

/// The driver cannot give the game's memory to the GPU in place: the game stops with `why`.
[[noreturn]] void GuestMemoryUnusable(const char* bine_why);
/// BB_WRITE_VERIFY=1 (diagnostics): watched pages are protected as well, so writes nothing
/// announced show up as write faults.
bool WriteVerify();
/// BB_CONSTANTS_IN_PLACE=1: small read-only buffers (constants) are read where the game wrote
/// them, when the draw executes, instead of being copied when the draw is decoded or recorded.
/// Experiment bit 1 of BB_TOGGLE_FILE inverts it (A/B while the game runs).
bool ConstantsInPlace();
/// Unified memory (integrated GPUs, the Steam Deck): small read-only buffers the recording thread
/// binds are read where they are in the game's memory instead of copied into the stream buffer
/// at every draw (the GPU shares that memory; a copy there only cost the CPU and moved the
/// binding every frame). Discrete GPUs keep the copy (a read in place crosses PCIe).
/// BB_SMALL_READS_IN_PLACE=1/0 forces it on/off.
bool SmallReadsInPlace(bool bine_integratedGpu);

} // namespace VideoCore
