// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the pass pool (docs/PASS_POOL.ru.md), first slice: where the draw stream splits into
// passes. A pass is a run of draws with the same render targets, cut by the targets' registers
// alone, so the cut is the same on every thread that replays the packets. BB_PASS_POOL=census
// counts these passes against the render passes stage B really begins.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace Gcn {
union Regs;
}

namespace Vulkan::PassPool {

/// BB_PASS_POOL=census (read once): count the register-cut passes.
[[nodiscard]] bool CensusEnabled();
/// BB_PASS_POOL=stream (read once, implies the census): stage B records every register-cut pass
/// into a segment reserved for it (Scheduler::ReservePassSegment), as a pass worker will; it
/// checks the slot ordering without any parallel work.
[[nodiscard]] bool StreamEnabled();
/// BB_PASS_POOL=worker (read once, implies the census): stage B hands every register-cut pass to
/// the pass worker thread, which records it into its reserved segment; tasks wait for it.
/// =record: the same worker, named for the light recorder (BB_PASS_LIGHT).
[[nodiscard]] bool WorkerEnabled();

/// Stage B, stream mode: whether a draw with `signature` starts a new pass (the first draw after
/// a task, or other targets). Updates the last signature.
[[nodiscard]] bool StartsPass(u64 signature);
/// A task ended the open pass.
void EndPass();

/// The render targets a draw writes: the colour buffers its target mask enables, the depth
/// buffer and the mask itself. Equal signatures mean the same pass.
[[nodiscard]] u64 TargetSignature(const Gcn::Regs& regs);

/// The same cut over the words the libGnm recording holds: the target mask, the first 11
/// registers of every enabled colour buffer (`color_stride` words apart) and the 8 depth-buffer
/// registers. The recording has no clear words, so its signature hashes 11 of the 15 colour
/// registers; a pass cut made from a recording is compared with this one on both sides.
[[nodiscard]] u64 TargetSignatureRecorded(u32 mask, const u32* color, u32 color_stride,
                                          const u32* depth);
[[nodiscard]] u64 TargetSignatureRecorded(const Gcn::Regs& regs);


/// Stage B, in packet order: a draw with `signature`, a dispatch, an ordered task. A `boundary`
/// task (a submission, a fence, new guest work, a flip) ends the pass; a GPU-ordered command
/// (DMA, an occlusion event, a data write) is recorded inside it.
void NoteDraw(u64 signature);
void NoteDispatch();
void NoteTask(bool boundary);

/// Stage B began a Vulkan render pass (Scheduler::BeginRendering with a new state).
void NoteVulkanPass();

} // namespace Vulkan::PassPool
