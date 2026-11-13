// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport pass pool: stream-order tasks recorded inside a pass by its worker, instead of the
// sequencer waiting for every worker before running them itself (EOP/EOS labels, WRITE_DATA,
// DMA_DATA: ~400 waits a frame in Bloodborne, 73 % of the sequencer's time).
//
// A task goes into the open pass only when, on the worker, it records GPU commands into the
// pass's stream and never waits (for the GPU, a worker or the sequencer):
// - labels: written by the GPU (buffer markers) or signalled after it; no image write-backs
//   queued (those wait for the GPU), no occlusion results waiting to be written before a label
//   (the sequencer owns those), no BB_FREE_CHECK (it orders fences on the CPU);
// - WRITE_DATA: the range is in place (the GPU writes it);
// - DMA_DATA: always (a GPU fill/copy, or a CPU store when the GPU holds no copy of it).
// Signals the pass makes (SignalAfterGpu) stay with the pass and are queued at its stitch, in
// pass order, with the tick of the pass's submission; the draw pipe keeps the packets that made
// them unreleased until then, so stage A does not take them as published (SignalsPublished).
#pragma once

#include <functional>
#include <vector>

#include "common/types.h"

namespace Vulkan {

class Rasterizer;

namespace PassTasks {

/// One signal a pass made: queued at its stitch (Rasterizer::QueuePassSignals).
struct Signal {
    std::function<void()> signal;
    VAddr label = 0;
    u64 value = 0;
};

/// The pass the worker records now collects its signals here (null elsewhere).
extern thread_local std::vector<Signal>* tls_signals;

/// BB_POOL_PASS_TASKS (default on with the pool; =0: the sequencer runs them after the workers).
bool Enabled();

using Task = void (*)(Rasterizer&, const u8*);

/// Sequencer: the ordered task `task` with its record `body` may run inside the open pass.
bool RunsInPass(Rasterizer& rasterizer, Task task, const u8* body);

/// Where a task went (statistics, BB_FRAME_STATS).
enum class Outcome : u8 { InPass, Occlusion, Scene, NotEligible, NoSegment, Count };
void Count(const void* task, Outcome outcome);
/// A guest submission's end ran on the sequencer without waiting for the workers.
void CountSubmission();

} // namespace PassTasks
} // namespace Vulkan
