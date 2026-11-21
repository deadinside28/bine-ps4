// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: BB_STREAM_SUBMIT, a long guest submission's decode hands the work it has
// recorded so far to an idle GPU (the command processor asks at PM4 packet boundaries).
#include "bbport_toggles.h"
#include "render/game_vk_execute.h"
#include "render/game_vk_recorder.h"
#include "render/raster_internal.h"

namespace Vulkan {

bool Rasterizer::StreamSubmitAtBoundary() {
    static const bool enabled = bb_env_on("BB_STREAM_SUBMIT");
    if (!enabled || !stream_dirty.load(std::memory_order_relaxed)) {
        return false;
    }
    static StreamSubmitGate gate = [] {
        StreamSubmitGate g;
        // Below ~50 us a submission is never worth its own cost (a pass end and a driver submit);
        // the value is the decode time without a submission that makes the GPU a candidate.
        const long long us = bb_env_int("BB_STREAM_SUBMIT_US", 300);
        g.threshold_ns = s64(us < 50 ? 50 : us > 1'000'000 ? 1'000'000 : us) * 1000;
        return g;
    }();
    // Only the thread that records this stream here (the GPU command thread: the direct path's
    // spans and inline draws): another thread's submission would order its work against this one's.
    if (!OnStageA() || DrawPipe::InPassWorker() || scheduler.InSecondary() ||
        GameVkDirect::VerifyArmed()) {
        return false;
    }
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    if (!gate.CheckDue(now, last_flush_ns.load(std::memory_order_relaxed), true)) {
        return false;
    }
    // The aim is to fill the GPU's idle time: while it still has something to run, the extra
    // submission (and the pass end before it) only costs the command thread.
    if (!scheduler.IsFree(scheduler.CurrentTick() - 1)) {
        return false;
    }
    BbStats::stream_submits.fetch_add(1, std::memory_order_relaxed);
    Flush();
    return true;
}

} // namespace Vulkan
