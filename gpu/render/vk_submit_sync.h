// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: BB_SUBMIT_SYNC_LOG/BB_SUBMIT_SYNC_CHECK, the queue's submissions and the
// semaphores they wait for. A ring timeout whose last finished breadcrumb is the end of a
// command stream is a queue-level wait, not a command: this says which wait it was. It also
// carries the queue-order checks the earlier sync-fix diagnostics had (a timeline signal below
// one already submitted, a wait on its own submission's signal, a bindSparse waiting for a tick
// the next submission signals), so one switch and one ring cover all queue-order diagnostics.
#pragma once

#include <span>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

/// What the submission carries; only for the report.
enum class SubmitKind : u8 {
    Game,     ///< a guest submission (draws, dispatches, copies) from the scheduler
    Present,  ///< the presenter's blit and the swapchain semaphores
    Readback, ///< a fast readback on the readback queue
    FrameGen, ///< a frame generation job on the async compute queue
};

class SubmitSync {
public:
    /// BB_SUBMIT_SYNC_LOG=1 (or CHECK, which implies it): keep the submissions.
    static bool Enabled();
    /// BB_SUBMIT_SYNC_CHECK=1: check each timeline wait against the signals already submitted
    /// (and report a signal that a pending wait of the same queue was submitted before).
    static bool CheckEnabled();

    /// A timeline semaphore (Vulkan::Semaphore creation): a wait on a value of one can be
    /// compared with vkGetSemaphoreCounterValue and with the recorded signals.
    static void NoteTimeline(vk::Semaphore bine_semaphore);

    /// Records a vkQueueSubmit2 call right before it is made. Nothing when the flag is off.
    static void Record(vk::Device bine_device, vk::Queue bine_queue, SubmitKind bine_kind,
                       std::span<const vk::SemaphoreSubmitInfo> bine_waits,
                       std::span<const vk::SemaphoreSubmitInfo> bine_signals);

    /// A timeline semaphore that vkQueueBindSparse signals rather than vkQueueSubmit2 (the
    /// arena-bind memory semaphore): waits on it are not judged against the submit2 ring.
    static void NoteBindSignal(vk::Semaphore bine_semaphore);

    /// A vkQueueBindSparse whose wait on the draw timeline names `bine_waitTick` while the
    /// submission it goes out before signals `bine_tick`: the queue would wait for a signal
    /// behind itself.
    static void NoteBindWait(u64 bine_waitTick, u64 bine_tick);

    /// Prints the recorded submissions, the values the queue heads wait for, and whether their
    /// signals were submitted (and when, relative to the wait). Safe to call from any thread;
    /// does nothing when the flag is off.
    static void Report(const char* bine_reason);
};

} // namespace Vulkan
