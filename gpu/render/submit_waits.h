// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_SUBMIT_WAITS: a ring of the last 256 queue submissions (thread, kind, tick, wait and signal
// semaphores with their values), printed at a stall or a device loss, and two checks run on every
// submission: a timeline signal lower than (or equal to) one already submitted, and a wait on a
// value whose signal is not in the queue yet. Both name the inversions the ordering of
// Scheduler::SubmitAsync is about; disabled, the hook is one static-flag check.
#pragma once

#include <string>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan::SubmitWaits {

[[nodiscard]] bool Enabled() noexcept;

/// A timeline semaphore the port submits through Scheduler::QueueSubmit: its values are checked
/// and its name is printed. Register before the first submission (the Scheduler constructor).
void RegisterTimeline(vk::Semaphore bine_semaphore, const char* bine_name) noexcept;

/// Records a submission about to go to the queue. Called with the scheduler's submit mutex held,
/// so the records follow the queue's order.
void Record(const char* bine_kind, const char* bine_where, u64 bine_tick,
            const vk::Semaphore* bine_waits, const u64* bine_waitValues, u32 bine_numWaits,
            const vk::Semaphore* bine_signals, const u64* bine_signalValues, u32 bine_numSignals) noexcept;

/// A vkQueueBindSparse whose wait on the draw timeline names `bine_waitTick` while the submission
/// it goes out before signals `bine_tick`: the queue would wait for a signal behind itself.
void NoteBindWait(u64 bine_waitTick, u64 bine_tick) noexcept;

/// The ring, the known timelines and the counters (empty when nothing has been recorded).
[[nodiscard]] std::string Describe();

/// Prints Describe with `why` (at most 12 times per process).
void Report(const char* bine_why) noexcept;

} // namespace Vulkan::SubmitWaits
