// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_SUBMIT_ORDER: a timeline tick and the enqueue of the ordered task that will signal it must
// happen under one lock. Scheduler::SubmitAsync takes the tick on the producer thread and posts
// the submission later, from an ordered task; two producers (the command processor and the draw
// recording thread) otherwise may take their ticks in one order and have their ordered tasks run
// in the other. The queue then signals the timeline with a lower value after a higher one
// (VUID-vkQueueSubmit2-semaphore-03258: a signal must be greater than every pending one), and
// submitted_tick, WaitSubmitted and vkQueueBindSparse see an impossible order.
#pragma once

#include <mutex>

#include "common/types.h"

namespace Vulkan {

class SubmitOrderGate {
public:
    explicit SubmitOrderGate(bool bine_enabled) noexcept : enabled{bine_enabled} {}

    /// BB_SUBMIT_ORDER.
    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }

    /// A lock the caller holds from taking the tick to enqueueing the ordered task (and to
    /// naming the next submission's batch). When the gate is off it owns nothing: the code runs
    /// as before, on the single producer it assumed.
    [[nodiscard]] std::unique_lock<std::mutex> Lock() {
        return enabled ? std::unique_lock{mutex} : std::unique_lock<std::mutex>{};
    }

private:
    bool enabled;
    std::mutex mutex;
};

} // namespace Vulkan
