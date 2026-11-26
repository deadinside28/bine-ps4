// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: stop_token-aware condition and timed waits.
#pragma once

#include <chrono>
#include <semaphore>
#include <stop_token>
#include <utility>

namespace Common {

/// Waits on `cv` until `predicate()` holds or `stop_token` is triggered.
template <typename Condvar, typename Lock, typename Pred>
void CondvarWait(Condvar& cv, Lock& lock, std::stop_token stop_token, Pred&& predicate) {
    cv.wait(lock, std::move(stop_token), std::forward<Pred>(predicate));
}

/// Sleeps up to `duration` unless `stop_token` requests cancellation; returns true on full timeout.
template <typename Rep, typename Period>
bool StoppableTimedWait(std::stop_token stop_token,
                        const std::chrono::duration<Rep, Period>& duration) {
    if (stop_token.stop_requested()) {
        return false;
    }
    std::binary_semaphore wake_signal{0};
    const std::stop_callback on_cancel{std::move(stop_token), [&wake_signal] {
                                           wake_signal.release();
                                       }};
    return !wake_signal.try_acquire_for(duration);
}

} // namespace Common
