// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: integer epoch/monotonic clock helpers and elapsed-millisecond timer.
#pragma once

#include <chrono>
#include <ratio>

#include "common/types.h"

#ifndef BINE_TIME_DEFINED
#define BINE_TIME_DEFINED

namespace BbTime {

template <typename Unit, typename ClockType>
[[nodiscard]] inline s64 NowTicks() {
    const auto elapsed = ClockType::now().time_since_epoch();
    return std::chrono::duration_cast<Unit>(elapsed).count();
}

/// Sub-millisecond elapsed time since `origin`.
[[nodiscard]] inline double MillisecondsSince(std::chrono::steady_clock::time_point origin) {
    using DoubleMs = std::chrono::duration<double, std::ratio<1, 1000>>;
    return DoubleMs{std::chrono::steady_clock::now() - origin}.count();
}

/// Unix wall-clock seconds for external timestamps and log filenames.
[[nodiscard]] inline s64 WallSeconds() {
    return NowTicks<std::chrono::seconds, std::chrono::system_clock>();
}

/// Monotonic millisecond count for intervals and rate limiters.
[[nodiscard]] inline s64 MonotonicMs() {
    return NowTicks<std::chrono::milliseconds, std::chrono::steady_clock>();
}

} // namespace BbTime

#endif // BINE_TIME_DEFINED
