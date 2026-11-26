// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The two clocks the port reads: the wall clock for stamps that outlive the process (backup
// names, log lines) and the monotonic clock for intervals and timeouts. Both as plain integers so
// the callers do not spell the chrono conversions out.
#pragma once

#include <chrono>

#include "common/types.h"

#ifndef BINE_TIME_DEFINED
#define BINE_TIME_DEFINED

namespace BbTime {

/// Seconds since the epoch (a name suffix or a log stamp).
inline s64 WallSeconds() {
    const auto since_epoch = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::seconds>(since_epoch).count();
}

/// Milliseconds on the monotonic clock (intervals, timeouts, "once a minute" guards).
inline s64 MonotonicMs() {
    const auto since_epoch = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(since_epoch).count();
}

/// Milliseconds from `start` to now (diagnostics timing, sub-millisecond resolution).
inline double MillisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

} // namespace BbTime

#endif // BINE_TIME_DEFINED
