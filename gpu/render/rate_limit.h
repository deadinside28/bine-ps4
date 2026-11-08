// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: warnings that would otherwise be repeated for every draw (stencil state,
// unsupported ops) go out at most once per interval, with the number suppressed in between.
#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

#include "common/logging/log.h"
#include "common/types.h"

namespace Vulkan {

/// A call site's warning throttle: the first call and then one call per `interval`, each with
/// the number of calls suppressed since the previous one.
class RateLimitedLog {
public:
    explicit RateLimitedLog(std::chrono::seconds interval)
        : interval{interval}, last{std::chrono::steady_clock::time_point{}} {}

    /// The suppressed count when the message should be logged, nothing otherwise.
    std::optional<u64> Take() {
        std::scoped_lock lock{mutex};
        ++calls;
        const auto now = std::chrono::steady_clock::now();
        if (last != std::chrono::steady_clock::time_point{} && now - last < interval) {
            return std::nullopt;
        }
        last = now;
        const u64 suppressed = calls - 1;
        calls = 0;
        return suppressed;
    }

private:
    std::chrono::seconds interval;
    std::chrono::steady_clock::time_point last;
    u64 calls = 0;
    std::mutex mutex;
};

} // namespace Vulkan

/// LOG_WARNING with a `RateLimitedLog`, saying how many equal messages were left out.
#define LOG_WARNING_RATE(state, log_class, ...)                                                    \
    do {                                                                                           \
        if (const auto suppressed = (state).Take()) {                                              \
            if (suppressed.value() == 0) {                                                         \
                LOG_WARNING(log_class, "{}", fmt::format(__VA_ARGS__));                            \
            } else {                                                                               \
                LOG_WARNING(log_class, "{} ({} similar suppressed)", fmt::format(__VA_ARGS__),     \
                            suppressed.value());                                                   \
            }                                                                                      \
        }                                                                                          \
    } while (false)
