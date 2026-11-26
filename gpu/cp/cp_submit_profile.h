// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport BB_SUBMIT_PROFILE=1 (diagnostics): wall time (steady_clock, includes waits) of
// CommandProcessor::SubmitGfx by site, measured on the game's submission thread. The one-off
// question it answers: of the per-submit work (copy, draw-prep handoff, the three observers, the
// queue), which parts still parse the submitted DCB and what do they cost. Off by default: one
// static env check, no clocks.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "platform/ps4_core_api.h"

namespace BbCpSubmitProfile {

enum Site : std::uint32_t {
    Copy,     ///< the per-submission DCB copy + Inspect/Repair/Remember (+ contracts CCB prescan)
    DrawPrep, ///< draw_prep->Build (the preparation workers' copy)
    Async,    ///< BbGameAsync::ObserveSubmission (BB_GAME_ASYNC)
    Direct,   ///< GameVkDirect::OnSubmitGfx (BB_GAME_VK_DIRECT)
    Ready,    ///< BbGnmReady::ObserveSubmission (Ready scan, or the record hand-off)
    Shadow,   ///< BbGnmShadow::ObserveSubmission (record fold, BB_V2_READY_ADMIT_RECORD)
    Queue,    ///< submission order lock, stamp, enqueue and queue push
    Total,    ///< the whole SubmitGfx
    Count,
};

inline constexpr const char* Names[Count] = {
    "copy", "draw_prep", "async", "direct", "ready", "shadow", "queue", "total",
};

inline std::atomic<std::uint64_t> ns[Count];
inline std::atomic<std::uint64_t> calls[Count];

inline bool Enabled() {
    static const bool on = bb_env_on("BB_SUBMIT_PROFILE");
    return on;
}

inline std::uint64_t Now() {
    return std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
}

struct Scope {
    explicit Scope(Site site_) : site{site_}, start{Enabled() ? Now() : 0} {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { End(); }
    /// Stops the clock now; called explicitly when a site is not the rest of the block.
    void End() {
        if (start == 0) {
            return;
        }
        ns[site].fetch_add(Now() - start, std::memory_order_relaxed);
        calls[site].fetch_add(1, std::memory_order_relaxed);
        start = 0;
    }
    Site site;
    std::uint64_t start;
};

/// One line every 5 s from the submitting thread; the ns counts are for that window. A submission
/// may come from more than one game thread, so the window state is under a mutex (taken once per
/// 5 s, never on the per-submission path).
inline void MaybeReport() {
    if (!Enabled()) {
        return;
    }
    static std::mutex report_mutex;
    std::lock_guard lock{report_mutex};
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    if (seconds < 5.0) {
        return;
    }
    last = now;
    const std::uint64_t submits = calls[Total].exchange(0, std::memory_order_relaxed);
    const std::uint64_t total_ns = ns[Total].exchange(0, std::memory_order_relaxed);
    std::printf("Submit profile (%.1f s, %llu submits, %.1f/s):", seconds,
                (unsigned long long)submits, double(submits) / seconds);
    for (std::uint32_t i = 0; i < Count; ++i) {
        // Total is reported from the same snapshot as the submit count above, so the current
        // submission (End() runs before this call) is inside its own window.
        const std::uint64_t site_ns =
            i == Total ? total_ns : ns[i].exchange(0, std::memory_order_relaxed);
        const std::uint64_t site_calls =
            i == Total ? submits : calls[i].exchange(0, std::memory_order_relaxed);
        std::printf(" %s %.2fms %llu=%.2fus %.2fms/s", Names[i], double(site_ns) / 1.0e6,
                    (unsigned long long)site_calls,
                    site_calls != 0 ? double(site_ns) / double(site_calls) / 1.0e3 : 0.0,
                    double(site_ns) / 1.0e6 / seconds);
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace BbCpSubmitProfile
