// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the Ready by-value registry's per-window shadow report.
#include "resources/ready_value_shadow.h"

#include <chrono>
#include <cstdio>

#include <atomic>

#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "resources/ready_target_registry.h"
#include "resources/ready_value_registry.h"
#include "resources/ready_value_shadow_stats.h"
#include "platform/ps4_core_api.h"

namespace BbResources::ReadyValues {

namespace {
constexpr u64 kReportIntervalNs = 2'000'000'000ull;
std::atomic<u64> g_last_report_ns{0};

u64 NowNs() noexcept {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

double Percent(u64 part, u64 total) noexcept {
    return total == 0 ? 0.0 : 100.0 * double(part) / double(total);
}

double AverageNs(u64 cycles, u64 calls) noexcept {
    // A zero frequency means the shim could not calibrate the TSC; print no price rather than a
    // made-up one (the cycles are still valid, the unit conversion is not).
    static const u64 hz = BinePs4::Host::TscFrequency();
    return hz == 0 || calls == 0 ? 0.0 : double(cycles) * 1e9 / double(hz) / double(calls);
}

void PrintWindow() noexcept {
    ShadowCounters& counters = Shadow();
    const u64 image_lookups = counters.image_lookups.exchange(0, std::memory_order_relaxed);
    const u64 image_hits = counters.image_hits.exchange(0, std::memory_order_relaxed);
    const u64 image_memo = counters.image_memo_hits.exchange(0, std::memory_order_relaxed);
    const u64 image_mismatch = counters.image_mismatches.exchange(0, std::memory_order_relaxed);
    const u64 image_cycles = counters.image_cycles.exchange(0, std::memory_order_relaxed);
    const u64 image_min = counters.image_min_cycles.exchange(~u64{0}, std::memory_order_relaxed);
    const u64 sampler_lookups = counters.sampler_lookups.exchange(0, std::memory_order_relaxed);
    const u64 sampler_hits = counters.sampler_hits.exchange(0, std::memory_order_relaxed);
    const u64 sampler_memo = counters.sampler_memo_hits.exchange(0, std::memory_order_relaxed);
    const u64 sampler_mismatch = counters.sampler_mismatches.exchange(0, std::memory_order_relaxed);
    const u64 sampler_cycles = counters.sampler_cycles.exchange(0, std::memory_order_relaxed);
    const u64 sampler_min =
        counters.sampler_min_cycles.exchange(~u64{0}, std::memory_order_relaxed);
    // Exchange, not load+store: an increment between the two would be lost and the next window's
    // "first lines" budget would restart around it.
    (void)counters.mismatch_lines.exchange(0, std::memory_order_relaxed);

    u64 image_miss[MemoMissCount]{};
    u64 sampler_miss[MemoMissCount]{};
    for (u32 i = 0; i < MemoMissCount; ++i) {
        image_miss[i] = counters.image_memo_miss[i].exchange(0, std::memory_order_relaxed);
        sampler_miss[i] = counters.sampler_memo_miss[i].exchange(0, std::memory_order_relaxed);
    }

    std::printf("RVR shadow: img n=%llu hit=%.3f%% memo=%.3f%% mismatch=%llu avg=%.1fns "
                "min=%.1fns uniq=%u; smp n=%llu hit=%.3f%% memo=%.3f%% mismatch=%llu avg=%.1fns "
                "min=%.1fns uniq=%u; targets=%u gen=%llu\n",
                static_cast<unsigned long long>(image_lookups), Percent(image_hits, image_lookups),
                Percent(image_memo, image_lookups),
                static_cast<unsigned long long>(image_mismatch),
                AverageNs(image_cycles, image_lookups),
                image_min == ~u64{0} ? 0.0 : AverageNs(image_min, 1), ImageValueCount(),
                static_cast<unsigned long long>(sampler_lookups),
                Percent(sampler_hits, sampler_lookups), Percent(sampler_memo, sampler_lookups),
                static_cast<unsigned long long>(sampler_mismatch),
                AverageNs(sampler_cycles, sampler_lookups),
                sampler_min == ~u64{0} ? 0.0 : AverageNs(sampler_min, 1),
                SamplerValueCount(), TargetCount(),
                static_cast<unsigned long long>(TargetGeneration()));
    std::printf("RVR memo miss: img st=%llu quiet=%llu te=%llu inv=%llu wt=%llu seq=%llu "
                "loc=%llu pub=%llu stamp=%llu; smp st=%llu quiet=%llu te=%llu inv=%llu wt=%llu "
                "seq=%llu loc=%llu pub=%llu stamp=%llu\n",
                static_cast<unsigned long long>(image_miss[0]),
                static_cast<unsigned long long>(image_miss[1]),
                static_cast<unsigned long long>(image_miss[2]),
                static_cast<unsigned long long>(image_miss[3]),
                static_cast<unsigned long long>(image_miss[4]),
                static_cast<unsigned long long>(image_miss[5]),
                static_cast<unsigned long long>(image_miss[6]),
                static_cast<unsigned long long>(image_miss[7]),
                static_cast<unsigned long long>(image_miss[8]),
                static_cast<unsigned long long>(sampler_miss[0]),
                static_cast<unsigned long long>(sampler_miss[1]),
                static_cast<unsigned long long>(sampler_miss[2]),
                static_cast<unsigned long long>(sampler_miss[3]),
                static_cast<unsigned long long>(sampler_miss[4]),
                static_cast<unsigned long long>(sampler_miss[5]),
                static_cast<unsigned long long>(sampler_miss[6]),
                static_cast<unsigned long long>(sampler_miss[7]),
                static_cast<unsigned long long>(sampler_miss[8]));
}
} // namespace

void ReportShadow() noexcept {
    if (!ShadowEnabled()) {
        return;
    }
    static thread_local u32 tick = 0;
    if ((++tick & 255u) != 0) {
        return;
    }
    const u64 now = NowNs();
    u64 last = g_last_report_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        g_last_report_ns.store(now, std::memory_order_relaxed);
        return;
    }
    if (now - last < kReportIntervalNs) {
        return;
    }
    if (!g_last_report_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        return;
    }
    PrintWindow();
}

} // namespace BbResources::ReadyValues
