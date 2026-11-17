// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/gnm_fold_profile.h"

#include <array>
#include <atomic>
#include <cstdio>

#include "shim/bb_env.h"

namespace BbGnmShadow {
namespace {

const char* const kPartNames[kFoldPartCount] = {
    "gen lookup", "state in", "walk",    "apply", "verdict",
    "record",     "pass",     "note",    "mirror", "state out",
};

std::array<std::atomic<std::uint64_t>, kFoldPartCount> g_cycles{};
std::atomic<std::uint64_t> g_packets{0};

/// The parts the walk contains: `walk` is printed against their sum, the rest stands alone.
constexpr std::array<FoldPart, 4> kInWalk{kFoldApply, kFoldVerdict, kFoldRecord, kFoldPass};

bool InWalk(FoldPart part) {
    for (const FoldPart inside : kInWalk) {
        if (inside == part) {
            return true;
        }
    }
    return false;
}

} // namespace

bool FoldProfileOn() noexcept {
    static const bool on = bb_env_on("BB_GNM_READY_CAPTURE_PROFILE") != 0;
    return on;
}

void AddFoldPart(FoldPart part, std::uint64_t cycles) noexcept {
    if (part < kFoldPartCount) {
        g_cycles[part].fetch_add(cycles, std::memory_order_relaxed);
    }
}

void CountFoldPackets() noexcept {
    g_packets.fetch_add(1, std::memory_order_relaxed);
}

void ReportFoldProfile(std::uint64_t draws, std::uint64_t submissions, double tsc_hz) noexcept {
    const std::uint64_t packets = g_packets.exchange(0);
    if (tsc_hz <= 0.0 || draws == 0) {
        for (auto& cycles : g_cycles) {
            cycles.store(0, std::memory_order_relaxed);
        }
        return;
    }
    const auto us_per_draw = [&](std::uint64_t cycles) {
        return double(cycles) / double(draws) / tsc_hz * 1e6;
    };
    std::array<std::uint64_t, kFoldPartCount> cycles{};
    for (unsigned part = 0; part < kFoldPartCount; ++part) {
        cycles[part] = g_cycles[part].exchange(0, std::memory_order_relaxed);
    }
    std::printf("  fold profile: %llu submissions, %llu packets (%.2f/draw)", 
                (unsigned long long)submissions, (unsigned long long)packets,
                double(packets) / double(draws));
    double inside = 0.0;
    for (unsigned part = 0; part < kFoldPartCount; ++part) {
        const double us = us_per_draw(cycles[part]);
        if (InWalk(FoldPart(part))) {
            inside += us;
        }
        std::printf(", %s %.3f", kPartNames[part], us);
    }
    std::printf(" (us/draw), walk minus its parts %.3f\n", us_per_draw(cycles[kFoldWalk]) - inside);
}

} // namespace BbGnmShadow
