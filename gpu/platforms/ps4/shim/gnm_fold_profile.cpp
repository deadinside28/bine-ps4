// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/gnm_fold_profile.h"

#include <array>
#include <atomic>
#include <cstdio>

#include "platform/ps4_core_api.h"

namespace BbGnmShadow {
namespace {

const char* const kPartNames[kFoldPartCount] = {
    "gen lookup", "state in", "walk",   "apply",       "verdict",
    "record",     "pass",     "note",   "mirror",      "state out",
    "pre",        "admit",    "late",   "slot",        "visit",
    "chunk",      "resolve",  "image",  "sampler",
};

std::array<std::atomic<std::uint64_t>, kFoldPartCount> g_cycles{};
std::atomic<std::uint64_t> g_packets{0};

/// A repeated admission input (BB_GNM_READY_CAPTURE_PROFILE): how often Admit answers the same
/// question twice, which is what a per-input verdict memo would save.
constexpr std::uint32_t kVerdictInputTags = 1u << 12;
std::array<std::atomic<std::uint64_t>, kVerdictInputTags> g_verdict_tags{};
std::atomic<std::uint64_t> g_verdict_inputs{0};
std::atomic<std::uint64_t> g_verdict_repeats{0};
thread_local std::uint64_t tls_verdict_last = 0;
std::atomic<std::uint64_t> g_verdict_consecutive{0};

/// Admit's walk, counted in thread-local words and flushed in batches: a plain load/add/store
/// per slot when the profile is on, no locked read-modify-write on the hot path.
const char* const kAdmitNames[kAdmitCounterCount] = {
    "variants", "slots",   "img",     "img memo", "smp",
    "smp memo", "guarded", "chunk +", "chunks",
    "img miss q", "img miss new", "img miss oth", "img miss wt", "img miss seq",
    "img miss epoch",
    "smp miss q", "smp miss new", "smp miss oth",
};
std::array<std::atomic<std::uint64_t>, kAdmitCounterCount> g_admit{};
thread_local std::array<std::uint64_t, kAdmitCounterCount> tls_admit{};
thread_local std::uint32_t tls_admit_calls = 0;

/// The memo recall's price, batched like the counters (a locked add per lookup would cost more
/// than the recall it measures).
std::atomic<std::uint64_t> g_recall_cycles{0};
std::atomic<std::uint64_t> g_recall_hits{0};
thread_local std::uint64_t tls_recall_cycles = 0;
thread_local std::uint64_t tls_recall_hits = 0;
thread_local std::uint32_t tls_recall_calls = 0;

/// The parts the walk contains: `walk` is printed against their sum, the rest stands alone.
constexpr std::array<FoldPart, 4> kInWalk{kFoldApply, kFoldVerdict, kFoldRecord, kFoldPass};

/// The parts the verdict contains.
constexpr std::array<FoldPart, 4> kInVerdict{kFoldVerdictPre, kFoldVerdictAdmit,
                                             kFoldVerdictLate, kFoldVerdictSlot};

bool InWalk(FoldPart part) {
    for (const FoldPart inside : kInWalk) {
        if (inside == part) {
            return true;
        }
    }
    return false;
}

bool InVerdict(FoldPart part) {
    for (const FoldPart inside : kInVerdict) {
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

void NoteFoldVerdictInput(std::uint64_t hash) noexcept {
    g_verdict_inputs.fetch_add(1, std::memory_order_relaxed);
    if (hash == tls_verdict_last) {
        g_verdict_consecutive.fetch_add(1, std::memory_order_relaxed);
    }
    tls_verdict_last = hash;
    std::atomic<std::uint64_t>& tag = g_verdict_tags[size_t(hash) & (kVerdictInputTags - 1)];
    if (tag.exchange(hash, std::memory_order_relaxed) == hash) {
        g_verdict_repeats.fetch_add(1, std::memory_order_relaxed);
    }
}

void ReportFoldVerdictInputs() noexcept {
    const std::uint64_t inputs = g_verdict_inputs.exchange(0, std::memory_order_relaxed);
    const std::uint64_t repeats = g_verdict_repeats.exchange(0, std::memory_order_relaxed);
    const std::uint64_t consecutive =
        g_verdict_consecutive.exchange(0, std::memory_order_relaxed);
    const double pct = inputs != 0 ? 100.0 * double(repeats) / double(inputs) : 0.0;
    const double run_pct = inputs != 0 ? 100.0 * double(consecutive) / double(inputs) : 0.0;
    std::printf("  verdict inputs: %llu, repeated of a recent one %llu (%.1f%%), consecutive "
                "repeats %llu (%.1f%%)\n",
                (unsigned long long)inputs, (unsigned long long)repeats, pct,
                (unsigned long long)consecutive, run_pct);
    for (auto& tag : g_verdict_tags) {
        tag.store(0, std::memory_order_relaxed);
    }
    tls_verdict_last = 0;
}

void CountAdmit(AdmitCounter counter, std::uint64_t n) noexcept {
    if (counter >= kAdmitCounterCount) {
        return;
    }
    tls_admit[counter] += n;
    if (++tls_admit_calls < 64) {
        return;
    }
    tls_admit_calls = 0;
    for (unsigned i = 0; i < kAdmitCounterCount; ++i) {
        if (tls_admit[i] != 0) {
            g_admit[i].fetch_add(tls_admit[i], std::memory_order_relaxed);
            tls_admit[i] = 0;
        }
    }
}

void NoteMemoRecall(std::uint64_t cycles, bool hit) noexcept {
    if (hit) {
        tls_recall_cycles += cycles;
        ++tls_recall_hits;
    }
    if (++tls_recall_calls < 64) {
        return;
    }
    tls_recall_calls = 0;
    if (tls_recall_hits != 0) {
        g_recall_cycles.fetch_add(tls_recall_cycles, std::memory_order_relaxed);
        g_recall_hits.fetch_add(tls_recall_hits, std::memory_order_relaxed);
        tls_recall_cycles = 0;
        tls_recall_hits = 0;
    }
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
    double verdict_parts = 0.0;
    for (unsigned part = 0; part < kFoldPartCount; ++part) {
        const double us = us_per_draw(cycles[part]);
        if (InWalk(FoldPart(part))) {
            inside += us;
        }
        if (InVerdict(FoldPart(part))) {
            verdict_parts += us;
        }
        std::printf(", %s %.3f", kPartNames[part], us);
    }
    std::printf(" (us/draw), walk minus its parts %.3f, verdict minus its parts %.3f\n",
                us_per_draw(cycles[kFoldWalk]) - inside,
                us_per_draw(cycles[kFoldVerdict]) - verdict_parts);
    std::printf("  admit per draw:");
    for (unsigned i = 0; i < kAdmitCounterCount; ++i) {
        const std::uint64_t n = g_admit[i].exchange(0, std::memory_order_relaxed);
        std::printf(" %s %.2f", kAdmitNames[i], double(n) / double(draws));
    }
    const std::uint64_t recall_cycles = g_recall_cycles.exchange(0, std::memory_order_relaxed);
    const std::uint64_t recall_hits = g_recall_hits.exchange(0, std::memory_order_relaxed);
    if (recall_hits != 0) {
        std::printf(", memo recall %.1f ns/hit",
                    double(recall_cycles) / double(recall_hits) / tsc_hz * 1e9);
    }
    std::printf("\n");
    ReportFoldVerdictInputs();
}

} // namespace BbGnmShadow
