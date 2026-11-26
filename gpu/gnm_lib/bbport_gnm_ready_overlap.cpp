// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_ready_overlap.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "platform/ps4_core_api.h"
#include "shim/gnm_state.h"

extern "C" std::uint64_t runtime_tsc_frequency(void);

namespace BbGnmReady {
namespace {

using u64 = std::uint64_t;

/// Per-submission wait budget: after 3 ms of stage-A stalls for one submission the rest of its
/// draws go to the lookup-only path. The fold is ~4 us/draw, so 3 ms covers ~750 draws of lag;
/// a longer gap means the fold is not keeping up and waiting cannot shorten the frame.
constexpr u64 kDefaultBudgetUs = 3000;
constexpr u64 kStampMix = 0x9E3779B97F4A7C15ull;

constexpr u32 kDecisionSlots = 1u << 17;
constexpr u32 kDecisionProbes = 4;

u64 Mix(u64 value) noexcept {
    value ^= value >> 33;
    value *= 0xFF51AFD7ED558CCDull;
    value ^= value >> 33;
    value *= 0xC4CEB9FE1A85EC53ull;
    value ^= value >> 33;
    return value;
}

u64 DecisionKey(u64 guest_draw_addr, u64 submit_stamp) noexcept {
    // Addresses are 4-byte aligned at least; the shift keeps the packet's low bits out of the
    // hash's bottom, which names the cell.
    const u64 key = Mix((guest_draw_addr & 0xFFFFFFFFFFFFull) ^ (submit_stamp * kStampMix));
    return key != 0 ? key : 1;
}

std::atomic<u64> g_decision_key[kDecisionSlots];
std::atomic<u32> g_decision_ready[kDecisionSlots];

std::atomic<int> g_test_wanted{-1};

std::atomic<u64> g_overlap_stamp{0};
std::atomic<bool> g_overlap_pending{false};
std::atomic<u64> g_overlap_waited{0}; ///< cycles this submission's waits already spent
std::atomic<u64> g_done_max{0};       ///< the highest submission whose fold signalled completion
std::atomic<u64> g_overlap_budget_us{0}; ///< 0: kDefaultBudgetUs

// Report window counters.
std::atomic<u64> g_stat_stamps{0};
std::atomic<u64> g_stat_decided_ready{0};
std::atomic<u64> g_stat_decided_refused{0};
std::atomic<u64> g_stat_waits{0};
std::atomic<u64> g_stat_wait_cycles{0};
std::atomic<u64> g_stat_timeouts{0};
std::atomic<u64> g_stat_plain{0};
std::atomic<u64> g_stat_evictions{0};

u64 CyclesPerUs() noexcept {
    static const u64 per_us = [] {
        const u64 hz = runtime_tsc_frequency();
        return std::max<u64>(1, hz / 1000000u);
    }();
    return per_us;
}

u64 BudgetCycles() noexcept {
    const u64 us = g_overlap_budget_us.load(std::memory_order_relaxed);
    return (us != 0 ? us : kDefaultBudgetUs) * CyclesPerUs();
}

[[nodiscard]] u64 Now() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

void Pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

void PublishDecision(u64 key, bool admitted) noexcept {
    u32 victim = u32(key) & (kDecisionSlots - 1);
    for (u32 probe = 0; probe < kDecisionProbes; ++probe) {
        const u32 cell = (victim + probe) & (kDecisionSlots - 1);
        const u64 held = g_decision_key[cell].load(std::memory_order_relaxed);
        if (held == 0 || held == key) {
            victim = cell;
            break;
        }
        if (probe + 1 == kDecisionProbes) {
            // The four probes are live other draws: an insertion-only table overwrites the last
            // one. A waiter that loses its decision here falls back to the submission's done
            // signal or the budget, never to a wrong verdict.
            g_stat_evictions.fetch_add(1, std::memory_order_relaxed);
            victim = cell;
        }
    }
    g_decision_ready[victim].store(admitted ? 1u : 0u, std::memory_order_relaxed);
    g_decision_key[victim].store(key, std::memory_order_release);
}

bool FindDecision(u64 key, bool& admitted) noexcept {
    const u32 first = u32(key) & (kDecisionSlots - 1);
    for (u32 probe = 0; probe < kDecisionProbes; ++probe) {
        const u32 cell = (first + probe) & (kDecisionSlots - 1);
        const u64 held = g_decision_key[cell].load(std::memory_order_acquire);
        if (held == key) {
            admitted = g_decision_ready[cell].load(std::memory_order_acquire) != 0;
            return true;
        }
        if (held == 0) {
            return false;
        }
    }
    return false;
}

} // namespace

bool StitchOverlapWanted() noexcept {
    const int forced = g_test_wanted.load(std::memory_order_acquire);
    if (forced >= 0) {
        return forced != 0;
    }
    static const bool wanted = [] {
        if (bb_env_on("BB_V2_READY_STITCH_OVERLAP") && RecordAdmissionActive() &&
            BbGnmShadow::CaptureAsync()) {
            return true;
        }
        // BB_V2_READY_ADMIT_WORKERS: the pool publishes a submission's verdicts after the fold
        // of that submission returned, so stage A waits for a draw's own decision exactly as it
        // does with the asynchronous fold (the pool settles the submission in order).
        return AdmitWorkersWanted() && RecordAdmissionActive();
    }();
    return wanted;
}

void BeginOverlapSubmission(u64 submit_stamp, bool fold_pending) noexcept {
    // The command processor re-enters a submission it yielded with Status::Wait; the budget
    // belongs to the stamp, not to one decode pass.
    if (g_overlap_stamp.load(std::memory_order_relaxed) != submit_stamp) {
        g_overlap_waited.store(0, std::memory_order_relaxed);
    }
    g_overlap_pending.store(false, std::memory_order_relaxed);
    g_overlap_stamp.store(submit_stamp, std::memory_order_release);
    g_overlap_pending.store(fold_pending, std::memory_order_release);
    if (fold_pending) {
        g_stat_stamps.fetch_add(1, std::memory_order_relaxed);
    }
}

bool OverlapPendingForStamp(u64 submit_stamp) noexcept {
    if (!StitchOverlapWanted() || submit_stamp == 0) {
        return false;
    }
    return g_overlap_stamp.load(std::memory_order_acquire) == submit_stamp &&
           g_overlap_pending.load(std::memory_order_acquire);
}

OverlapWait WaitOverlapDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept {
    if (!OverlapPendingForStamp(submit_stamp) || guest_draw_addr == 0) {
        return OverlapWait::NotNeeded;
    }
    const u64 key = DecisionKey(guest_draw_addr, submit_stamp);
    bool admitted = false;
    if (FindDecision(key, admitted)) {
        return OverlapWait::Decided;
    }
    if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
        return OverlapWait::SubmissionDone;
    }
    const u64 start = Now();
    if (start == 0) {
        // No time stamp counter: a bounded wait cannot be measured, so do not enter one.
        g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
        return OverlapWait::Timeout;
    }
    const u64 budget = BudgetCycles();
    u64 spins = 0;
    for (;;) {
        if (FindDecision(key, admitted)) {
            const u64 waited = Now() - start;
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            return OverlapWait::Decided;
        }
        if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
            const u64 waited = Now() - start;
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            return OverlapWait::SubmissionDone;
        }
        const u64 waited = Now() - start;
        if (g_overlap_waited.load(std::memory_order_relaxed) + waited >= budget) {
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
            return OverlapWait::Timeout;
        }
        if (++spins < 256) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
}

OverlapWait WaitOverlapSubmission(u64 submit_stamp) noexcept {
    if (!OverlapPendingForStamp(submit_stamp)) {
        return OverlapWait::NotNeeded;
    }
    if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
        return OverlapWait::SubmissionDone;
    }
    const u64 budget = BudgetCycles();
    if (g_overlap_waited.load(std::memory_order_relaxed) >= budget) {
        return OverlapWait::Timeout;
    }
    const u64 start = Now();
    if (start == 0) {
        g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
        return OverlapWait::Timeout;
    }
    u64 spins = 0;
    for (;;) {
        if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
            const u64 waited = Now() - start;
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            return OverlapWait::SubmissionDone;
        }
        const u64 waited = Now() - start;
        if (g_overlap_waited.load(std::memory_order_relaxed) + waited >= budget) {
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
            return OverlapWait::Timeout;
        }
        if (++spins < 256) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
}

OverlapWait WaitOverlapUntil(u64 submit_stamp, OverlapReadyFn ready_fn,
                             const void* ctx) noexcept {
    if (!OverlapPendingForStamp(submit_stamp) || ready_fn == nullptr) {
        return OverlapWait::NotNeeded;
    }
    if (ready_fn(ctx)) {
        return OverlapWait::Decided;
    }
    if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
        return OverlapWait::SubmissionDone;
    }
    const u64 start = Now();
    if (start == 0) {
        g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
        return OverlapWait::Timeout;
    }
    u64 spins = 0;
    for (;;) {
        if (ready_fn(ctx)) {
            const u64 waited = Now() - start;
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            return OverlapWait::Decided;
        }
        if (g_done_max.load(std::memory_order_acquire) >= submit_stamp) {
            const u64 waited = Now() - start;
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            return OverlapWait::SubmissionDone;
        }
        const u64 waited = Now() - start;
        if (g_overlap_waited.load(std::memory_order_relaxed) + waited >= BudgetCycles()) {
            g_overlap_waited.fetch_add(waited, std::memory_order_relaxed);
            g_stat_waits.fetch_add(1, std::memory_order_relaxed);
            g_stat_wait_cycles.fetch_add(waited, std::memory_order_relaxed);
            g_stat_timeouts.fetch_add(1, std::memory_order_relaxed);
            return OverlapWait::Timeout;
        }
        if (++spins < 256) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
}

void NoteOverlapDraw(u64 guest_draw_addr, u64 submit_stamp, bool admitted) noexcept {
    if (!StitchOverlapWanted() || guest_draw_addr == 0 || submit_stamp == 0) {
        return;
    }
    PublishDecision(DecisionKey(guest_draw_addr, submit_stamp), admitted);
    if (admitted) {
        g_stat_decided_ready.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_stat_decided_refused.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteOverlapSubmissionDone(u64 submit_stamp) noexcept {
    if (!StitchOverlapWanted() || submit_stamp == 0) {
        return;
    }
    u64 current = g_done_max.load(std::memory_order_relaxed);
    while (current < submit_stamp &&
           !g_done_max.compare_exchange_weak(current, submit_stamp, std::memory_order_release,
                                             std::memory_order_relaxed)) {
    }
}

void NoteOverlapPlain() noexcept {
    if (StitchOverlapWanted()) {
        g_stat_plain.fetch_add(1, std::memory_order_relaxed);
    }
}

void ReportOverlap() noexcept {
    const u64 stamps = g_stat_stamps.exchange(0, std::memory_order_relaxed);
    const u64 decided_ready = g_stat_decided_ready.exchange(0, std::memory_order_relaxed);
    const u64 decided_refused = g_stat_decided_refused.exchange(0, std::memory_order_relaxed);
    const u64 waits = g_stat_waits.exchange(0, std::memory_order_relaxed);
    const u64 cycles = g_stat_wait_cycles.exchange(0, std::memory_order_relaxed);
    const u64 timeouts = g_stat_timeouts.exchange(0, std::memory_order_relaxed);
    const u64 plain = g_stat_plain.exchange(0, std::memory_order_relaxed);
    const u64 evictions = g_stat_evictions.exchange(0, std::memory_order_relaxed);
    const bool wanted = StitchOverlapWanted();
    if (!wanted && stamps == 0 && decided_ready == 0 && decided_refused == 0 && waits == 0 &&
        timeouts == 0 && plain == 0) {
        return;
    }
    const double hz = double(std::max<u64>(runtime_tsc_frequency(), 1));
    std::printf("BbGnmReady overlap: submissions %llu, fold decisions ready %llu refused %llu; "
                "slot waits %llu, wait %.3f us/wait, %.1f us/window, timeouts %llu, plain after "
                "wait %llu, decision evictions %llu\n",
                static_cast<unsigned long long>(stamps),
                static_cast<unsigned long long>(decided_ready),
                static_cast<unsigned long long>(decided_refused),
                static_cast<unsigned long long>(waits),
                waits != 0 ? double(cycles) / double(waits) / hz * 1e6 : 0.0,
                double(cycles) / hz * 1e6, static_cast<unsigned long long>(timeouts),
                static_cast<unsigned long long>(plain),
                static_cast<unsigned long long>(evictions));
    ReportAdmitWorkers();
}

void ResetOverlapForTest() noexcept {
    for (u32 i = 0; i < kDecisionSlots; ++i) {
        g_decision_key[i].store(0, std::memory_order_relaxed);
        g_decision_ready[i].store(0, std::memory_order_relaxed);
    }
    g_overlap_stamp.store(0, std::memory_order_relaxed);
    g_overlap_pending.store(false, std::memory_order_relaxed);
    g_overlap_waited.store(0, std::memory_order_relaxed);
    g_done_max.store(0, std::memory_order_relaxed);
    g_overlap_budget_us.store(0, std::memory_order_relaxed);
    g_stat_stamps.store(0, std::memory_order_relaxed);
    g_stat_decided_ready.store(0, std::memory_order_relaxed);
    g_stat_decided_refused.store(0, std::memory_order_relaxed);
    g_stat_waits.store(0, std::memory_order_relaxed);
    g_stat_wait_cycles.store(0, std::memory_order_relaxed);
    g_stat_timeouts.store(0, std::memory_order_relaxed);
    g_stat_plain.store(0, std::memory_order_relaxed);
    g_stat_evictions.store(0, std::memory_order_relaxed);
}

void SetOverlapForTest(int wanted) noexcept {
    g_test_wanted.store(wanted, std::memory_order_release);
}

void SetOverlapBudgetUsForTest(u64 us) noexcept {
    g_overlap_budget_us.store(us, std::memory_order_relaxed);
}

} // namespace BbGnmReady
