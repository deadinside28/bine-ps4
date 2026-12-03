// SPDX-License-Identifier: MPL-2.0
// Deterministic CPU unit tests for Vulkan::SubmitCoalescer and Vulkan::PendingGpuLabelTable.

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "render/submit_coalescer.h"

namespace {

std::atomic<std::size_t> g_alloc_count{0};
std::atomic<bool> g_track_allocs{false};

} // namespace

void* operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

using namespace Vulkan;

// 1. PendingGpuLabelTable basic ordering, overwrite on same VAddr, and completion watermark.
void TestLabelTableOrderingAndCompletion() {
    SubmitCoalescerConfig cfg{};
    SubmitCoalescer coalescer{cfg};

    constexpr std::uint64_t kAddr = 0x1'0000'4000ull;
    coalescer.RecordGpuLabel(kAddr, 0xAAu, 10u, 1000u);
    coalescer.RecordGpuLabel(kAddr, 0xBBu, 11u, 2000u);
    coalescer.RecordGpuLabel(kAddr, 0xCCu, 12u, 3000u);

    std::uint64_t val = 0;
    std::uint64_t tick = 0;
    assert(coalescer.LookupLatestGpuLabel(kAddr, 9u, val, &tick));
    assert(val == 0xCCu);
    assert(tick == 12u);

    // Completing tick 11 still leaves tick 12 pending.
    coalescer.OnTickCompleted(11u);
    val = 0;
    assert(coalescer.LookupLatestGpuLabel(kAddr, val));
    assert(val == 0xCCu);

    // Completing tick 12 retires the label completely.
    coalescer.OnTickCompleted(12u);
    assert(!coalescer.LookupLatestGpuLabel(kAddr, val));
    assert(!coalescer.LookupLatestGpuLabel(kAddr, 12u, val));
}

// 2. Ring wraparound (>512 labels: 2,000 labels across ~5 frames) with zero heap allocations.
void TestLabelTableRingWraparoundZeroAlloc() {
    SubmitCoalescerConfig cfg{};
    SubmitCoalescer coalescer{cfg};

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    constexpr std::uint64_t kBaseAddr = 0x2'0000'0000ull;
    constexpr std::uint32_t kTotalWrites = 2000u;
    constexpr std::uint32_t kOpenTickStart = kTotalWrites - 416u;

    for (std::uint32_t i = 0; i < kTotalWrites; ++i) {
        const std::uint64_t addr = kBaseAddr + static_cast<std::uint64_t>(i) * 8ull;
        const std::uint64_t tick = (i < kOpenTickStart) ? (1u + i / 416u) : 100u;
        coalescer.RecordGpuLabel(addr, 0x10000ull + i, tick, static_cast<std::uint64_t>(i) * 100u);
    }

    // All 416 labels of the current open tick must be present and exact.
    for (std::uint32_t i = kOpenTickStart; i < kTotalWrites; ++i) {
        const std::uint64_t addr = kBaseAddr + static_cast<std::uint64_t>(i) * 8ull;
        std::uint64_t val = 0;
        std::uint64_t tick = 0;
        const bool ok = coalescer.LookupLatestGpuLabel(addr, 99u, val, &tick);
        assert(ok);
        assert(val == 0x10000ull + i);
        assert(tick == 100u);
    }

    // Entries evicted >512 writes ago must not alias or corrupt lookups.
    for (std::uint32_t i = 0; i < kTotalWrites - PendingGpuLabelTable::kRingSize; ++i) {
        const std::uint64_t addr = kBaseAddr + static_cast<std::uint64_t>(i) * 8ull;
        std::uint64_t val = 0;
        assert(!coalescer.LookupLatestGpuLabel(addr, 0u, val));
    }

    g_track_allocs.store(false, std::memory_order_relaxed);
    assert(g_alloc_count.load(std::memory_order_relaxed) == 0u);
}

// 3. Coalescing a batch of 66 small submissions (~25 draws each) into 2-3 FlushNow decisions.
void TestCoalesce66SubmissionsPerFrame() {
    SubmitCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.max_units = 768u;
    cfg.idle_min_units = 192u;
    cfg.max_coalesce_us = 1500ull;
    SubmitCoalescer coalescer{cfg};

    std::uint64_t tick = 1u;
    std::uint64_t now_ns = 10'000'000ull;
    std::uint32_t units_in_tick = 0u;
    std::uint32_t flushes = 0u;
    std::uint32_t is_free_calls = 0u;

    constexpr std::uint32_t kNumSubmits = 66u;
    constexpr std::uint32_t kDrawsPerSubmit = 25u;

    for (std::uint32_t s = 0; s < kNumSubmits; ++s) {
        units_in_tick += kDrawsPerSubmit;
        now_ns += 15'000ull; // 15 us per submission decode
        coalescer.RecordGpuLabel(0x3'0000'0000ull + s * 8ull, s + 1u, tick, now_ns);

        const bool is_frame_end = (s + 1u == kNumSubmits);
        BoundaryInputs in{};
        in.current_tick = tick;
        in.now_ns = now_ns;
        in.recorded_units = units_in_tick;
        in.unsubmitted_gpu_labels = coalescer.UnsubmittedGpuLabelCount(tick);
        in.more_queued_submits = is_frame_end ? 0u : (kNumSubmits - 1u - s);
        in.has_cpu_signals = false;
        in.explicit_sync = is_frame_end;
        in.is_gpu_idle_fn = [&is_free_calls] {
            ++is_free_calls;
            return false; // GPU stays busy on previous frame/chunk
        };

        const FlushDecision d = coalescer.DecideBoundary(in);
        if (d.action == FlushAction::FlushNow) {
            ++flushes;
            ++tick;
            units_in_tick = 0u;
            coalescer.OnFlushed(tick, now_ns);
        }
    }

    assert(flushes >= 2u && flushes <= 3u);
    assert(is_free_calls < kNumSubmits);
}

// 4. Micro-submission protection on idle GPU: recorded_units < idle_min_units skips is_gpu_idle_fn.
void TestIdleMinUnitsSkipsDriverProbe() {
    SubmitCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.max_units = 768u;
    cfg.idle_min_units = 192u;
    cfg.max_coalesce_us = 1500ull;
    SubmitCoalescer coalescer{cfg};

    bool probed = false;
    BoundaryInputs in{};
    in.current_tick = 7u;
    in.now_ns = 5'000'000ull;
    in.recorded_units = 12u;
    in.unsubmitted_gpu_labels = 1u;
    in.more_queued_submits = 4u;
    in.explicit_sync = false;
    in.is_gpu_idle_fn = [&probed] {
        probed = true;
        return true;
    };

    const FlushDecision d = coalescer.DecideBoundary(in);
    assert(d.action == FlushAction::Defer);
    assert(!probed);
    assert(d.next_wakeup_ns == 5'000'000ull + 1'500'000ull);
}

// 5. Anti-spin-wait deadline (BB_SUBMIT_COALESCE_MAX_US): Defer with exact next_wakeup_ns before
//    1500 us, guaranteed FlushNow once now_ns >= deadline_ns.
void TestAntiSpinWaitDeadline() {
    SubmitCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.max_units = 768u;
    cfg.idle_min_units = 192u;
    cfg.max_coalesce_us = 1500ull;
    SubmitCoalescer coalescer{cfg};

    constexpr std::uint64_t kTick = 42u;
    constexpr std::uint64_t kStartNs = 20'000'000ull;
    constexpr std::uint64_t kExpectedDeadlineNs = kStartNs + 1'500'000ull;

    coalescer.RecordGpuLabel(0x4'0000'1000ull, 1u, kTick, kStartNs);
    assert(coalescer.HasUnsubmitted(kTick));
    assert(coalescer.UnsubmittedGpuLabelCount(kTick) == 1u);

    BoundaryInputs early{};
    early.current_tick = kTick;
    early.now_ns = kStartNs + 1'499'999ull;
    early.recorded_units = 0u;
    early.unsubmitted_gpu_labels = 1u;
    early.more_queued_submits = 0u;
    early.is_gpu_idle_fn = [] { return true; };

    const FlushDecision d1 = coalescer.DecideBoundary(early);
    assert(d1.action == FlushAction::Defer);
    assert(d1.next_wakeup_ns == kExpectedDeadlineNs);

    BoundaryInputs expired = early;
    expired.now_ns = kExpectedDeadlineNs;
    const FlushDecision d2 = coalescer.DecideBoundary(expired);
    assert(d2.action == FlushAction::FlushNow);
    assert(d2.reason == FlushReason::MaxCoalesceWindow);
    assert(d2.next_wakeup_ns == 0u);

    coalescer.OnFlushed(kTick + 1u, expired.now_ns);
    assert(!coalescer.HasUnsubmitted(kTick + 1u));
}

// 6. Explicit sync points (Flip, SubmitDone, WaitEqueue, ExternalWaitRegMem) always FlushNow.
void TestExplicitSyncAlwaysFlushes() {
    SubmitCoalescerConfig cfg{};
    SubmitCoalescer coalescer{cfg};

    const char* const sync_points[] = {"Flip", "SubmitDone", "WaitEqueue", "ExternalWaitRegMem"};
    for (std::uint32_t i = 0; i < 4u; ++i) {
        (void)sync_points[i];
        BoundaryInputs in{};
        in.current_tick = 50u + i;
        in.now_ns = 30'000'000ull + i * 1000ull;
        in.recorded_units = 0u;
        in.unsubmitted_gpu_labels = 0u;
        in.more_queued_submits = 10u;
        in.has_cpu_signals = false;
        in.explicit_sync = true;

        const FlushDecision d = coalescer.DecideBoundary(in);
        assert(d.action == FlushAction::FlushNow);
        assert(d.reason == FlushReason::ExplicitSync);
        assert(d.next_wakeup_ns == 0u);
    }
}

// 7. Queued follow-up submits defer past max_coalesce_us until max_units or queue drain.
void TestMoreQueuedSubmitsDefersPastWindow() {
    SubmitCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.max_units = 768u;
    cfg.idle_min_units = 192u;
    cfg.max_coalesce_us = 6000ull;
    SubmitCoalescer coalescer{cfg};

    constexpr std::uint64_t kTick = 77u;
    constexpr std::uint64_t kStartNs = 50'000'000ull;
    coalescer.RecordGpuLabel(0x5'0000'1000ull, 1u, kTick, kStartNs);

    BoundaryInputs queued{};
    queued.current_tick = kTick;
    queued.now_ns = kStartNs + 10'000'000ull; // 10 ms > 6 ms window
    queued.recorded_units = 100u;              // < idle_min_units and < max_units
    queued.unsubmitted_gpu_labels = 1u;
    queued.more_queued_submits = 3u;
    queued.is_gpu_idle_fn = [] { return true; };

    const FlushDecision d1 = coalescer.DecideBoundary(queued);
    assert(d1.action == FlushAction::Defer);

    // Once the queue drains (more_queued_submits == 0), expired window flushes.
    queued.more_queued_submits = 0u;
    const FlushDecision d2 = coalescer.DecideBoundary(queued);
    assert(d2.action == FlushAction::FlushNow);
    assert(d2.reason == FlushReason::MaxCoalesceWindow);
}

} // namespace

int main() {
    TestLabelTableOrderingAndCompletion();
    TestLabelTableRingWraparoundZeroAlloc();
    TestCoalesce66SubmissionsPerFrame();
    TestIdleMinUnitsSkipsDriverProbe();
    TestAntiSpinWaitDeadline();
    TestExplicitSyncAlwaysFlushes();
    TestMoreQueuedSubmitsDefersPastWindow();
    std::printf("submit-coalescer-test: all 7 scenarios passed\n");
    return 0;
}
