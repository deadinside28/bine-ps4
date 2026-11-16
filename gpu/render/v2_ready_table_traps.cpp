// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_table_traps.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>

#include <x86intrin.h>

#include "bblayer_write_traps.h"
#include "memory/chunk_epoch.h"
#include "render/rasterizer.h"
#include "shim/bb_env.h"
#include "shim/bbport_copy.h"
#include "shim/bbport_threads.h"
#include "shim/bbport_toggles.h"

namespace Vulkan::V2ReadyTableTraps {
namespace {

using BbLayer::WriteTraps::Table;

constexpr u64 kChunk = u64{1} << BbMem::ChunkEpoch::Shift;
constexpr u64 kPage = 4096;
/// BB_V2_READY_TRAP_PAGES: a trap waits for and lifts the 4 KiB page the write lands on, not the
/// whole 64 KiB chunk (admission still arms the chunk: ChunksAllTrapped wants every page).
/// The layer's own rule for a block the game may write (SCE_KERNEL_PROT_CPU_WRITE); the trap is
/// the runtime's page protection, on the same mappings.
constexpr int kCpuWrite = 0x2;

extern "C" uint64_t runtime_tsc_frequency(void);
extern "C" int runtime_memory_vma_info(std::uintptr_t address, int* prot, int* type,
                                      std::uintptr_t* end);

std::atomic<u64> g_armed{0}, g_already{0}, g_skipped{0}, g_faults{0}, g_announced{0}, g_lifts{0},
    g_waits{0}, g_wait_skips{0}, g_wait_cycles{0}, g_lift_cycles{0}, g_arm_cycles{0};

/// BB_V2_READY_TRAP_STATS (diagnostic): how much of a table trap's wait is its 64 KiB granularity.
/// One record per announced write that found a trapped chunk; a page/exact tick of 0 above the
/// chunk tick means the write's own bytes (or page) are read by no queued Ready draw, so a finer
/// guard would not have waited for the newest tick at all.
struct Attribution {
    std::atomic<u64> calls{0}, chunk_hit{0}, page_hit{0}, exact_hit{0};
    std::atomic<u64> chunk_cycles{0}, page_cycles{0}, exact_cycles{0};
    std::atomic<u64> depth_ticks{0}, depth_calls{0};
    /// Per guest thread: the wait cost of the trap path (BB_V2_READY_TRAP_STATS only).
    struct Thread {
        pthread_t id{};
        char name[24]{};
        std::atomic<u64> calls{0};
        std::atomic<u64> cycles{0};
    };
    std::array<Thread, 16> threads;
    std::atomic<u32> thread_count{0};
    std::mutex thread_mutex;
};

Attribution& GetAttribution() {
    static Attribution* attribution = new Attribution;
    return *attribution;
}

[[nodiscard]] bool AttributionEnabled() {
    static const bool enabled = bb_env_on("BB_V2_READY_TRAP_STATS") != 0;
    return enabled;
}

void NoteThreadWait(u64 cycles) noexcept {
    Attribution& a = GetAttribution();
    const pthread_t self = pthread_self();
    u32 count = a.thread_count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < count; ++i) {
        if (pthread_equal(a.threads[i].id, self)) {
            a.threads[i].calls.fetch_add(1, std::memory_order_relaxed);
            a.threads[i].cycles.fetch_add(cycles, std::memory_order_relaxed);
            return;
        }
    }
    std::scoped_lock lk{a.thread_mutex};
    count = a.thread_count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < count; ++i) {
        if (pthread_equal(a.threads[i].id, self)) {
            a.threads[i].calls.fetch_add(1, std::memory_order_relaxed);
            a.threads[i].cycles.fetch_add(cycles, std::memory_order_relaxed);
            return;
        }
    }
    if (count >= a.threads.size()) {
        return;
    }
    a.threads[count].id = self;
    pthread_getname_np(self, a.threads[count].name, sizeof(a.threads[count].name));
    a.threads[count].calls.fetch_add(1, std::memory_order_relaxed);
    a.threads[count].cycles.fetch_add(cycles, std::memory_order_relaxed);
    a.thread_count.store(count + 1, std::memory_order_release);
}

[[nodiscard]] bool PageGuard() {
    static const bool enabled = bb_env_on("BB_V2_READY_TRAP_PAGES") != 0;
    return enabled;
}

[[nodiscard]] bool ChunkTrapped(VAddr base) noexcept {
    return (BbLayer::WriteTraps::Reasons(base) & Table) != 0;
}

/// Every page of the chunk carries the Table reason (an arm over the chunk is then a no-op).
[[nodiscard]] bool ChunkFullyTrapped(VAddr base) noexcept {
    for (u64 page = base; page < base + kChunk; page += kPage) {
        if ((BbLayer::WriteTraps::Reasons(page) & Table) == 0) {
            return false;
        }
    }
    return true;
}

/// The whole chunk in one writable mapping: a chunk with an unmapped or read-only page would fault
/// on the game's write with no owner that could lift it.
[[nodiscard]] bool ChunkWritable(VAddr base) noexcept {
    int prot = 0, type = -1;
    uintptr_t end = 0;
    return runtime_memory_vma_info(base, &prot, &type, &end) && (prot & kCpuWrite) != 0 &&
           end >= base + kChunk;
}

void ArmChunk(VAddr base) noexcept {
    if (base >= BbMem::ChunkEpoch::Limit || BbMem::ChunkEpoch::Limit - base < kChunk) {
        g_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if ((PageGuard() ? ChunkFullyTrapped(base) : ChunkTrapped(base))) {
        g_already.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!ChunkWritable(base)) {
        g_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 start = __rdtsc();
    BbLayer::WriteTraps::Set(base, kChunk, Table, true);
    g_arm_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
    g_armed.fetch_add(1, std::memory_order_relaxed);
}

void LiftRange(VAddr base, u64 size) noexcept {
    const u64 start = __rdtsc();
    BbLayer::WriteTraps::Set(base, size, Table, false); // the runtime bumps the chunk's epoch
    g_lift_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
    g_lifts.fetch_add(1, std::memory_order_relaxed);
}

void LiftChunk(VAddr base) noexcept {
    LiftRange(base, kChunk);
}

/// The write is about to land (a fault, or an announced copy): every queued Ready draw whose
/// recorded reads touch the chunk must have run. On the GPU side threads and its helper threads
/// (Vulkan recording, guest copy: the submissions wait for them) the write's own ordering waited
/// already, and waiting there could hold the GPU that must run those draws. A speculative reader
/// recovers at its own jump point instead of waiting. A guest thread must not submit the draws
/// itself (its Record would race stage B's chunk): it asks the producer for the submission and
/// waits for it without a timeout (v2_ready_reads.cpp).
void WaitReads(Rasterizer& rasterizer, VAddr address, u64 size) noexcept {
    if (rasterizer.IsGpuSideThread() || BbThreads::gpu_side_helper || BbCopy::OnCopyThread() ||
        runtime_fault_recover != nullptr) {
        g_wait_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // BB_V2_READY_NO_WAIT (diagnostic, unsafe): the upper bound of removing every table wait.
    static const bool no_wait = bb_env_on("BB_V2_READY_NO_WAIT") != 0;
    if (no_wait) {
        g_wait_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 start = __rdtsc();
    rasterizer.WaitForReadyReadsOfNoSubmit(address, size);
    const u64 cycles = __rdtsc() - start;
    g_wait_cycles.fetch_add(cycles, std::memory_order_relaxed);
    g_waits.fetch_add(1, std::memory_order_relaxed);
    if (AttributionEnabled()) {
        NoteThreadWait(cycles);
    }
}

struct Window {
    u64 armed = 0, faults = 0, announced = 0, waits = 0;
    bool valid = false;
    std::chrono::steady_clock::time_point last{};
};

Window& GetWindow() {
    static Window window;
    return window;
}

[[nodiscard]] double PerSecond(u64 delta, double seconds) noexcept {
    return seconds > 0.001 ? double(delta) / seconds : 0.0;
}

} // namespace

bool Enabled() {
    static const bool enabled = bb_env_on("BB_V2_READY_TRAP_TABLES");
    return enabled;
}

void Arm(VAddr address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    const VAddr end = address + size; // callers pass the 4-byte SRT word; no wrap below 2^40
    for (u64 chunk = address >> BbMem::ChunkEpoch::Shift;
         chunk <= (end - 1) >> BbMem::ChunkEpoch::Shift; ++chunk) {
        ArmChunk(chunk << BbMem::ChunkEpoch::Shift);
    }
}

bool OnFault(Rasterizer& rasterizer, VAddr address) {
    if (!Enabled() || (BbLayer::WriteTraps::Reasons(address) & Table) == 0) {
        return false;
    }
    if (PageGuard()) {
        // The faulting store touches this page only (a store crossing a boundary faults again on
        // the next page): wait for the reads of this page, then let just it go. The other pages
        // stay trapped; the next arm restores this one when a draw needs the chunk.
        const VAddr page = address & ~(kPage - 1);
        g_faults.fetch_add(1, std::memory_order_relaxed);
        WaitReads(rasterizer, page, kPage);
        LiftRange(page, kPage);
        return true;
    }
    const VAddr base = address & ~(kChunk - 1);
    g_faults.fetch_add(1, std::memory_order_relaxed);
    WaitReads(rasterizer, base, kChunk);
    LiftChunk(base);
    return true;
}

void BeforeAnnouncedWrite(Rasterizer& rasterizer, VAddr address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    const VAddr end = address + size;
    const bool stats = AttributionEnabled();
    if (PageGuard()) {
        // One wait and one lift per 4 KiB page the write lands on: a table write the queued draws
        // do not read (they read another page of the same chunk) does not wait at all.
        const bool page_stats = stats;
        for (u64 page = address & ~(kPage - 1); page < end; page += kPage) {
            if ((BbLayer::WriteTraps::Reasons(page) & Table) == 0) {
                continue;
            }
            if (page_stats) {
                const VAddr lo = std::max(address, page);
                const VAddr hi = std::min(end, page + kPage);
                u64 chunk_tick = 0, page_tick = 0, exact_tick = 0, recording = 0, done = 0;
                rasterizer.ReadyReadAttribution(lo, hi - lo, &chunk_tick, &page_tick, &exact_tick,
                                                &recording, &done);
                Attribution& a = GetAttribution();
                a.calls.fetch_add(1, std::memory_order_relaxed);
                if (chunk_tick != 0) {
                    a.chunk_hit.fetch_add(1, std::memory_order_relaxed);
                    if (recording > done) {
                        a.depth_ticks.fetch_add(recording - done, std::memory_order_relaxed);
                        a.depth_calls.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (page_tick != 0) {
                    a.page_hit.fetch_add(1, std::memory_order_relaxed);
                }
                if (exact_tick != 0) {
                    a.exact_hit.fetch_add(1, std::memory_order_relaxed);
                }
            }
            g_announced.fetch_add(1, std::memory_order_relaxed);
            WaitReads(rasterizer, page, kPage);
            LiftRange(page, kPage);
        }
        return;
    }
    for (u64 chunk = address >> BbMem::ChunkEpoch::Shift;
         chunk <= (end - 1) >> BbMem::ChunkEpoch::Shift; ++chunk) {
        const VAddr base = chunk << BbMem::ChunkEpoch::Shift;
        if (!ChunkTrapped(base)) {
            continue;
        }
        if (stats) {
            // The write's own part of the chunk: what a page-granular guard would have to cover.
            const VAddr lo = std::max(address, base);
            const VAddr hi = std::min(end, base + kChunk);
            u64 chunk_tick = 0, page_tick = 0, exact_tick = 0, recording = 0, done = 0;
            rasterizer.ReadyReadAttribution(lo, hi - lo, &chunk_tick, &page_tick, &exact_tick,
                                            &recording, &done);
            Attribution& a = GetAttribution();
            a.calls.fetch_add(1, std::memory_order_relaxed);
            if (chunk_tick != 0) {
                a.chunk_hit.fetch_add(1, std::memory_order_relaxed);
                if (recording > done) {
                    a.depth_ticks.fetch_add(recording - done, std::memory_order_relaxed);
                    a.depth_calls.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (page_tick != 0) {
                a.page_hit.fetch_add(1, std::memory_order_relaxed);
            }
            if (exact_tick != 0) {
                a.exact_hit.fetch_add(1, std::memory_order_relaxed);
            }
        }
        g_announced.fetch_add(1, std::memory_order_relaxed);
        WaitReads(rasterizer, base, kChunk);
        LiftChunk(base);
    }
}

Summary GetSummary() {
    return Summary{
        .armed = g_armed.load(std::memory_order_relaxed),
        .already = g_already.load(std::memory_order_relaxed),
        .skipped = g_skipped.load(std::memory_order_relaxed),
        .faults = g_faults.load(std::memory_order_relaxed),
        .announced = g_announced.load(std::memory_order_relaxed),
        .lifts = g_lifts.load(std::memory_order_relaxed),
        .waits = g_waits.load(std::memory_order_relaxed),
        .wait_skips = g_wait_skips.load(std::memory_order_relaxed),
        .wait_cycles = g_wait_cycles.load(std::memory_order_relaxed),
        .lift_cycles = g_lift_cycles.load(std::memory_order_relaxed),
        .arm_cycles = g_arm_cycles.load(std::memory_order_relaxed),
    };
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const Summary s = GetSummary();
    Window& window = GetWindow();
    const auto now = std::chrono::steady_clock::now();
    const double seconds =
        window.valid ? std::chrono::duration<double>(now - window.last).count() : 0.0;
    const u64 armed = s.armed - window.armed;
    const u64 faults = s.faults - window.faults;
    const u64 announced = s.announced - window.announced;
    const u64 waits = s.waits - window.waits;
    window = Window{.armed = s.armed, .faults = s.faults, .announced = s.announced,
                    .waits = s.waits, .valid = true, .last = now};
    const double hz = double(std::max<u64>(1, runtime_tsc_frequency()));
    const auto us_per = [hz](u64 cycles, u64 calls) {
        return calls == 0 ? 0.0 : double(cycles) * 1e6 / hz / double(calls);
    };
    std::printf("BbGnmReadyTableTraps: arm=%llu (+%llu, %.1f/s) already=%llu skipped=%llu "
                "faults=%llu (+%llu, %.1f/s) announced=%llu (+%llu) lifts=%llu waits=%llu (+%llu, "
                "skipped=%llu); cost us: arm=%.2f wait=%.2f lift=%.2f\n",
                (unsigned long long)s.armed, (unsigned long long)armed, PerSecond(armed, seconds),
                (unsigned long long)s.already, (unsigned long long)s.skipped,
                (unsigned long long)s.faults, (unsigned long long)faults,
                PerSecond(faults, seconds), (unsigned long long)s.announced,
                (unsigned long long)announced, (unsigned long long)s.lifts,
                (unsigned long long)s.waits, (unsigned long long)waits,
                (unsigned long long)s.wait_skips,
                us_per(s.arm_cycles, s.armed), us_per(s.wait_cycles, s.waits),
                us_per(s.lift_cycles, s.lifts));
    if (AttributionEnabled()) {
        Attribution& a = GetAttribution();
        struct Last {
            u64 calls = 0, chunk = 0, page = 0, exact = 0, depth_ticks = 0, depth_calls = 0;
            bool valid = false;
        };
        static Last last;
        const u64 calls = a.calls.load(std::memory_order_relaxed);
        const u64 chunk = a.chunk_hit.load(std::memory_order_relaxed);
        const u64 page = a.page_hit.load(std::memory_order_relaxed);
        const u64 exact = a.exact_hit.load(std::memory_order_relaxed);
        const u64 depth_ticks = a.depth_ticks.load(std::memory_order_relaxed);
        const u64 depth_calls = a.depth_calls.load(std::memory_order_relaxed);
        const auto delta = [](u64 now, u64 before) { return now - before; };
        std::printf("BbGnmReadyTableTraps stats: trapped-chunk writes %.0f/s, chunk overlap %.0f/s, "
                    "page overlap %.0f/s, exact overlap %.0f/s; depth at chunk hit %.1f ticks; "
                    "by thread:",
                    PerSecond(delta(calls, last.calls), seconds),
                    PerSecond(delta(chunk, last.chunk), seconds),
                    PerSecond(delta(page, last.page), seconds),
                    PerSecond(delta(exact, last.exact), seconds),
                    depth_calls == last.depth_calls
                        ? 0.0
                        : double(delta(depth_ticks, last.depth_ticks)) /
                              double(delta(depth_calls, last.depth_calls)));
        const u32 count = std::min<u32>(a.thread_count.load(std::memory_order_acquire),
                                        u32(a.threads.size()));
        for (u32 i = 0; i < count; ++i) {
            const u64 tcalls = a.threads[i].calls.load(std::memory_order_relaxed);
            const u64 tcycles = a.threads[i].cycles.load(std::memory_order_relaxed);
            std::printf(" %s %.0f/s %.0f us", a.threads[i].name,
                        PerSecond(tcalls, seconds), us_per(tcycles, tcalls));
        }
        std::printf("\n");
        last = Last{.calls = calls, .chunk = chunk, .page = page, .exact = exact,
                    .depth_ticks = depth_ticks, .depth_calls = depth_calls, .valid = true};
    }
}

} // namespace Vulkan::V2ReadyTableTraps
