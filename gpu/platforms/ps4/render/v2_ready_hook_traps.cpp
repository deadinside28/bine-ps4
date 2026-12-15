// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_hook_traps.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "render/ready_trap_memo.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"

namespace Vulkan::V2ReadyHookTraps {
namespace {

constexpr u64 kChunk = u64{1} << BinePs4::ChunkEpoch::Shift;
constexpr u64 kAddressMask = 0xFFFFFFFFFFFFull;
/// One table lives inside a 64 KiB chunk; reading past the next chunk is not a table read.
constexpr u64 kMaxSpan = kChunk;
constexpr u32 kCycleSample = 64;

std::atomic<u64> g_requests{0}, g_chunks{0}, g_memo_hits{0}, g_arms{0}, g_clamped{0},
    g_cycles{0};
std::atomic<u64> g_scan_calls{0}, g_scan_unique{0}, g_scan_covered{0}, g_scan_missing{0},
    g_scan_late{0}, g_scan_uncompared{0};
std::atomic<u64> g_before_count{0}, g_before_cycles{0}, g_before_max{0};
std::atomic<u64> g_published_span{0}, g_published_count{0};
/// The shadow's scan window: one run (it does not advance), so the scan counters are session
/// totals. The memo's dedup uses the chunk epoch, not this number.
std::atomic<u32> g_scan_generation{1};
std::atomic<int> g_test_mode{-1};

ReadyTrapMemo g_memo;
ReadyTrapMemo g_scan_memo;

u64 Now() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

/// The chunk's change counter: a lift (fault or announced write) bumps it, so an entry of another
/// epoch is stale. Null when BB_CHUNK_COHERENCE=off: the memo is then bypassed.
bool EpochOf(u64 chunk, u32& epoch) noexcept {
    const auto* const table = BinePs4::ChunkEpoch::Table();
    if (table == nullptr) {
        return false;
    }
    epoch = __atomic_load_n(&table[chunk], __ATOMIC_ACQUIRE);
    return true;
}

Mode ParseMode() noexcept {
    const char* const value = bb_env("BB_V2_READY_TRAP_ON_HOOK");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "off") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(value, "shadow") == 0) {
        return Mode::Shadow;
    }
    if (value[0] == '1') {
        return Mode::On;
    }
    return Mode::Off;
}

void ArmChunk(u64 base) noexcept {
    const u64 chunk = base >> BinePs4::ChunkEpoch::Shift;
    u32 epoch = 0;
    const bool epoch_known = EpochOf(chunk, epoch);
    if (epoch_known) {
        u64 armed = 0;
        if (g_memo.Find(chunk, epoch, ~u64{0}, armed)) {
            g_memo_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    } else if (BinePs4::ChunkEpoch::Trapped(base, kChunk)) {
        // No chunk counters (BB_CHUNK_COHERENCE=off): the protection itself is the memo.
        g_memo_hits.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (const auto* r = BinePs4::Ready(); r && r->traps_arm) {
        r->traps_arm(base, kChunk);
    }
    g_arms.fetch_add(1, std::memory_order_relaxed);
    if (!epoch_known) {
        return;
    }
    // A chunk that is not writable whole stays untrapped; not memoizing it lets a later remap
    // retry, as the scan's per-draw arm would. The check runs on new chunks only.
    if (EpochOf(chunk, epoch) && BinePs4::ChunkEpoch::Trapped(base, kChunk)) {
        g_memo.Store(chunk, epoch, Now());
    }
}

} // namespace

Mode GetMode() noexcept {
    const int forced = g_test_mode.load(std::memory_order_acquire);
    if (forced >= 0) {
        return Mode(forced);
    }
    static const Mode mode = ParseMode();
    return mode;
}

bool ScanArms() noexcept {
    return GetMode() != Mode::On;
}

bool ScanCompares() noexcept {
    return GetMode() == Mode::Shadow;
}

void PublishedRange(u64& bytes, bool& known) noexcept {
    bytes = g_published_span.load(std::memory_order_acquire);
    known = g_published_count.load(std::memory_order_acquire) != 0;
}

void NotePublishedRange(u64 bytes) noexcept {
    u64 seen = g_published_span.load(std::memory_order_relaxed);
    while (seen < bytes &&
           !g_published_span.compare_exchange_weak(seen, bytes, std::memory_order_release,
                                                   std::memory_order_relaxed)) {
    }
    g_published_count.fetch_add(1, std::memory_order_relaxed);
}

void ArmPointer(VAddr address) noexcept {
    const auto* ready = BinePs4::Ready();
    if (GetMode() == Mode::Off || address == 0 || !ready || !ready->traps_enabled ||
        ready->traps_enabled() == 0) {
        return;
    }
    static thread_local u32 sample = 0;
    const bool sampled = (sample++ & (kCycleSample - 1)) == 0;
    const u64 start = sampled ? Now() : 0;
    const u64 pointer = u64(address) & kAddressMask;
    g_requests.fetch_add(1, std::memory_order_relaxed);
    u64 published = 0;
    bool known = false;
    PublishedRange(published, known);
    u64 span = known ? std::max<u64>(published, sizeof(u32)) : kChunk;
    if (span > kMaxSpan) {
        span = kMaxSpan;
        g_clamped.fetch_add(1, std::memory_order_relaxed);
    }
    if (pointer < BinePs4::ChunkEpoch::Limit) {
        // The epoch table has Slots entries: a span crossing the limit would read past it.
        span = std::min<u64>(span, BinePs4::ChunkEpoch::Limit - pointer);
        const u64 first = pointer >> BinePs4::ChunkEpoch::Shift;
        const u64 last = (pointer + span - 1) >> BinePs4::ChunkEpoch::Shift;
        for (u64 chunk = first; chunk <= last; ++chunk) {
            g_chunks.fetch_add(1, std::memory_order_relaxed);
            ArmChunk(chunk << BinePs4::ChunkEpoch::Shift);
        }
    }
    if (sampled) {
        g_cycles.fetch_add((Now() - start) * kCycleSample, std::memory_order_relaxed);
    }
}

void NoteScanArm(VAddr address, u64 size) noexcept {
    if (!ScanCompares() || size == 0) {
        return;
    }
    const u64 pointer = u64(address) & kAddressMask;
    if (pointer >= BinePs4::ChunkEpoch::Limit) {
        return;
    }
    const u64 first = pointer >> BinePs4::ChunkEpoch::Shift;
    const u64 last = (pointer + size - 1) >> BinePs4::ChunkEpoch::Shift;
    const u32 generation = g_scan_generation.load(std::memory_order_relaxed);
    for (u64 chunk = first; chunk <= last; ++chunk) {
        const u64 base = chunk << BinePs4::ChunkEpoch::Shift;
        g_scan_calls.fetch_add(1, std::memory_order_relaxed);
        const u64 now = Now();
        if (g_scan_memo.Scanned(chunk) != generation) {
            g_scan_unique.fetch_add(1, std::memory_order_relaxed);
            g_scan_memo.Store(chunk, 0, now);
            g_scan_memo.NoteScan(chunk, generation);
        }
        u32 epoch = 0;
        if (!EpochOf(chunk, epoch)) {
            g_scan_uncompared.fetch_add(1, std::memory_order_relaxed);
        } else {
            u64 armed = 0;
            if (g_memo.Find(chunk, epoch, ~u64{0}, armed)) {
                if (armed <= now) {
                    g_scan_covered.fetch_add(1, std::memory_order_relaxed);
                    g_before_count.fetch_add(1, std::memory_order_relaxed);
                    g_before_cycles.fetch_add(now - armed, std::memory_order_relaxed);
                    u64 seen = g_before_max.load(std::memory_order_relaxed);
                    while (seen < now - armed &&
                           !g_before_max.compare_exchange_weak(seen, now - armed,
                                                               std::memory_order_relaxed)) {
                    }
                } else {
                    g_scan_late.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                g_scan_missing.fetch_add(1, std::memory_order_relaxed);
            }
        }
        g_memo.NoteScan(chunk, generation);
    }
}

void Report() {
    const Mode mode = GetMode();
    if (mode == Mode::Off) {
        return;
    }
    const u64 requests = g_requests.load(std::memory_order_relaxed);
    const u64 chunks = g_chunks.load(std::memory_order_relaxed);
    const u64 hits = g_memo_hits.load(std::memory_order_relaxed);
    const u64 arms = g_arms.load(std::memory_order_relaxed);
    const u64 cycles = g_cycles.load(std::memory_order_relaxed);
    const u64 clamped = g_clamped.load(std::memory_order_relaxed);
    const u64 scan_calls = g_scan_calls.load(std::memory_order_relaxed);
    const u64 scan_unique = g_scan_unique.load(std::memory_order_relaxed);
    const u64 covered = g_scan_covered.load(std::memory_order_relaxed);
    const u64 missing = g_scan_missing.load(std::memory_order_relaxed);
    const u64 late = g_scan_late.load(std::memory_order_relaxed);
    const u64 uncompared = g_scan_uncompared.load(std::memory_order_relaxed);
    const u64 before_count = g_before_count.load(std::memory_order_relaxed);
    const u64 before_cycles = g_before_cycles.load(std::memory_order_relaxed);
    const u64 before_max = g_before_max.load(std::memory_order_relaxed);
    const u64 span = g_published_span.load(std::memory_order_relaxed);
    const u64 published = g_published_count.load(std::memory_order_relaxed);
    const double hz = double(BinePs4::Host::TscFrequency());
    const auto us = [hz](u64 value, u64 count) {
        return count == 0 ? 0.0 : double(value) * 1e6 / hz / double(count);
    };
    u64 hook_only = 0;
    if (mode == Mode::Shadow) {
        hook_only = g_memo.CountHookOnly(g_scan_generation.load(std::memory_order_relaxed));
    }
    const char* const name =
        mode == Mode::On ? "on" : (mode == Mode::Shadow ? "shadow" : "off");
    std::printf("BbGnmReadyHookTraps: mode=%s setPointer %llu calls, %llu chunk-visits, %llu arms "
                "(%llu memo hits, %.2f us/call), published span %llu B from %llu stages%s",
                name, (unsigned long long)requests, (unsigned long long)chunks,
                (unsigned long long)arms, (unsigned long long)hits, us(cycles, requests),
                (unsigned long long)span, (unsigned long long)published,
                clamped != 0 ? " (clamped to one chunk)" : "");
    if (mode == Mode::Shadow) {
        std::printf("; scan %llu chunk-visits (%llu distinct) covered %llu, hook-missing %llu, "
                    "hook-late %llu, uncompared %llu; hook before scan avg %.2f us max %.2f us "
                    "(n=%llu); hook-only live chunks (never scan-named) %llu",
                    (unsigned long long)scan_calls, (unsigned long long)scan_unique,
                    (unsigned long long)covered, (unsigned long long)missing,
                    (unsigned long long)late, (unsigned long long)uncompared,
                    us(before_cycles, before_count), us(before_max, 1),
                    (unsigned long long)before_count, (unsigned long long)hook_only);
    }
    std::printf("\n");
    if (mode == Mode::On) {
        // The scan's per-draw arm is off: the table summary is the hook's own arm count.
        BineReadyTrapSummary traps{};
        if (const auto* ready = BinePs4::Ready(); ready && ready->traps_get_summary) {
            ready->traps_get_summary(&traps);
        }
        std::printf("  table traps: armed=%llu already=%llu faults=%llu announced=%llu lifts=%llu "
                    "waits=%llu\n",
                    (unsigned long long)traps.armed, (unsigned long long)traps.already,
                    (unsigned long long)traps.faults, (unsigned long long)traps.announced,
                    (unsigned long long)traps.lifts, (unsigned long long)traps.waits);
    }
    std::fflush(stdout);
}

#if defined(BB_READY_HOOK_TRAPS_TEST)
namespace Test {

void Reset() {
    g_requests.store(0, std::memory_order_relaxed);
    g_chunks.store(0, std::memory_order_relaxed);
    g_memo_hits.store(0, std::memory_order_relaxed);
    g_arms.store(0, std::memory_order_relaxed);
    g_clamped.store(0, std::memory_order_relaxed);
    g_cycles.store(0, std::memory_order_relaxed);
    g_scan_calls.store(0, std::memory_order_relaxed);
    g_scan_unique.store(0, std::memory_order_relaxed);
    g_scan_covered.store(0, std::memory_order_relaxed);
    g_scan_missing.store(0, std::memory_order_relaxed);
    g_scan_late.store(0, std::memory_order_relaxed);
    g_scan_uncompared.store(0, std::memory_order_relaxed);
    g_before_count.store(0, std::memory_order_relaxed);
    g_before_cycles.store(0, std::memory_order_relaxed);
    g_before_max.store(0, std::memory_order_relaxed);
    g_published_span.store(0, std::memory_order_relaxed);
    g_published_count.store(0, std::memory_order_relaxed);
    g_scan_generation.store(1, std::memory_order_relaxed);
    g_memo.Reset();
    g_scan_memo.Reset();
}

void SetMode(Mode mode) {
    g_test_mode.store(int(mode), std::memory_order_release);
}

} // namespace Test
#endif

} // namespace Vulkan::V2ReadyHookTraps
