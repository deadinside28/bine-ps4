// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: the buffer cache's statistics and VRAM mirror budget helpers, split out of
// buffer_cache.cpp (buffer_cache_budget.cpp). The hot path notes into them; the cache's other
// parts ask the budget helpers whether a promotion may run.
#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>

#include "bbport_toggles.h"
#include "common/types.h"

namespace VideoCore {

// bbport: BB_BUFFER_STATS=1 — how buffer bindings reach the GPU, by guest region (256 MiB),
// printed every 5 s: small read-only copies into the stream buffer, arena bindings, and the
// bytes those re-upload after CPU writes. Input for engine-level short paths.
struct BufferStats {
    struct Region {
        u64 stream_count{}, stream_bytes{}, arena_count{}, arena_bytes{}, upload_bytes{};
    };
    std::map<u64, Region> regions;
    /// Hot window: frame of the last binding per 64 KiB block, and the distribution of the
    /// frames between uses (1, 2, 3, 4, 5-8, 9-16, 17+): the ring's reuse distance.
    std::unordered_map<u64, u64> last_use;
    std::array<u64, 7> reuse{};
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
    u64 calls = 0;
};

BufferStats& Stats();
void NoteHotUse(VAddr address, u32 size);
u64 RegionKey(VAddr address);
/// BB_FRAME_STATS: the binding memo's hits, every 2^20 lookups of a thread.
/// `why`: 0 hit; misses: 1 another binding in the slot (or none), 2 the layer changed, 3 a new
/// second, 4 the CPU marked memory modified.
inline void NoteBindMemo(u32 why) {
    thread_local std::array<u64, 5> counts{};
    thread_local u64 lookups = 0;
    ++counts[why];
    if ((++lookups & 0xFFFFF) != 0) {
        return;
    }
    if (BbStats::enabled) {
        const auto pct = [&](u32 i) { return 100.0 * double(counts[i]) / double(lookups); };
        std::printf("Bind memo: %.1f%% of reading bindings hit; misses: other slot %.1f%%, layer "
                    "%.1f%%, second %.1f%%, CPU writes %.1f%% (%llu same-frame hits)\n",
                    pct(0), pct(1), pct(2), pct(3), pct(4),
                    (unsigned long long)BbStats::bind_memo_frame_hits.load(std::memory_order_relaxed));
    }
    // BB_BIND_MEMO_FAST=verify: the same-frame rule's counters, printed periodically as well as
    // at exit (a run stopped by a signal never reaches the atexit summary).
    static const bool verify = [] {
        const char* value = bb_env("BB_BIND_MEMO_FAST");
        return value && std::strcmp(value, "verify") == 0;
    }();
    if (verify) {
        std::printf("Bind memo fast path verify: %llu same-frame in-place hits checked, %llu "
                    "mismatches\n",
                    (unsigned long long)BbStats::bind_memo_verify_hits.load(std::memory_order_relaxed),
                    (unsigned long long)BbStats::bind_memo_verify_mismatches.load(
                        std::memory_order_relaxed));
    }
    counts = {};
    lookups = 0;
}

bool BufferStatsEnabled();
void PrintBufferStats();

} // namespace VideoCore
