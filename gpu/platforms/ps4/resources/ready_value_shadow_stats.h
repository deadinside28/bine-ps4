// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the counters shared by the Ready by-value registry shadow. All are relaxed atomics:
// the scan may run on the command processor or its async worker, and the report is diagnostic.
#pragma once

#include <array>
#include <atomic>

#include "platform/ps4_core_api.h"
#include "resources/ready_value_epoch.h"

namespace BbResources::ReadyValues {

struct ShadowCounters {
    std::atomic<u64> image_lookups{0};
    std::atomic<u64> image_hits{0};
    std::atomic<u64> image_memo_hits{0};
    std::atomic<u64> image_mismatches{0};
    std::atomic<u64> image_cycles{0};
    std::atomic<u64> image_min_cycles{~u64{0}};

    std::atomic<u64> sampler_lookups{0};
    std::atomic<u64> sampler_hits{0};
    std::atomic<u64> sampler_memo_hits{0};
    std::atomic<u64> sampler_mismatches{0};
    std::atomic<u64> sampler_cycles{0};
    std::atomic<u64> sampler_min_cycles{~u64{0}};

    std::atomic<u64> image_memo_notes{0};
    std::atomic<u64> sampler_memo_notes{0};
    std::atomic<u64> mismatch_lines{0};

    // Why a filled memo was not used. Kept apart from the cycle counters: the writer's per-reason
    // increments must not share a cache line with the numbers it is being judged by.
    alignas(64) std::array<std::atomic<u64>, MemoMissCount> image_memo_miss{};
    alignas(64) std::array<std::atomic<u64>, MemoMissCount> sampler_memo_miss{};
};

inline ShadowCounters& Shadow() {
    static ShadowCounters counters;
    return counters;
}

inline void NoteMin(std::atomic<u64>& min, u64 value) noexcept {
    u64 seen = min.load(std::memory_order_relaxed);
    while (value < seen &&
           !min.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

inline void NoteMemoMiss(std::array<std::atomic<u64>, MemoMissCount>& reasons, u16 mask) noexcept {
    for (u32 bit = 0; bit < MemoMissCount; ++bit) {
        if ((mask & (1u << bit)) != 0) {
            reasons[bit].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

} // namespace BbResources::ReadyValues
