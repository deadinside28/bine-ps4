// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: how often the images over an address range changed — the validity of memoized texture
// lookups (a T# resolves to the same image while nothing was registered or unregistered over
// its memory). One counter per 256 KiB granule (hashed into a fixed table: a collision only
// invalidates more than needed); a range's generation is the sum of its granules' counters,
// which only grow, so it changes whenever any of them does.
//
// It replaces the one registry-wide counter the memos used: any new image anywhere (streaming)
// emptied every texture set (inFAMOUS on a Steam Deck: a third of its set misses).
// BB_RANGE_GENERATIONS=0: the registry-wide counter again.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>

#include "common/types.h"
#include "shim/bb_env.h"

namespace VideoCore {

class RangeGenerations {
public:
    static constexpr u32 GranuleShift = 18;
    /// Ranges over more granules than this (huge images) take the registry-wide counter.
    static constexpr u64 MaxGranules = 64;

    /// The images over [address, address + size) changed (registered, unregistered, their views).
    void Bump(VAddr bine_address, u64 bine_size) {
        wide.fetch_add(1, std::memory_order_relaxed);
        const u64 bine_first = bine_address >> GranuleShift, bine_last = (bine_address + std::max<u64>(bine_size, 1) - 1) >> GranuleShift;
        const u64 bine_count = std::min<u64>(bine_last - bine_first + 1, Counters);
        for (u64 bine_g = bine_first; bine_g < bine_first + bine_count; ++bine_g) {
            counters[Slot(bine_g)].fetch_add(1, std::memory_order_relaxed);
        }
    }

    /// The registry-wide counter bumped on every range generation change.
    [[nodiscard]] u64 Wide() const noexcept {
        return wide.load(std::memory_order_relaxed);
    }

    /// The generation of [address, address + size): equal while no image over it changed.
    [[nodiscard]] u64 Of(VAddr bine_address, u64 bine_size) const {
        if (!Enabled()) {
            return wide.load(std::memory_order_relaxed);
        }
        const u64 bine_first = bine_address >> GranuleShift, bine_last = (bine_address + std::max<u64>(bine_size, 1) - 1) >> GranuleShift;
        if (bine_last - bine_first >= MaxGranules) {
            return wide.load(std::memory_order_relaxed) | (u64{1} << 63);
        }
        u64 bine_sum = 0;
        for (u64 bine_g = bine_first; bine_g <= bine_last; ++bine_g) {
            bine_sum += counters[Slot(bine_g)].load(std::memory_order_relaxed);
        }
        return bine_sum;
    }

    /// Whether a memoized generation of [address, address + size) is still current. Every memo
    /// that stores Of() must compare in this domain, never with the registry-wide counter: the
    /// two only coincide by accident.
    [[nodiscard]] bool Holds(u64 bine_generation, VAddr bine_address, u64 bine_size) const {
        return bine_generation == Of(bine_address, bine_size);
    }

    [[nodiscard]] static bool Enabled() {
        static const bool bine_on = !bb_env_off("BB_RANGE_GENERATIONS");
        return bine_on;
    }

private:
    static constexpr u64 Counters = u64{1} << 14;
    static u64 Slot(u64 bine_granule) {
        return (bine_granule * 0x9E3779B97F4A7C15ull) >> (64 - 14);
    }

    std::array<std::atomic<u32>, Counters> counters{};
    std::atomic<u64> wide{0};
};

} // namespace VideoCore
