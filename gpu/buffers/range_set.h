// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: a set of address ranges (half-open, touching ones joined), by address and size.
#pragma once

#include <algorithm>

#include "common/interval_set.h"
#include "common/types.h"

namespace VideoCore {

class RangeSet {
public:
    void Add(VAddr bine_address, u64 bine_size) {
        ranges.Add({bine_address, bine_address + bine_size});
    }
    void Subtract(VAddr bine_address, u64 bine_size) {
        ranges.Subtract(bine_address, bine_address + bine_size);
    }
    void Clear() {
        ranges.Clear();
    }
    /// All of [address, address + size) is in the set (an empty range always is).
    bool Contains(VAddr bine_address, u64 bine_size) const {
        return bine_size == 0 || ranges.Contains(bine_address, bine_address + bine_size);
    }
    bool Intersects(VAddr bine_address, u64 bine_size) const {
        return ranges.Overlaps(bine_address, bine_address + bine_size);
    }
    /// func(start, end) for each range.
    void ForEach(auto&& bine_func) const {
        for (const Interval& bine_range : ranges) {
            bine_func(bine_range.start, bine_range.end);
        }
    }
    /// func(start, end) for each part of [address, address + size) in the set.
    void ForEachInRange(VAddr bine_address, u64 bine_size, auto&& bine_func) const {
        const VAddr bine_end = bine_address + bine_size;
        ranges.ForEachInRange(bine_address, bine_end, [&](const Interval& bine_range) {
            bine_func(std::max<u64>(bine_range.start, bine_address), std::min<u64>(bine_range.end, bine_end));
        });
    }
    /// func(start, size) for each part of [address, address + size) not in the set.
    void ForEachNotInRange(VAddr bine_address, u64 bine_size, auto&& bine_func) const {
        ranges.ForEachGap(bine_address, bine_address + bine_size,
                          [&](u64 bine_start, u64 bine_end) { bine_func(bine_start, bine_end - bine_start); });
    }

private:
    IntervalList<> ranges;
};

} // namespace VideoCore
