// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: a set of disjoint [start, end) ranges kept sorted in one array. An interval type may
// carry data (Backing: memory and offset); it says which neighbours may merge into one interval
// (CanMergeWith) and how to cut a piece out of itself (SubRange). Adding a range over existing
// ones replaces what it covers; touching ranges that may merge are merged.
#pragma once


#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <vector>

#include "common/types.h"

struct Interval {
    u64 start;
    u64 end;

    constexpr Interval SubRange(u64 bine_a, u64 bine_b) const noexcept {
        return Interval{bine_a, bine_b};
    }
    constexpr bool CanMergeWith(const Interval&) const noexcept { return true; }
};

namespace interval_detail {
template <class T>
concept Mergeable = requires(const T& bine_a, const T& bine_b) {
    { bine_a.CanMergeWith(bine_b) } -> std::same_as<bool>;
};
template <class T>
concept SubRangeable = requires(const T& bine_a) { bine_a.SubRange(u64{}, u64{}); };
} // namespace interval_detail

template <class T>
concept IsInterval = std::is_trivially_copyable_v<T> && std::derived_from<T, Interval> &&
                     interval_detail::Mergeable<T> && interval_detail::SubRangeable<T>;

template <IsInterval Item = Interval> class IntervalList {
public:
    using List = std::vector<Item>;
    using iterator = typename List::iterator;
    using const_iterator = typename List::const_iterator;

    const_iterator begin() const noexcept { return intervals.cbegin(); }
    const_iterator end() const noexcept { return intervals.cend(); }
    void Clear() noexcept { intervals.clear(); }
    bool Empty() const noexcept { return intervals.empty(); }
    std::size_t Size() const noexcept { return intervals.size(); }
    void Reserve(std::size_t bine_n) { intervals.reserve(bine_n); }

    /// Puts `value` in, over whatever it covers.
    void Add(Item bine_value) {
        if (bine_value.start >= bine_value.end) [[unlikely]] {
            return;
        }
        // Intervals that overlap it, and the one right after it if it touches.
        const auto bine_first = FirstEndingAfter(bine_value.start);
        const auto bine_last = std::upper_bound(bine_first, intervals.end(), bine_value.end,
                                           [](u64 bine_at, const Item& bine_iv) { return bine_at < bine_iv.start; });
        Item bine_parts[3];
        std::size_t bine_count = 0;
        if (bine_first != bine_last && bine_first->start < bine_value.start) {
            bine_parts[bine_count++] = bine_first->SubRange(bine_first->start, bine_value.start);
        }
        bine_parts[bine_count++] = bine_value;
        if (bine_first != bine_last) {
            const Item& bine_tail = *std::prev(bine_last);
            if (bine_tail.end > bine_value.end) {
                bine_parts[bine_count++] = bine_tail.SubRange(bine_value.end, bine_tail.end);
            }
        }
        const std::size_t bine_at = std::size_t(bine_first - intervals.begin());
        Replace(bine_first, bine_last, bine_parts, bine_count);
        MergeAround(bine_at, bine_count);
    }

    /// Takes [start, end) out (the parts of intervals outside it stay).
    void Subtract(u64 bine_start, u64 bine_end) {
        if (bine_start >= bine_end) [[unlikely]] {
            return;
        }
        const auto bine_first = FirstEndingAfter(bine_start);
        const auto bine_last = std::lower_bound(bine_first, intervals.end(), bine_end,
                                           [](const Item& bine_iv, u64 bine_at) { return bine_iv.start < bine_at; });
        if (bine_first == bine_last) {
            return;
        }
        Item bine_parts[2];
        std::size_t bine_count = 0;
        if (bine_first->start < bine_start) {
            bine_parts[bine_count++] = bine_first->SubRange(bine_first->start, bine_start);
        }
        const Item& bine_tail = *std::prev(bine_last);
        if (bine_tail.end > bine_end) {
            bine_parts[bine_count++] = bine_tail.SubRange(bine_end, bine_tail.end);
        }
        Replace(bine_first, bine_last, bine_parts, bine_count);
    }

    /// The interval holding `addr`, or end().
    const_iterator Find(u64 bine_addr) const {
        const auto bine_it = FirstEndingAfter(bine_addr);
        return bine_it != intervals.end() && bine_it->start <= bine_addr ? bine_it : intervals.end();
    }

    bool Contains(u64 bine_addr) const {
        return Find(bine_addr) != intervals.end();
    }

    /// [start, end) is covered completely (by one interval or touching ones).
    bool Contains(u64 bine_start, u64 bine_end) const {
        if (bine_start >= bine_end) [[unlikely]] {
            return false;
        }
        u64 bine_covered = bine_start;
        for (auto bine_it = FirstEndingAfter(bine_start); bine_it != intervals.end() && bine_it->start <= bine_covered;
             ++bine_it) {
            bine_covered = bine_it->end;
            if (bine_covered >= bine_end) {
                return true;
            }
        }
        return false;
    }

    /// Some of [start, end) is in the set.
    bool Overlaps(u64 bine_start, u64 bine_end) const {
        if (bine_start >= bine_end) [[unlikely]] {
            return false;
        }
        const auto bine_it = FirstEndingAfter(bine_start);
        return bine_it != intervals.end() && bine_it->start < bine_end;
    }

    /// Calls func(gap_start, gap_end) for each part of [start, end) not in the set.
    void ForEachGap(u64 bine_start, u64 bine_end, auto&& bine_func) const {
        if (bine_start >= bine_end) [[unlikely]] {
            return;
        }
        u64 bine_at = bine_start;
        for (auto bine_it = FirstEndingAfter(bine_start); bine_it != intervals.end() && bine_it->start < bine_end; ++bine_it) {
            if (bine_it->start > bine_at) {
                bine_func(bine_at, bine_it->start);
            }
            bine_at = std::max(bine_at, bine_it->end);
        }
        if (bine_at < bine_end) {
            bine_func(bine_at, bine_end);
        }
    }

    /// Calls func(interval) for each interval overlapping [start, end).
    void ForEachInRange(u64 bine_start, u64 bine_end, auto&& bine_func) const {
        if (bine_start >= bine_end) [[unlikely]] {
            return;
        }
        for (auto bine_it = FirstEndingAfter(bine_start); bine_it != intervals.end() && bine_it->start < bine_end; ++bine_it) {
            bine_func(*bine_it);
        }
    }

protected:
    iterator FirstEndingAfter(u64 bine_addr) {
        return std::upper_bound(intervals.begin(), intervals.end(), bine_addr,
                                [](u64 bine_at, const Item& bine_iv) { return bine_at < bine_iv.end; });
    }
    const_iterator FirstEndingAfter(u64 bine_addr) const {
        return std::upper_bound(intervals.begin(), intervals.end(), bine_addr,
                                [](u64 bine_at, const Item& bine_iv) { return bine_at < bine_iv.end; });
    }

    /// [first, last) becomes parts[0, count).
    void Replace(iterator bine_first, iterator bine_last, const Item* bine_parts, std::size_t bine_count) {
        const std::size_t bine_slots = std::size_t(bine_last - bine_first);
        const std::size_t bine_reused = std::min(bine_slots, bine_count);
        std::copy_n(bine_parts, bine_reused, bine_first);
        if (bine_count < bine_slots) {
            intervals.erase(bine_first + bine_count, bine_last);
        } else if (bine_count > bine_slots) {
            intervals.insert(bine_first + bine_slots, bine_parts + bine_slots, bine_parts + bine_count);
        }
    }

    /// Merges touching, mergeable intervals among [at - 1, at + count].
    void MergeAround(std::size_t bine_at, std::size_t bine_count) {
        std::size_t bine_i = bine_at ? bine_at - 1 : 0;
        std::size_t bine_stop = std::min(bine_at + bine_count + 1, intervals.size());
        while (bine_i + 1 < bine_stop) {
            Item& bine_a = intervals[bine_i];
            const Item& bine_b = intervals[bine_i + 1];
            if (bine_a.end == bine_b.start && bine_a.CanMergeWith(bine_b)) {
                bine_a.end = bine_b.end;
                intervals.erase(intervals.begin() + std::ptrdiff_t(bine_i + 1));
                --bine_stop;
            } else {
                ++bine_i;
            }
        }
    }

    List intervals;
};
