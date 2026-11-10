// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: buffer ranges read and written by commands recorded since the last barrier.
// A transfer touching a range written before (or writing one read before) needs a barrier first.
// Per buffer, per kind: sorted disjoint ranges, merged on insert. Draws read constants from
// rings at a new offset each time; the ranges join into one that grows, so lookups stay a short
// binary search however many draws went by.
#pragma once

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Vulkan {

class AccessTracker {
public:
    enum class Kind : u32 { Read, Write };

    /// Whether [first, last] of `resource` overlaps a recorded range of `kind`.
    bool Overlaps(u64 resource, u64 first, u64 last, Kind kind) const {
        const Resource* entry = Find(resource);
        if (!entry) {
            return false;
        }
        const u32 k = u32(kind);
        if (!entry->has_any[k] || last < entry->min_pos[k] || first > entry->max_pos[k]) {
            return false;
        }
        if (!entry->small[k].empty() && OverlapsRange(entry->small[k], first, last)) {
            return true;
        }
        if (!entry->wide[k].empty() && OverlapsRange(entry->wide[k], first, last)) {
            return true;
        }
        const u32 active = entry->used_chunks[k];
        if (active == 0) {
            return false;
        }
        const u64 c0 = first >> ChunkShift;
        const u64 c1 = last >> ChunkShift;
        if (c1 - c0 <= active) {
            for (u64 c = c0; c <= c1; ++c) {
                if (const Ranges* r = entry->FindChunk(k, c)) {
                    if (OverlapsRange(*r, first, last)) {
                        return true;
                    }
                }
            }
            return false;
        }
        for (u32 j = 0; j < active; ++j) {
            const auto& b = entry->chunks[k][j];
            if (b.chunk >= c0 && b.chunk <= c1 && OverlapsRange(b.ranges, first, last)) {
                return true;
            }
        }
        return false;
    }

    /// Records [first, last] of `resource` as accessed for `kind`.
    void Insert(u64 resource, u64 first, u64 last, Kind kind) {
        Resource& r = Get(resource);
        const u32 k = u32(kind);
        if (!r.has_any[k]) {
            r.has_any[k] = true;
            r.min_pos[k] = first;
            r.max_pos[k] = last;
        } else {
            r.min_pos[k] = std::min(r.min_pos[k], first);
            r.max_pos[k] = std::max(r.max_pos[k], last);
        }
        if (r.used_chunks[k] == 0 && r.small[k].size() < SmallThreshold) {
            InsertRange(r.small[k], first, last);
            empty = false;
            return;
        }
        if (r.used_chunks[k] == 0 && !r.small[k].empty()) {
            r.PromoteSmall(k);
        }
        const u64 c0 = first >> ChunkShift;
        const u64 c1 = last >> ChunkShift;
        if (c0 != c1) {
            InsertRange(r.wide[k], first, last);
        } else {
            InsertRange(r.GetChunk(k, c0), first, last);
        }
        empty = false;
    }

    /// Forgets everything (a barrier was recorded); keeps the memory.
    void Clear() {
        if (empty) {
            return;
        }
        for (u32 i = 0; i < used; ++i) {
            resources[i].Clear();
        }
        used = 0;
        last = 0;
        empty = true;
    }

    bool Empty() const {
        return empty;
    }

private:
    static constexpr u32 ChunkShift = 18;    // 256 KiB per chunk bucket
    static constexpr size_t SmallThreshold = 32; // flat L1 vector before promoting to buckets

    struct Range {
        u64 first;
        u64 last; ///< inclusive
    };
    using Ranges = std::vector<Range>;

    struct BucketStorage {
        u64 chunk = 0;
        Ranges ranges;
    };

    struct IndexEntry {
        u64 key = 0;
        u32 idx = 0;
        u32 gen = 0;
    };

    struct Resource {
        u64 id = 0;
        std::array<u64, 2> min_pos{~0ull, ~0ull};
        std::array<u64, 2> max_pos{0, 0};
        std::array<bool, 2> has_any{false, false};
        std::array<u32, 2> used_chunks{0, 0};
        std::array<u32, 2> gen{1, 1};
        Ranges small[2];
        Ranges wide[2];
        std::array<std::vector<BucketStorage>, 2> chunks;
        std::array<std::vector<IndexEntry>, 2> index;

        static u64 HashChunk(u64 chunk) noexcept {
            u64 h = (chunk + 1) * 0x9E3779B97F4A7C15ull;
            return h ^ (h >> 32);
        }

        const Ranges* FindChunk(u32 k, u64 chunk) const noexcept {
            const auto& tab = index[k];
            if (tab.empty()) {
                return nullptr;
            }
            const u32 cur_gen = gen[k];
            const u64 key = chunk + 1;
            const size_t mask = tab.size() - 1;
            for (size_t pos = HashChunk(chunk) & mask;; pos = (pos + 1) & mask) {
                if (tab[pos].gen != cur_gen) {
                    return nullptr;
                }
                if (tab[pos].key == key) {
                    return &chunks[k][tab[pos].idx].ranges;
                }
            }
        }

        void Rehash(u32 k, size_t new_cap) {
            auto& tab = index[k];
            const u32 cur_gen = gen[k];
            tab.assign(new_cap, {});
            const size_t mask = new_cap - 1;
            for (u32 j = 0; j < used_chunks[k]; ++j) {
                const u64 chunk = chunks[k][j].chunk;
                const u64 key = chunk + 1;
                size_t pos = HashChunk(chunk) & mask;
                while (tab[pos].gen == cur_gen) {
                    pos = (pos + 1) & mask;
                }
                tab[pos] = {key, j, cur_gen};
            }
        }

        Ranges& GetChunk(u32 k, u64 chunk) {
            auto& tab = index[k];
            if (tab.empty()) {
                tab.assign(64, {});
            } else if ((size_t(used_chunks[k]) + 1) * 2 >= tab.size()) {
                Rehash(k, tab.size() * 2);
            }
            const u32 cur_gen = gen[k];
            const u64 key = chunk + 1;
            const size_t mask = tab.size() - 1;
            for (size_t pos = HashChunk(chunk) & mask;; pos = (pos + 1) & mask) {
                if (tab[pos].gen != cur_gen) {
                    const u32 idx = used_chunks[k]++;
                    if (idx == chunks[k].size()) {
                        chunks[k].emplace_back();
                    }
                    chunks[k][idx].chunk = chunk;
                    tab[pos] = {key, idx, cur_gen};
                    return chunks[k][idx].ranges;
                }
                if (tab[pos].key == key) {
                    return chunks[k][tab[pos].idx].ranges;
                }
            }
        }

        void PromoteSmall(u32 k) {
            for (const auto& iv : small[k]) {
                const u64 c0 = iv.first >> ChunkShift;
                const u64 c1 = iv.last >> ChunkShift;
                if (c0 != c1) {
                    InsertRange(wide[k], iv.first, iv.last);
                } else {
                    InsertRange(GetChunk(k, c0), iv.first, iv.last);
                }
            }
            small[k].clear();
        }

        void Clear() {
            for (u32 k = 0; k < 2; ++k) {
                small[k].clear();
                wide[k].clear();
                if (used_chunks[k] > 0) {
                    for (u32 j = 0; j < used_chunks[k]; ++j) {
                        chunks[k][j].ranges.clear();
                    }
                    used_chunks[k] = 0;
                    if (++gen[k] == 0) {
                        gen[k] = 1;
                        std::fill(index[k].begin(), index[k].end(), IndexEntry{});
                    }
                }
                has_any[k] = false;
                min_pos[k] = ~0ull;
                max_pos[k] = 0;
            }
        }
    };

    static bool OverlapsRange(const Ranges& ranges, u64 first, u64 last) {
        // The first range ending at or after `first`: the only one that can overlap first.
        const auto it = std::ranges::lower_bound(ranges, first, {}, &Range::last);
        return it != ranges.end() && it->first <= last;
    }

    static void InsertRange(Ranges& ranges, u64 first, u64 last) {
        // Ranges touching [first, last] (overlapping or adjacent) merge into it.
        const u64 reach = first == 0 ? 0 : first - 1;
        auto begin = std::ranges::lower_bound(ranges, reach, {}, &Range::last);
        if (begin != ranges.end() && begin->first <= first && begin->last >= last) {
            return; // already covered: the common case for draws re-binding a range
        }
        const u64 after = last == ~u64{0} ? last : last + 1;
        auto end = begin;
        while (end != ranges.end() && end->first <= after) {
            first = std::min(first, end->first);
            last = std::max(last, end->last);
            ++end;
        }
        if (begin == end) {
            ranges.insert(begin, Range{first, last});
            return;
        }
        *begin = Range{first, last};
        ranges.erase(begin + 1, end);
    }

    const Resource* Find(u64 id) const {
        if (used && resources[last].id == id) {
            return &resources[last];
        }
        for (u32 i = 0; i < used; ++i) {
            if (resources[i].id == id) {
                last = i;
                return &resources[i];
            }
        }
        return nullptr;
    }

    Resource& Get(u64 id) {
        if (const Resource* found = Find(id)) {
            return const_cast<Resource&>(*found);
        }
        if (used == resources.size()) {
            resources.emplace_back();
        }
        last = used++;
        resources[last].id = id;
        return resources[last];
    }

    std::vector<Resource> resources; ///< the first `used` hold this period's buffers
    u32 used = 0;
    mutable u32 last = 0; ///< the entry found last
    bool empty = true;
};

} // namespace Vulkan
