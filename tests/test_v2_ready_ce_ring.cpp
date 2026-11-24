// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_CE_RING: unit tests for CeLiveMap (exact-cover, subrange, partial-overlap
// invalidation, InvalidateRange, segment wraparound & tick tracking).
#include <cstdio>

#include "render/v2_ready_ce_ring.h"

int main() {
    using Vulkan::V2ReadyCeRing::CeLiveMap;
    int failures = 0;
    const auto expect = [&failures](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };

    CeLiveMap map;
    expect(map.Size() == 0, "empty map");

    // Exact-cover and subrange lookup.
    constexpr VAddr kSlot0 = 0x1051837090ull;
    constexpr u64 kSnap0 = 0x2000000000ull;
    map.Insert(kSlot0, 160, 0, kSnap0);
    expect(map.Size() == 1, "one entry inserted");
    expect(map.Lookup(kSlot0, 160, 10) == kSnap0, "exact cover");
    expect(map.Lookup(kSlot0 + 16, 64, 12) == kSnap0 + 16, "subrange cover");
    expect(map.SegmentTick(0) == 12, "segment tick raised to max");
    expect(map.Lookup(kSlot0 + 16, 64, 5) == kSnap0 + 16, "older touch does not lower tick");
    expect(map.SegmentTick(0) == 12, "segment tick preserved");

    // Partial extension past end or before start must miss.
    expect(map.Lookup(kSlot0 + 128, 64, 15) == 0, "past end misses");
    expect(map.Lookup(kSlot0 - 16, 32, 15) == 0, "before start misses");

    // Partial-overlap invalidation on Insert.
    constexpr u64 kSnap1 = 0x3000000000ull;
    map.Insert(kSlot0 + 64, 64, 1, kSnap1);
    expect(map.Size() == 1, "overlapping insert invalidates prior entry");
    expect(map.Lookup(kSlot0, 32, 20) == 0, "old non-overlapping prefix invalidated");
    expect(map.Lookup(kSlot0 + 64, 64, 20) == kSnap1, "new entry hits");
    expect(map.SegmentTick(1) == 20, "new segment tick updated");

    // Non-overlapping entry survives.
    constexpr VAddr kSlot1 = 0x1051837490ull;
    constexpr u64 kSnap2 = 0x4000000000ull;
    map.Insert(kSlot1, 128, 2, kSnap2);
    expect(map.Size() == 2, "disjoint entry added");

    // InvalidateRange removes only overlapping entries.
    map.InvalidateRange(kSlot0 + 120, 16);
    expect(map.Size() == 1, "partial overlap invalidated by InvalidateRange");
    expect(map.Lookup(kSlot0 + 64, 64, 25) == 0, "invalidated entry misses");
    expect(map.Lookup(kSlot1, 128, 25) == kSnap2, "disjoint entry survives");

    // Segment wraparound invalidates entries belonging to recycled segment.
    map.Insert(kSlot0, 64, 3, kSnap0);
    map.TouchActiveSegments(30);
    expect(map.SegmentTick(2) == 30 && map.SegmentTick(3) == 30, "TouchActiveSegments updates all");
    map.InvalidateSegment(2);
    expect(map.Size() == 1, "InvalidateSegment removes only seg 2");
    expect(map.Lookup(kSlot1, 64, 35) == 0, "seg 2 entry removed");
    expect(map.Lookup(kSlot0, 64, 35) == kSnap0, "seg 3 entry kept");

    map.Clear();
    expect(map.Size() == 0, "Clear empties map");

    if (failures == 0) {
        std::printf("PASS: v2_ready_ce_ring\n");
    }
    return failures == 0 ? 0 : 1;
}
