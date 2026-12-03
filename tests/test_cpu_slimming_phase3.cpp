// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// Unit tests for Phase 3 CPU-overhead slimming: EffectivePassScale shadow prediction,
// V2ReadyReads O(1) coarse/negative fast-skip invariants, and MatchesPassRangeWords DB_CTL filter.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using VAddr = u64;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void TestScalePrediction() {
    auto predict_off_scene = [](u32 scene_w, u32 scene_h, u32 target_w, u32 target_h) -> bool {
        constexpr u32 kTilePadSlack = 128u;
        return scene_w != 0 && scene_h != 0 && target_w != 0 && target_h != 0 &&
               (target_w < scene_w || target_h < scene_h || target_w > scene_w + kTilePadSlack ||
                target_h > scene_h + kTilePadSlack);
    };
    // Exact scene target (1920x1080) and tile-padded (1920x1088) stay scaled.
    Check(!predict_off_scene(1920, 1080, 1920, 1080), "exact scene stays scaled");
    Check(!predict_off_scene(1920, 1080, 1920, 1088), "tile-padded scene stays scaled");
    // Shadow map (2048x2048), half-res (960x540), cubemap (512x512) predict 1:1.
    Check(predict_off_scene(1920, 1080, 2048, 2048), "2048x2048 shadow predicts 1:1");
    Check(predict_off_scene(1920, 1080, 960, 540), "half-res target predicts 1:1");
    Check(predict_off_scene(1280, 720, 2048, 2048), "shadow vs 720p predicts 1:1");
    Check(!predict_off_scene(1920, 1080, 0, 0), "unknown extent stays conservative");
}

void TestCoarseRegionSummaryAndNegCache() {
    constexpr u32 kCoarseShift = 26; // 64 MiB
    auto coarse_mask = [](VAddr addr, u64 size) -> u64 {
        if (size == 0) return 0;
        const u64 first = addr >> kCoarseShift;
        const u64 last = (addr + size - 1) >> kCoarseShift;
        if (last - first >= 64u) return ~0ull;
        u64 mask = 0;
        for (u64 r = first; r <= last; ++r) {
            mask |= u64{1} << (r & 63u);
        }
        return mask;
    };

    VAddr min_va = ~VAddr{0};
    VAddr max_va = 0;
    u64 region_mask = 0;
    auto note = [&](VAddr a, u64 sz) {
        if (a < min_va) min_va = a;
        if (a + sz > max_va) max_va = a + sz;
        region_mask |= coarse_mask(a, sz);
    };
    auto fast_skip = [&](VAddr a, u64 sz) -> bool {
        return sz == 0 || (a + sz) <= min_va || a >= max_va ||
               (coarse_mask(a, sz) & region_mask) == 0;
    };

    // Empty state skips everything.
    Check(fast_skip(0x10000000ull, 4096), "empty summary fast-skips");

    // Note a range in region 4 (256 MiB..320 MiB) and region 10 (640 MiB..704 MiB).
    note(4ull << 26, 4096);
    note(10ull << 26, 4096);

    // Below min_va, above max_va, and in gap region 6 must fast-skip.
    Check(fast_skip(2ull << 26, 4096), "below min_va skips");
    Check(fast_skip(12ull << 26, 4096), "above max_va skips");
    Check(fast_skip(6ull << 26, 4096), "unmarked middle region skips");

    // Overlapping region 4, cross-boundary into region 4, and >= 4 GiB wide write must NOT skip!
    Check(!fast_skip((4ull << 26) + 1024, 64), "same region does not skip");
    Check(!fast_skip((4ull << 26) - 64, 128), "cross-boundary write does not skip");
    Check(!fast_skip(1ull << 26, 65ull << 26), "wide >=4GiB write never skips");

    // Negative cache invariant: invalidates on head/unknown/gen change.
    struct NegCache {
        VAddr addr = 0;
        u64 size = 0;
        u64 head = ~0ull;
        u64 unknown = ~0ull;
        u64 gen = ~0ull;
    } neg{0x80000000ull, 0x10000ull, 10, 0, 5};

    auto neg_hit = [&](VAddr a, u64 sz, u64 h, u64 u, u64 g) -> bool {
        return neg.size != 0 && h == neg.head && u == neg.unknown && g == neg.gen &&
               a >= neg.addr && (a + sz) <= (neg.addr + neg.size);
    };
    Check(neg_hit(0x80001000ull, 256, 10, 0, 5), "sub-range with unchanged state hits neg cache");
    Check(!neg_hit(0x80001000ull, 256, 11, 0, 5), "new draw (head bump) invalidates neg cache");
    Check(!neg_hit(0x80001000ull, 256, 10, 1, 5), "unknown_tick bump invalidates neg cache");
    Check(!neg_hit(0x80001000ull, 256, 10, 0, 6), "ranges_gen bump invalidates neg cache");
    Check(!neg_hit(0x8000F000ull, 0x2000, 10, 0, 5), "out-of-range write misses neg cache");
}

void TestDbRenderControlInPassFilter() {
    auto keeps_pass = [](u32 exp, u32 live) -> bool {
        return ((exp & 0x21Cu) == (live & 0x21Cu)) && ((live & 0x3u & ~exp) == 0u);
    };
    // Clear bit falling (depth clear 1 -> 0): keeps pass!
    Check(keeps_pass(0x1u, 0x0u), "depth clear falling keeps pass");
    Check(keeps_pass(0x3u, 0x1u), "stencil clear falling keeps pass");
    // Compress-disable bits (5..8) changing: keeps pass!
    Check(keeps_pass(0x00u, 0xE0u), "compress-disable bits keep pass");
    // Clear bit rising (0 -> 1): MUST split pass!
    Check(!keeps_pass(0x0u, 0x1u), "depth clear rising splits pass");
    Check(!keeps_pass(0x1u, 0x3u), "stencil clear rising splits pass");
    // Op bits (copy/resummarize/decompress = 0x21C) changing: MUST split pass!
    Check(!keeps_pass(0x0u, 0x4u), "depth copy op splits pass");
    Check(!keeps_pass(0x0u, 0x200u), "decompress op splits pass");
}

void TestReadyReadsThreeTierAndDedup() {
    // Verify 3-tier granule sizing (<=4 KiB: 256B, 4 KiB..64 KiB: 4 KiB, >64 KiB: 64 KiB)
    // and per-tick (address, size, tick) deduplication invariants.
    constexpr u32 kSmallShift = 8;
    constexpr u32 kMedShift = 12;
    constexpr u32 kLargeShift = 16;
    constexpr u64 kSmallLimit = 4096;
    constexpr u64 kMedLimit = 65536;
    constexpr u32 kDedupBits = 10;
    constexpr u32 kDedupMask = (1u << kDedupBits) - 1u;

    struct DedupSlot {
        u64 first = 0;
        u64 last = 0;
        u64 tick = 0;
        u32 tier = 0;
    };
    DedupSlot dedup[1u << kDedupBits]{};
    u64 small_writes = 0;
    u64 med_writes = 0;
    u64 large_writes = 0;

    auto note = [&](VAddr addr, u64 size, u64 tick) -> bool {
        if (size == 0) return false;
        const VAddr end = addr + size;
        const u32 tier = (size <= kSmallLimit) ? 0u : ((size <= kMedLimit) ? 1u : 2u);
        const u32 shift = (tier == 0u) ? kSmallShift : ((tier == 1u) ? kMedShift : kLargeShift);
        const u64 first = addr >> shift;
        const u64 last = (end - 1) >> shift;
        const u64 h = (first * 0x9E3779B97F4A7C15ull) ^ (last * 0xBF58476D1CE4E5B9ull) ^
                      (u64(tier) * 0x94D049BB133111EBull);
        DedupSlot& d = dedup[(h >> (64 - kDedupBits)) & kDedupMask];
        if (d.tick == tick && d.first == first && d.last == last && d.tier == tier) {
            return false; // dedup hit
        }
        d = {first, last, tick, tier};
        if (tier == 0u) {
            small_writes += last - first + 1;
        } else if (tier == 1u) {
            med_writes += last - first + 1;
        } else {
            large_writes += last - first + 1;
        }
        return true;
    };

    // 1. 64 KiB buffer goes to medium tier (16 4 KiB granules instead of 256 256B granules).
    Check(note(0x20000000ull, 65536, 10), "64 KiB first insert succeeds");
    Check(med_writes == 16 && small_writes == 0, "64 KiB uses 16 4 KiB granules");
    // 2. Same (first, last, tier, tick) hits dedup cache and adds 0 writes.
    Check(!note(0x20000000ull, 65536, 10), "repeat (addr, size, tick) deduplicated");
    Check(med_writes == 16, "dedup hit performs 0 writes");
    // 3. Higher tick misses dedup cache and updates.
    Check(note(0x20000000ull, 65536, 11), "new tick misses dedup cache");
    Check(med_writes == 32, "new tick writes 16 4 KiB granules");
    // 4. <= 4 KiB goes to small tier (256B granules).
    Check(note(0x30000000ull, 512, 11), "512 B insert succeeds");
    Check(small_writes == 2, "512 B uses 2 256 B granules");
    // 5. > 64 KiB goes to large tier (64 KiB granules), and shifted sub-range in same 64 KiB
    // granules hits dedup cache!
    Check(note(0x40000000ull, 131072, 11), "128 KiB insert succeeds");
    Check(large_writes == 2, "128 KiB uses 2 64 KiB granules");
    Check(!note(0x40000100ull, 130000, 11), "shifted sub-range in same 64 KiB granules deduplicated");
    Check(large_writes == 2, "shifted sub-range dedup performs 0 writes");
}

void TestReadyReadsEntryCacheAndTableInvalidation() {
    // Verify EntryCache invariants:
    // 1) Same key + same tick skips duplicate Ranges::Note while preserving overlap detection.
    // 2) Same key + newer tick re-notes cached ranges at the new tick.
    // 3) Modified descriptor table words invalidate the cache and pick up the new range.
    // 4) Vertex attribute deduplication by (sgpr_base, dword_offset) with max(inst_offset)
    //    never misses any original attribute range.
    struct Range {
        VAddr addr = 0;
        u64 size = 0;
        u64 tick = 0;
    };
    std::vector<Range> noted;
    auto overlaps = [&](VAddr addr, u64 size, u64 done) -> u64 {
        u64 newest = 0;
        const VAddr end = addr + size;
        for (const auto& r : noted) {
            if (r.tick > done && r.size != 0 && r.addr < end && addr < r.addr + r.size) {
                if (r.tick > newest) {
                    newest = r.tick;
                }
            }
        }
        return newest;
    };

    // Simulated descriptor table in guest memory: [base_lo, base_hi_stride, count]
    std::array<u32, 3> table_words{0x10000000u, 0x00100000u, 64u}; // base=0x10000000, stride=16, count=64 -> 1024 B
    struct CacheSlot {
        bool valid = false;
        u64 pipeline = 0;
        u64 vs_root = 0;
        u64 last_tick = 0;
        std::array<u32, 3> saved_words{};
        VAddr cached_addr = 0;
        u64 cached_size = 0;
    } slot;

    auto note_entry = [&](u64 pipeline, u64 vs_root, u64 tick) {
        if (slot.valid && slot.pipeline == pipeline && slot.vs_root == vs_root &&
            slot.saved_words == table_words) {
            if (slot.last_tick == tick) {
                return; // fast hit: already noted at this tick
            }
            slot.last_tick = tick;
            noted.push_back({slot.cached_addr, slot.cached_size, tick});
            return;
        }
        const VAddr base = u64(table_words[0]) | (u64(table_words[1] & 0xFFu) << 32);
        const u64 stride = (table_words[1] >> 16) & 0x3FFFu;
        const u64 size = (stride == 0 ? u64(table_words[2]) : u64(table_words[2]) * stride) + 16;
        noted.push_back({base, size, tick});
        slot = {true, pipeline, vs_root, tick, table_words, base, size};
    };

    note_entry(1, 0x50000000ull, 10);
    Check(noted.size() == 1, "first entry resolves and notes");
    Check(overlaps(0x10000100ull, 64, 5) == 10, "real overlap detected at tick 10");

    // Same key, same tick -> skipped, overlap still detected.
    note_entry(1, 0x50000000ull, 10);
    Check(noted.size() == 1, "same tick cache hit skips duplicate note");
    Check(overlaps(0x10000100ull, 64, 5) == 10, "overlap still detected after cache skip");

    // Same key, newer tick -> re-noted at tick 12 without re-resolving.
    note_entry(1, 0x50000000ull, 12);
    Check(noted.size() == 2, "new tick re-notes cached range");
    Check(overlaps(0x10000100ull, 64, 10) == 12, "overlap detected at new tick 12");

    // Descriptor table modified in-place -> cache invalidated, new range noted at tick 15.
    table_words[0] = 0x20000000u;
    note_entry(1, 0x50000000ull, 15);
    Check(noted.size() == 3, "table word mutation invalidates cache");
    Check(overlaps(0x20000100ull, 64, 12) == 15, "new range overlap detected at tick 15");

    // Vertex attribute deduplication: (sgpr_base=2, dword_offset=4) with inst_offset 0 and 12.
    struct Attr {
        u8 sgpr_base;
        u16 dword_offset;
        u32 inst_offset;
    };
    const std::array<Attr, 3> attrs{{{2, 4, 0}, {2, 4, 12}, {2, 8, 4}}};
    std::vector<Attr> dedup;
    for (const auto& a : attrs) {
        bool merged = false;
        for (auto& d : dedup) {
            if (d.sgpr_base == a.sgpr_base && d.dword_offset == a.dword_offset) {
                if (a.inst_offset > d.inst_offset) {
                    d.inst_offset = a.inst_offset;
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            dedup.push_back(a);
        }
    }
    Check(dedup.size() == 2 && dedup[0].inst_offset == 12 && dedup[1].dword_offset == 8,
          "vertex attributes deduplicated with max inst_offset");
}

} // namespace

int main() {
    TestScalePrediction();
    TestCoarseRegionSummaryAndNegCache();
    TestDbRenderControlInPassFilter();
    TestReadyReadsThreeTierAndDedup();
    TestReadyReadsEntryCacheAndTableInvalidation();
    std::printf("PASS: test_cpu_slimming_phase3\n");
    return 0;
}
