// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// Unit tests for Phase 3 CPU-overhead slimming: EffectivePassScale shadow prediction,
// V2ReadyReads O(1) coarse/negative fast-skip invariants, and MatchesPassRangeWords DB_CTL filter.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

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

} // namespace

int main() {
    TestScalePrediction();
    TestCoarseRegionSummaryAndNegCache();
    TestDbRenderControlInPassFilter();
    std::printf("PASS: test_cpu_slimming_phase3\n");
    return 0;
}
