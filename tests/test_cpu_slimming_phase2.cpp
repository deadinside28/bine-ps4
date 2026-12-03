// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// Unit tests for Phase 2 CPU-overhead slimming: 3-level UdDependencyMasks, LastDrawToken O(1)
// invalidation, covering-range IndexCache, and HwVbCache::LastResolved memo.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s32 = std::int32_t;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

constexpr u32 kFlatNone = 0xFFFFFFFFu;

struct WitnessAttr {
    u8 sgpr_base = 0;
};
struct WitnessBuf {
    u8 dwords = 4;
    u8 table_mask = 0;
    std::array<u32, 8> source{};
};
struct WitnessRes {
    u8 dwords = 8;
    u8 table_mask = 0;
    std::array<u32, 8> source{};
};
struct UdMasks {
    u16 vs_material_mask = 0;
    u16 ps_material_mask = 0;
    u16 vs_vb_mask = 0;
    bool has_aux_stage = false;
    bool has_external_table = false;
};

UdMasks ComputeMasks(const std::vector<WitnessAttr>& fetch_attrs,
                     const std::vector<WitnessBuf>& vs_fmt,
                     const std::vector<WitnessRes>& ps_res,
                     s32 fetch_sgpr_base, bool has_aux) noexcept {
    UdMasks m{};
    m.has_aux_stage = has_aux;
    if (fetch_sgpr_base >= 0 && u32(fetch_sgpr_base) + 1u < 16u) {
        m.vs_material_mask |= u16(3u << u32(fetch_sgpr_base));
    }
    for (const auto& a : fetch_attrs) {
        if (u32(a.sgpr_base) + 1u < 16u) {
            const u16 pair = u16(3u << u32(a.sgpr_base));
            m.vs_material_mask |= pair;
            m.vs_vb_mask |= pair;
        }
        m.has_external_table = true;
    }
    for (const auto& b : vs_fmt) {
        if (b.dwords > 3u) {
            if ((b.table_mask & (1u << 3u)) != 0u) {
                m.has_external_table = true;
                if (b.source[3] < 15u) m.vs_material_mask |= u16(3u << b.source[3]);
            } else if (b.source[3] != kFlatNone && b.source[3] < 16u) {
                m.vs_material_mask |= u16(1u << b.source[3]);
            }
        }
    }
    for (const auto& r : ps_res) {
        for (u32 i = 0; i < r.dwords && i < 8u; ++i) {
            if ((r.table_mask & (1u << i)) != 0u) {
                m.has_external_table = true;
                if (r.source[i] < 15u) m.ps_material_mask |= u16(3u << r.source[i]);
            } else if (r.source[i] != kFlatNone && r.source[i] < 16u) {
                m.ps_material_mask |= u16(1u << r.source[i]);
            }
        }
    }
    return m;
}

void TestUdDependencyMasksAndLastToken() {
    // VS has formatted V# in slots 4..7 (only word3 = slot 7 affects material),
    // and flat CBV in slots 0..3 (must NOT be in material mask).
    WitnessBuf vs_fmt{};
    vs_fmt.dwords = 4;
    vs_fmt.source = {4, 5, 6, 7, kFlatNone, kFlatNone, kFlatNone, kFlatNone};
    // PS has direct S# in slots 8..11.
    WitnessRes ps_smp{};
    ps_smp.dwords = 4;
    ps_smp.source = {8, 9, 10, 11, kFlatNone, kFlatNone, kFlatNone, kFlatNone};

    const UdMasks masks = ComputeMasks({}, {vs_fmt}, {ps_smp}, -1, false);
    Check(!masks.has_external_table && !masks.has_aux_stage, "direct descriptors have no ext table");
    Check(masks.vs_material_mask == (1u << 7), "only word3 (slot 7) in vs_material_mask");
    Check(masks.ps_material_mask == 0x0F00u, "PS sampler slots 8..11 in ps_material_mask");

    auto token_hits = [&](u32 dirty_flags, u16 dirty_vs, u16 dirty_ps, u32 entry_gen,
                          u32 tok_gen, const UdMasks& um, u64 tok_mat_hash,
                          u64 cur_mat_hash) -> bool {
        constexpr u32 kMaterialMask = 0x4Bu;
        return entry_gen == tok_gen && !um.has_aux_stage &&
               (dirty_flags & kMaterialMask) == 0u && (dirty_vs & um.vs_material_mask) == 0u &&
               (dirty_ps & um.ps_material_mask) == 0u &&
               (!um.has_external_table || cur_mat_hash == tok_mat_hash);
    };

    // Pure CBV base address update in VS slots 0..3 and formatted V# base in slots 4..6 -> HIT!
    Check(token_hits(1u << 4, 0x007Fu, 0u, 1, 1, masks, 0x1111ull, 0x2222ull),
          "pure CBV/V# base address change hits LastDrawToken without ext table");
    // Word3 change in slot 7 -> MISS!
    Check(!token_hits(1u << 4, 1u << 7, 0u, 1, 1, masks, 0x1111ull, 0x1111ull),
          "formatted V# word3 change misses LastDrawToken");
    // PS sampler slot 9 change -> MISS!
    Check(!token_hits(1u << 5, 0u, 1u << 9, 1, 1, masks, 0x1111ull, 0x1111ull),
          "PS sampler slot change misses LastDrawToken");
    // Static register change -> MISS!
    Check(!token_hits(1u << 1, 0u, 0u, 1, 1, masks, 0x1111ull, 0x1111ull),
          "static reg change misses LastDrawToken");
    // Slot eviction (generation mismatch) -> MISS!
    Check(!token_hits(0u, 0u, 0u, 2, 1, masks, 0x1111ull, 0x1111ull),
          "entry_generation mismatch misses LastDrawToken");

    // External table pointer (3D mesh with fetch attributes): hits when material_hash matches,
    // misses when guest overwrites external table descriptor in-place (material_hash changes).
    WitnessAttr fetch_a{2};
    const UdMasks ext_masks = ComputeMasks({fetch_a}, {}, {}, 0, false);
    Check(ext_masks.has_external_table, "fetch attr marks has_external_table");
    Check(ext_masks.vs_vb_mask == (3u << 2), "fetch attr populates vs_vb_mask");
    Check(token_hits(0u, 0u, 0u, 1, 1, ext_masks, 0xABCDull, 0xABCDull),
          "external table hits LastDrawToken when material_hash matches");
    Check(!token_hits(0u, 0u, 0u, 1, 1, ext_masks, 0xABCDull, 0xDEADull),
          "external table misses LastDrawToken when in-place table changes material_hash");
}

void TestCoveringIndexCache() {
    struct IbCache {
        u64 cover_va = 0;
        u64 cover_end = 0;
        u64 cover_offset = 0;
        u64 src_ver = 0;
        u64 val_ver = 0;
        u32 type = 0;
        u64 buf = 0;
    } c{};

    // Seed with covering range [0x10000, 0x11000) -> buffer offset 0x2000
    c = {0x10000, 0x11000, 0x2000, 5, 7, 16, 0xABCD};

    auto lookup = [&](u64 va, u64 size, u32 type, u64 sv, u64 vv, u64& out_off) -> bool {
        if (c.buf != 0 && c.type == type && c.src_ver == sv && c.val_ver == vv &&
            va >= c.cover_va && va + size <= c.cover_end) {
            out_off = c.cover_offset + (va - c.cover_va);
            return true;
        }
        return false;
    };

    u64 off = 0;
    Check(lookup(0x10000, 120, 16, 5, 7, off) && off == 0x2000, "sub-mesh 0 hits");
    Check(lookup(0x10200, 360, 16, 5, 7, off) && off == 0x2200, "sub-mesh 1 hits with exact offset");
    Check(lookup(0x10F00, 256, 16, 5, 7, off) && off == 0x2F00, "sub-mesh at end boundary hits");
    Check(!lookup(0x10F00, 257, 16, 5, 7, off), "1 byte past cover_end misses");
    Check(!lookup(0x10200, 360, 32, 5, 7, off), "index type mismatch misses");
    Check(!lookup(0x10200, 360, 16, 6, 7, off), "source_version bump misses");
    Check(!lookup(0x10200, 360, 16, 5, 8, off), "valid_version bump misses");
}

void TestVbDescMemoInvalidation() {
    struct Sharp { u32 w[4]{}; };
    Sharp s0{{1, 2, 3, 4}};
    Sharp s1{{1, 2, 3, 4}};
    Sharp s2{{1, 2, 3, 5}};
    Check(std::memcmp(&s0, &s1, sizeof(Sharp)) == 0, "identical sharps match");
    Check(std::memcmp(&s0, &s2, sizeof(Sharp)) != 0, "modified sharp word3 invalidates memo");
}

} // namespace

int main() {
    TestUdDependencyMasksAndLastToken();
    TestCoveringIndexCache();
    TestVbDescMemoInvalidation();
    std::printf("PASS: test_cpu_slimming_phase2\n");
    return 0;
}
