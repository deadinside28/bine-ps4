// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_MATERIAL_MEMO's key and cache, without a GPU:
//  - with stage A's snapshot the material key hashes the table's descriptor bytes, not the SRT
//    ring address the game rewrites every frame: two draws naming one material through different
//    ring pages give the same flat hash, table hash and bucket, and one byte in the range the
//    descriptors read changes it; a root without a covering snapshot falls back to the old key
//    (the unit test's chunk tracking is off, so the fallback refuses);
//  - the bundle cache holds 1024 four-way sets (4096 materials) and evicts the least recently
//    used way of the set, not the whole table.
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

#include "memory/chunk_epoch.h"
#include "render/v2_material_memo.h"

namespace {

std::array<u8, 256> table{};

std::array<u32, Shader::NUM_USER_DATA_REGS> Flat(u32 root, VAddr address) {
    std::array<u32, Shader::NUM_USER_DATA_REGS> flat{};
    flat[root] = u32(address);
    flat[root + 1] = u32(u64(address) >> 32);
    return flat;
}

void TestStagedKey() {
    for (u32 i = 0; i < table.size(); ++i) {
        table[i] = u8(i + 1);
    }
    const std::array<Vulkan::MaterialTableSpan, 1> spans{
        Vulkan::MaterialTableSpan{3, 0, 0x20, 0x10}};
    const std::array<Vulkan::V2BindTables::StagedTable, 1> staged{
        Vulkan::V2BindTables::StagedTable{3, table.data(), u32(table.size())}};
    // Every image/sampler word lives in the table: only the pointer pair is in the user data.
    constexpr u16 inline_mask = 0;
    constexpr u16 full_mask = u16(1u << 3) | u16(1u << 4);
    constexpr u16 table_mask = u16(1u << 3);
    constexpr u64 pgm = 0xABCDEF;

    // The constant engine moved the table to another ring page between two draws of the same
    // material: the addresses differ, the descriptor bytes do not.
    const auto flat_a = Flat(3, 0x100100000);
    const auto flat_b = Flat(3, 0x100100400);
    u64 flat_a_hash = 0, chunk_a = 0, flat_b_hash = 0, chunk_b = 0;
    assert(Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask, table_mask, spans, flat_a, staged,
                                   flat_a_hash, chunk_a));
    assert(Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask, table_mask, spans, flat_b, staged,
                                   flat_b_hash, chunk_b));
    assert(flat_a_hash == flat_b_hash);
    assert(chunk_a == chunk_b);
    const u64 bucket_a = Vulkan::MaterialBucket(pgm, flat_a_hash, chunk_a);
    assert(bucket_a == Vulkan::MaterialBucket(pgm, flat_b_hash, chunk_b));

    auto cache = std::make_unique<Vulkan::V2MaterialBundleCache>();
    auto& entry = cache->Insert(bucket_a);
    entry.pgm_hash = pgm;
    entry.flat_hash = flat_a_hash;
    entry.chunk_hash = chunk_a;
    assert(cache->Find(bucket_a, pgm, flat_a_hash, chunk_a, 0, 0, 0) != nullptr);
    assert(cache->Find(bucket_a, pgm, flat_b_hash, chunk_b, 0, 0, 0) != nullptr);

    // A byte inside the range the descriptors read: another material, another bucket, a miss.
    table[0x10] ^= 0xFF;
    u64 flat_c_hash = 0, chunk_c = 0;
    assert(Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask, table_mask, spans, flat_b, staged,
                                   flat_c_hash, chunk_c));
    assert(flat_c_hash == flat_a_hash);
    assert(chunk_c != chunk_a);
    const u64 bucket_c = Vulkan::MaterialBucket(pgm, flat_c_hash, chunk_c);
    assert(bucket_c != bucket_a);
    assert(cache->Find(bucket_c, pgm, flat_c_hash, chunk_c, 0, 0, 0) == nullptr);

    // A byte outside it does not change the key: the game rewrites the rest of the page freely.
    table[0x31] ^= 0xFF;
    u64 flat_d_hash = 0, chunk_d = 0;
    assert(Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask, table_mask, spans, flat_b, staged,
                                   flat_d_hash, chunk_d));
    assert(chunk_d == chunk_c);

    // A snapshot that does not cover the range and a root with no snapshot fall back; the test's
    // chunk tracking is off, so the fallback refuses (the normal resolver binds the draw).
    const std::array<Vulkan::V2BindTables::StagedTable, 1> short_staged{
        Vulkan::V2BindTables::StagedTable{3, table.data(), 0x20}};
    u64 unused_flat = 0, unused_chunk = 0;
    assert(!Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask, table_mask, spans, flat_a,
                                    short_staged, unused_flat, unused_chunk));
    assert(!Vulkan::MaterialMemoKey(pgm, inline_mask, full_mask,
                                    u16(table_mask | (1u << 5)), spans, flat_a, staged,
                                    unused_flat, unused_chunk));

    // All image words inline: the flat half covers them, no table half is needed.
    u64 inline_flat = 0, inline_chunk = 0;
    auto flat_inline = Flat(7, 0x40);
    assert(Vulkan::MaterialMemoKey(pgm, u16(1u << 7), u16(1u << 7), 0, {}, flat_inline,
                                   {}, inline_flat, inline_chunk));
    // ... and a change of that word is another material.
    flat_inline[7] = 0x80;
    u64 inline_flat_changed = 0, inline_chunk_changed = 0;
    assert(Vulkan::MaterialMemoKey(pgm, u16(1u << 7), u16(1u << 7), 0, {}, flat_inline,
                                   {}, inline_flat_changed, inline_chunk_changed));
    assert(inline_flat != inline_flat_changed);

    // The fallback key still tells two ring pages apart: the live pointer is all it has.
    u64 fallback_a = 0, fallback_b = 0;
    assert(Vulkan::MaterialFlatHash(pgm, full_mask, flat_a, fallback_a));
    assert(Vulkan::MaterialFlatHash(pgm, full_mask, flat_b, fallback_b));
    assert(fallback_a != fallback_b);
}

void TestStagedKeyHole() {
    // The FD4 layout: S# at 0x00..0x10, per-draw V# pointers at 0x20..0x60, T# at 0x80..0xA0.
    // The V# pointers are rewritten for every object and every frame; they must not reach the
    // material key, or the binder gets a fresh key per draw again (attempt3: 5.6-7.1k distinct
    // keys for ~250 materials).
    std::array<u8, 256> material_table{};
    for (u32 i = 0; i < material_table.size(); ++i) {
        material_table[i] = u8(i ^ 0x5A);
    }
    const std::array<Vulkan::MaterialTableSpan, 2> spans{
        Vulkan::MaterialTableSpan{3, 0, 0x10, 0x00},
        Vulkan::MaterialTableSpan{3, 0, 0x20, 0x80}};
    const std::array<Vulkan::V2BindTables::StagedTable, 1> staged{
        Vulkan::V2BindTables::StagedTable{3, material_table.data(),
                                          u32(material_table.size())}};
    constexpr u16 table_mask = u16(1u << 3);
    constexpr u16 full_mask = u16(1u << 3) | u16(1u << 4);
    constexpr u64 pgm = 0xFD4;
    const auto flat = Flat(3, 0x200000000);
    const auto hash_of = [&] {
        u64 flat_hash = 0, chunk_hash = 0;
        assert(Vulkan::MaterialMemoKey(pgm, 0, full_mask, table_mask, spans, flat, staged,
                                       flat_hash, chunk_hash));
        return std::pair{flat_hash, chunk_hash};
    };

    const auto [flat_a, chunk_a] = hash_of();
    for (u32 i = 0x20; i < 0x60; ++i) {
        material_table[i] ^= 0xFF;
    }
    const auto [flat_b, chunk_b] = hash_of();
    assert(flat_a == flat_b);
    assert(chunk_a == chunk_b); // the dynamic V# words between the spans are not hashed

    material_table[0x84] ^= 0x01; // a T# word the descriptors read
    const auto [flat_c, chunk_c] = hash_of();
    assert(flat_c == flat_a);
    assert(chunk_c != chunk_a);
    // MaterialBucket follows the table half (one set per material, not per ring page).
    assert(Vulkan::MaterialBucket(pgm, flat_a, chunk_a) ==
           Vulkan::MaterialBucket(pgm, flat_b, chunk_b));
    assert(Vulkan::MaterialBucket(pgm, flat_a, chunk_a) !=
           Vulkan::MaterialBucket(pgm, flat_c, chunk_c));
}

void TestBundleCache() {
    static_assert(Vulkan::V2MaterialBundleCache::Sets == 1024);
    static_assert(Vulkan::V2MaterialBundleCache::Ways == 4);
    auto cache = std::make_unique<Vulkan::V2MaterialBundleCache>();
    constexpr u64 chunk = 0x77;
    constexpr u64 state = 0x11;
    constexpr u64 wide = 1;
    constexpr u64 epoch = 2;
    constexpr u64 border = 0x3000;
    const auto fill = [&](u64 bucket) {
        auto& entry = cache->Insert(bucket);
        entry.pgm_hash = 0x1000 + bucket;
        entry.flat_hash = bucket;
        entry.chunk_hash = chunk;
        entry.state_sig = state;
        entry.wide_generation = wide;
        entry.release_epoch = epoch;
        entry.border_base = border;
    };
    for (u64 i = 0; i < Vulkan::V2MaterialBundleCache::Sets * Vulkan::V2MaterialBundleCache::Ways;
         ++i) {
        fill(i);
    }
    for (u64 i = 0; i < Vulkan::V2MaterialBundleCache::Sets * Vulkan::V2MaterialBundleCache::Ways;
         ++i) {
        auto* entry = cache->Find(i, 0x1000 + i, i, chunk, state, epoch, border);
        assert(entry != nullptr && entry->flat_hash == i);
    }
    // Every entry was found above in ascending order: set 0's ways are 0 (oldest), Sets,
    // 2*Sets and 3*Sets. A fifth material in the same set evicts the least recently used one, 0.
    fill(Vulkan::V2MaterialBundleCache::Sets);
    assert(cache->Find(0, 0x1000, 0, chunk, state, epoch, border) == nullptr);
    assert(cache->Find(Vulkan::V2MaterialBundleCache::Sets,
                       0x1000 + Vulkan::V2MaterialBundleCache::Sets,
                       Vulkan::V2MaterialBundleCache::Sets, chunk, state, epoch, border) != nullptr);
}

} // namespace

namespace BbMem::ChunkEpoch {

// This test has no runtime and no trap table: the fallback must refuse, the snapshot path must
// not need it.
Mode GetMode() {
    return Mode::Off;
}

bool Trapped(VAddr, u64) {
    return false;
}

} // namespace BbMem::ChunkEpoch

int main() {
    TestStagedKey();
    TestStagedKeyHole();
    TestBundleCache();
    std::printf("v2 material memo: staged key, span hole and bundle cache ok\n");
    return 0;
}
