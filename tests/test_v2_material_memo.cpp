// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_MATERIAL_MEMO's two data dependences, without a GPU:
//  - the material table hash prefers stage A's snapshot of the SRT root bytes, changes with any
//    byte in the range the descriptors read, ignores bytes outside it, and falls back when a
//    root is not covered (the unit test's chunk tracking is off, so the fallback refuses);
//  - the bundle cache holds 512 two-way sets (1024 materials) and evicts the least recently
//    used way of the set, not the whole table.
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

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

void TestStagedHash() {
    for (u32 i = 0; i < table.size(); ++i) {
        table[i] = u8(i + 1);
    }
    const VAddr address = reinterpret_cast<VAddr>(table.data());
    const auto flat = Flat(3, address);
    std::array<u32, Shader::NUM_USER_DATA_REGS> table_min{};
    std::array<u32, Shader::NUM_USER_DATA_REGS> table_max{};
    table_min[3] = 0x10;
    table_max[3] = 0x30;
    const u16 mask = u16(1u << 3);

    const std::array<Vulkan::V2BindTables::StagedTable, 1> staged{
        Vulkan::V2BindTables::StagedTable{3, table.data(), u32(table.size())}};
    u64 first = 0;
    assert(Vulkan::MaterialStagedOrChunkHash(mask, table_min.data(), table_max.data(), flat,
                                             staged, first));

    // A byte in the range the descriptors read changes the key.
    table[0x10] ^= 0xFF;
    u64 second = 0;
    assert(Vulkan::MaterialStagedOrChunkHash(mask, table_min.data(), table_max.data(), flat,
                                             staged, second));
    assert(first != second);

    // A byte outside the range does not: the game rewrites the rest of the page freely.
    table[0x31] ^= 0xFF;
    u64 third = 0;
    assert(Vulkan::MaterialStagedOrChunkHash(mask, table_min.data(), table_max.data(), flat,
                                             staged, third));
    assert(second == third);

    // A snapshot that does not cover the range, a missing root and a zero table are refused
    // (the fallback's chunk tracking is Off in this test's stub).
    const std::array<Vulkan::V2BindTables::StagedTable, 1> short_staged{
        Vulkan::V2BindTables::StagedTable{3, table.data(), 0x20}};
    u64 unused = 0;
    assert(!Vulkan::MaterialStagedOrChunkHash(mask, table_min.data(), table_max.data(), flat,
                                              short_staged, unused));
    assert(!Vulkan::MaterialStagedOrChunkHash(u16(mask | (1u << 5)),
                                              table_min.data(), table_max.data(), flat, staged,
                                              unused));
    const auto zero_flat = Flat(3, 0);
    assert(!Vulkan::MaterialStagedOrChunkHash(mask, table_min.data(), table_max.data(), zero_flat,
                                              staged, unused));

    // All image words inline: the flat hash covers them, no table half is needed.
    assert(Vulkan::MaterialStagedOrChunkHash(0, table_min.data(), table_max.data(), flat, {},
                                             unused));
}

void TestBundleCache() {
    static_assert(Vulkan::V2MaterialBundleCache::Sets == 512);
    static_assert(Vulkan::V2MaterialBundleCache::Ways == 2);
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
        auto* entry = cache->Find(i, 0x1000 + i, i, chunk, state, wide, epoch, border);
        assert(entry != nullptr && entry->flat_hash == i);
    }
    // Every entry was found above in ascending order: set 0's ways are 0 (older) and 512
    // (newer). A third material in the same set evicts the older one.
    fill(Vulkan::V2MaterialBundleCache::Sets);
    assert(cache->Find(0, 0x1000, 0, chunk, state, wide, epoch, border) == nullptr);
    assert(cache->Find(Vulkan::V2MaterialBundleCache::Sets, 0x1000 + Vulkan::V2MaterialBundleCache::Sets,
                       Vulkan::V2MaterialBundleCache::Sets, chunk, state, wide, epoch,
                       border) != nullptr);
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
    TestStagedHash();
    TestBundleCache();
    std::printf("v2 material memo: staged hash and bundle cache ok\n");
    return 0;
}
