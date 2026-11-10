// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_material_memo.h"

#include <bit>

#include <xxhash.h>

#include "memory/chunk_epoch.h"

namespace Vulkan {

namespace {

constexpr u64 FnvPrime = 1099511628211ull;
constexpr u64 FnvOffset = 1469598103934665603ull;

} // namespace

V2MaterialBundleEntry* V2MaterialBundleCache::Find(u64 bucket, u64 pgm_hash, u64 flat_hash,
                                                   u64 chunk_hash, u64 state_sig,
                                                   u64 wide_generation, u64 release_epoch,
                                                   u64 border_base) {
    auto& set = sets[bucket & (Sets - 1)];
    for (auto& entry : set) {
        if (entry.valid && entry.pgm_hash == pgm_hash && entry.flat_hash == flat_hash &&
            entry.chunk_hash == chunk_hash && entry.state_sig == state_sig &&
            entry.wide_generation == wide_generation && entry.release_epoch == release_epoch &&
            entry.border_base == border_base) {
            entry.last_use = ++serial;
            return &entry;
        }
    }
    return nullptr;
}

V2MaterialBundleEntry& V2MaterialBundleCache::Insert(u64 bucket) {
    auto& set = sets[bucket & (Sets - 1)];
    V2MaterialBundleEntry* victim = &set[0];
    for (auto& entry : set) {
        if (!entry.valid) {
            victim = &entry;
            break;
        }
        if (entry.last_use < victim->last_use) {
            victim = &entry;
        }
    }
    *victim = V2MaterialBundleEntry{};
    victim->valid = true;
    victim->last_use = ++serial;
    return *victim;
}

bool MaterialFlatHash(u64 pgm_hash, u16 mask, std::span<const u32> flat, u64& out) {
    if (flat.size() < 16 && (u32(mask) >> flat.size()) != 0) {
        return false;
    }
    u64 hash = pgm_hash ^ (u64(flat.size()) << 32) ^ mask;
    while (mask != 0) {
        const u32 root = u32(std::countr_zero(mask));
        mask = u16(mask & (mask - 1));
        hash = (hash ^ flat[root]) * FnvPrime;
    }
    out = hash;
    return true;
}

bool MaterialChunkHash(u16 table_mask, const u32* table_min, const u32* table_max,
                       std::span<const u32> flat, u64& out) {
    namespace ChunkEpoch = BbMem::ChunkEpoch;
    // Only a chunk digest under write traps proves that a later table read sees the same words.
    // The global epoch would be correct too, but it changes with unrelated writes and would make
    // every entry a one-frame memo.
    if (ChunkEpoch::GetMode() != ChunkEpoch::Mode::On) {
        return false;
    }
    u64 hash = FnvOffset ^ table_mask;
    while (table_mask != 0) {
        const u32 root = u32(std::countr_zero(table_mask));
        table_mask = u16(table_mask & (table_mask - 1));
        if (root + 1 >= flat.size()) {
            return false;
        }
        const VAddr table =
            (VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32)) & 0xFFFFFFFFFFFFull;
        const u64 first = table_min[root];
        const u64 last = table_max[root];
        if (table == 0 || last <= first) {
            return false;
        }
        const VAddr lo = table + first;
        const VAddr hi = table + last;
        const u64 size = hi - lo;
        if (lo < table || hi < lo || !ChunkEpoch::Covers(lo, size) ||
            !ChunkEpoch::Trapped(lo, size)) {
            return false;
        }
        hash = (hash ^ u64(root)) * FnvPrime;
        hash = (hash ^ table) * FnvPrime;
        hash = (hash ^ first) * FnvPrime;
        hash = (hash ^ size) * FnvPrime;
        hash = (hash ^ ChunkEpoch::Digest(lo, size)) * FnvPrime;
    }
    out = hash;
    return true;
}

bool MaterialStagedHash(u16 table_mask, const u32* table_min, const u32* table_max,
                        std::span<const V2BindTables::StagedTable> staged, u64& out) {
    // Inline image words only: nothing a guest table rewrite could change behind the flat hash.
    if (table_mask == 0) {
        out = FnvOffset;
        return true;
    }
    std::array<const V2BindTables::StagedTable*, Shader::NUM_USER_DATA_REGS> by_root{};
    for (const auto& entry : staged) {
        if (entry.root < by_root.size()) {
            by_root[entry.root] = &entry;
        }
    }
    u64 hash = FnvOffset ^ table_mask;
    u16 remaining = table_mask;
    while (remaining != 0) {
        const u32 root = u32(std::countr_zero(remaining));
        remaining = u16(remaining & (remaining - 1));
        const u64 first = table_min[root];
        const u64 last = table_max[root];
        const V2BindTables::StagedTable* cover = by_root[root];
        if (last <= first || cover == nullptr || cover->size < last) {
            return false;
        }
        const u64 size = last - first;
        // No ring address here: the game moves the table to a new page every frame, and the
        // descriptor bytes are the material's identity. Hashing the address would make every
        // draw a miss.
        hash = (hash ^ u64(root)) * FnvPrime;
        hash = (hash ^ first) * FnvPrime;
        hash = (hash ^ size) * FnvPrime;
        hash ^= XXH3_64bits_withSeed(cover->data + first, size, hash);
    }
    out = hash;
    return true;
}

bool MaterialMemoKey(u64 pgm_hash, u16 inline_flat_mask, u16 full_flat_mask, u16 table_mask,
                     const u32* table_min, const u32* table_max, std::span<const u32> flat,
                     std::span<const V2BindTables::StagedTable> staged, u64& flat_hash,
                     u64& chunk_hash) {
    // Both the bytes and the table identity: with a snapshot of every root, the flat half covers
    // only the inline words (the table pointer is the ring address) and the table half the bytes.
    if (MaterialStagedHash(table_mask, table_min, table_max, staged, chunk_hash)) {
        return MaterialFlatHash(pgm_hash, inline_flat_mask, flat, flat_hash);
    }
    // A root outside stage A's snapshot: the pointer pair is the only identity the live table
    // has, so the old key keeps it in the flat half and a trap-checked digest in the table half.
    return MaterialFlatHash(pgm_hash, full_flat_mask, flat, flat_hash) &&
           MaterialChunkHash(table_mask, table_min, table_max, flat, chunk_hash);
}

} // namespace Vulkan
