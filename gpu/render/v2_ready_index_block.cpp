// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the per-thread whole-stage index block (see the header).
#include "render/v2_ready_index_block.h"

#include <memory>

#include "shim/bb_env.h"

namespace Vulkan::V2Ready {
namespace {

constexpr u32 kSets = 512;
constexpr u32 kWays = 2;

struct Entry {
    u64 pgm_hash = 0;
    IndexBlockKey key{};
    u64 generation = 0;
    u64 last_use = 0;
    u32 epoch = 0;
    u8 used = 0;
    IndexBlockAnswer answer{};
};

// Heap-allocated on first use: a static array would be cut from the guest thread's stack area
// (see PITFALLS, PT_TLS); the pointer is the only static TLS this memo costs.
thread_local std::unique_ptr<Entry[]> tls_entries;
thread_local u64 tls_serial = 0;

[[nodiscard]] u32 Bucket(u64 pgm_hash, const IndexBlockKey& key) noexcept {
    u64 h = pgm_hash ^ (key.flat_hash * 0x9E3779B97F4A7C15ull);
    h ^= key.table_hash * 0xC2B2AE3D27D4EB4Full;
    return u32(h ^ (h >> 29) ^ (h >> 47)) & (kSets - 1u);
}

[[nodiscard]] bool Same(const Entry& entry, u64 pgm_hash, const IndexBlockKey& key) noexcept {
    return entry.used != 0 && entry.pgm_hash == pgm_hash && entry.key == key;
}

} // namespace

bool IndexBlockWanted() noexcept {
    static const bool wanted = bb_env_on("BB_V2_READY_INDEX_BLOCK") != 0;
    return wanted;
}

bool ComputeIndexBlockKey(u64 pgm_hash, bool force_degamma, u16 inline_mask, u16 table_mask,
                          std::span<const MaterialTableSpan> spans, std::span<const u32> flat,
                          IndexBlockKey& out) {
    // The stage's force-degamma changes the spec key the walk derives from the same T# words, so
    // two pipelines over one module must not share a block.
    const u64 seed =
        force_degamma ? (pgm_hash ^ 0x9E3779B97F4A7C15ull) : pgm_hash;
    return MaterialFlatHash(seed, inline_mask, flat, out.flat_hash) &&
           MaterialChunkHash(table_mask, spans, flat, out.table_hash);
}

IndexBlockResult RecallIndexBlock(u64 pgm_hash, const IndexBlockKey& key, u32 epoch,
                                  u64 generation, IndexBlockAnswer& out) noexcept {
    Entry* const entries = tls_entries.get();
    if (entries == nullptr) {
        return IndexBlockResult::Miss;
    }
    Entry* const entry = entries + size_t(u32(Bucket(pgm_hash, key))) * kWays;
    IndexBlockResult result = IndexBlockResult::Miss;
    for (u32 way = 0; way < kWays; ++way) {
        Entry& candidate = entry[way];
        if (!Same(candidate, pgm_hash, key)) {
            continue;
        }
        if (candidate.epoch != epoch) {
            result = IndexBlockResult::StaleEpoch;
            continue;
        }
        if (candidate.generation != generation) {
            result = IndexBlockResult::StaleGeneration;
            continue;
        }
        candidate.last_use = ++tls_serial;
        out = candidate.answer;
        return IndexBlockResult::Hit;
    }
    return result;
}

void RememberIndexBlock(u64 pgm_hash, const IndexBlockKey& key, u32 epoch, u64 generation,
                        const IndexBlockAnswer& answer) noexcept {
    if (!tls_entries) {
        tls_entries = std::make_unique<Entry[]>(size_t(kSets) * kWays);
    }
    Entry* const set = tls_entries.get() + size_t(Bucket(pgm_hash, key)) * kWays;
    Entry* victim = nullptr;
    for (u32 way = 0; way < kWays; ++way) {
        Entry& candidate = set[way];
        if (Same(candidate, pgm_hash, key)) {
            victim = &candidate;
            break;
        }
        if (victim == nullptr || (candidate.used != 0 && candidate.last_use < victim->last_use)) {
            victim = &candidate;
        }
    }
    victim->pgm_hash = pgm_hash;
    victim->key = key;
    victim->epoch = epoch;
    victim->generation = generation;
    victim->answer = answer;
    victim->last_use = ++tls_serial;
    victim->used = 1;
}

void ForgetIndexBlockForTest() noexcept {
    if (tls_entries) {
        for (u32 i = 0; i < kSets * kWays; ++i) {
            tls_entries[i].used = 0;
        }
    }
}

} // namespace Vulkan::V2Ready
