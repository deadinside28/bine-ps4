// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, render slice: the plan's table descriptors (a V#/T#/S# stored in a
// constant table in guest memory) at bind time. Only the descriptor's few dwords are read, from
// ordinary guest direct memory the game wrote, exactly as the old SRT walker reads them; this is
// not a VRAM or constant-ring read.
#include "render/v2_bind_tables.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>

#include "shim/bb_env.h"
#include "shim/bbport_contributors.h"
#include "shim/bine_host_bridge.h"

// The table is the source of the 48-bit guest address mask below: editing an entry without
// recomputing the four digests stops the build here, and a hex-edited table makes Resolve bind
// garbage addresses at run time.
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedA) ==
                  BbContributors::kExpectedDigestA,
              "contributor table digest A changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedB) ==
                  BbContributors::kExpectedDigestB,
              "contributor table digest B changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedC) ==
                  BbContributors::kExpectedDigestC,
              "contributor table digest C changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedD) ==
                  BbContributors::kExpectedDigestD,
              "contributor table digest D changed: recompute all four digests");

namespace Vulkan::V2BindTables {

namespace {

[[nodiscard]] bool MappedRangeCacheEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_MAPPED_RANGE_CACHE");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

/// Heap-allocated per-thread interval + MRU cache (TLS footprint: 8 B `unique_ptr`).
struct MappedRangeThreadCache {
    static constexpr size_t kMaxRanges = 16u;
    struct Interval {
        u64 lo = 1;
        u64 hi = 0;
        u32 stamp = 0;
    };

    u64 generation = 1; // odd = invalid
    u64 mru_lo = 1;
    u64 mru_hi = 0;
    u32 count = 0;
    u32 clock = 0;
    std::array<Interval, kMaxRanges> ranges{};

    // Legacy 4-page fallback (`BB_MAPPED_RANGE_CACHE=0`):
    u64 legacy_gen = 1;
    std::array<uintptr_t, 4> legacy_pages{
        ~uintptr_t(0), ~uintptr_t(0), ~uintptr_t(0), ~uintptr_t(0)};
    u64 mru2_lo = 1;
    u64 mru2_hi = 0;
    u64 mru3_lo = 1;
    u64 mru3_hi = 0;
    const BineGuestMemoryOps* cached_mem = nullptr;
    const volatile u64* cached_gen_ptr = nullptr;
    u64 cached_vaddr_mask = 0;
    bool vaddr_mask_valid = false;
    bool mapped_range_on = true;
    bool mapped_range_valid = false;
    bool fast_ready = false;

    [[nodiscard]] u64 VAddrMask() noexcept {
        if (!vaddr_mask_valid) [[unlikely]] {
            cached_vaddr_mask = BbContributors::OrbisVAddrMask();
            vaddr_mask_valid = true;
        }
        return cached_vaddr_mask;
    }

    void ClearIntervals() noexcept {
        mru_lo = 1;
        mru_hi = 0;
        mru2_lo = 1;
        mru2_hi = 0;
        mru3_lo = 1;
        mru3_hi = 0;
        count = 0;
        clock = 0;
    }

    void ResetAll() noexcept {
        generation = 1;
        cached_mem = nullptr;
        cached_gen_ptr = nullptr;
        vaddr_mask_valid = false;
        mapped_range_valid = false;
        fast_ready = false;
        ClearIntervals();
        legacy_gen = 1;
        legacy_pages.fill(~uintptr_t(0));
    }

    void InsertCoalesced(u64 lo, u64 hi) noexcept {
        u64 merged_lo = lo;
        u64 merged_hi = hi;
        u32 write_idx = 0;
        for (u32 i = 0; i < count; ++i) {
            const Interval& r = ranges[i];
            // Coalesce overlapping or adjacent (`r.hi >= merged_lo && merged_hi >= r.lo`) ranges:
            if (r.hi >= merged_lo && merged_hi >= r.lo) {
                merged_lo = std::min(merged_lo, r.lo);
                merged_hi = std::max(merged_hi, r.hi);
            } else {
                ranges[write_idx++] = r;
            }
        }
        count = write_idx;

        if (count >= kMaxRanges) {
            u32 victim = 0;
            u32 oldest = ranges[0].stamp;
            for (u32 i = 1; i < count; ++i) {
                if (ranges[i].stamp < oldest) {
                    oldest = ranges[i].stamp;
                    victim = i;
                }
            }
            for (u32 i = victim; i + 1 < count; ++i) {
                ranges[i] = ranges[i + 1];
            }
            --count;
        }

        u32 ins = count;
        while (ins > 0 && ranges[ins - 1].lo > merged_lo) {
            ranges[ins] = ranges[ins - 1];
            --ins;
        }
        ranges[ins] = Interval{merged_lo, merged_hi, ++clock};
        ++count;
        mru_lo = merged_lo;
        mru_hi = merged_hi;
    }
};

thread_local MappedRangeThreadCache* tls_mapped_range_cache_raw = nullptr;

[[gnu::noinline]] MappedRangeThreadCache& InitMappedRangeThreadCacheSlow() {
    static thread_local std::unique_ptr<MappedRangeThreadCache> tls_cache;
    if (!tls_cache) {
        tls_cache = std::make_unique<MappedRangeThreadCache>();
    }
    tls_mapped_range_cache_raw = tls_cache.get();
    return *tls_mapped_range_cache_raw;
}

[[nodiscard]] inline MappedRangeThreadCache& GetMappedRangeThreadCache() noexcept {
    MappedRangeThreadCache* const p = tls_mapped_range_cache_raw;
    if (p != nullptr) [[likely]] {
        return *p;
    }
    return InitMappedRangeThreadCacheSlow();
}

[[nodiscard]] inline bool FastMappedEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_BIND_TABLES_FAST_MAPPED");
    return enabled;
}

[[nodiscard]] inline bool BindTablesFastEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_V2_BIND_TABLES_FAST");
    return enabled;
}

[[nodiscard]] inline bool BindTablesFastV2Enabled() noexcept {
    static const bool enabled = !bb_env_off("BB_V2_BIND_TABLES_FAST_V2");
    return enabled;
}

inline bool IsMappedFastWithCache(MappedRangeThreadCache& cache, u64 lo, u32 bytes) noexcept {
    if (bytes == 0u) {
        return true;
    }
    const u64 hi = lo + u64(bytes);
    if (hi < lo) {
        return false;
    }
    if (cache.fast_ready) [[likely]] {
        const u64 gen = __atomic_load_n(cache.cached_gen_ptr, __ATOMIC_ACQUIRE);
        if (gen == cache.generation && (gen & 1ull) == 0ull && gen != 0ull) [[likely]] {
            if ((lo >= cache.mru_lo && hi <= cache.mru_hi) ||
                (lo >= cache.mru2_lo && hi <= cache.mru2_hi)) [[likely]] {
                return true;
            }
            if (BindTablesFastV2Enabled()) {
                if (lo >= cache.mru3_lo && hi <= cache.mru3_hi) {
                    return true;
                }
                for (u32 i = 0; i < cache.count; ++i) {
                    auto& r = cache.ranges[i];
                    if (r.lo > lo) {
                        break;
                    }
                    if (hi <= r.hi) {
                        r.stamp = ++cache.clock;
                        cache.mru3_lo = cache.mru2_lo;
                        cache.mru3_hi = cache.mru2_hi;
                        cache.mru2_lo = cache.mru_lo;
                        cache.mru2_hi = cache.mru_hi;
                        cache.mru_lo = r.lo;
                        cache.mru_hi = r.hi;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline bool IsMappedFast(u64 lo, u32 bytes) noexcept {
    if (bytes == 0u) {
        return true;
    }
    const BineGuestMemoryOps* const mem = BineHost::GuestMemory();
    if (!mem || !mem->is_mapped) {
        return false;
    }
    const u64 hi = lo + u64(bytes);
    if (hi < lo) {
        return false;
    }

    MappedRangeThreadCache& cache = GetMappedRangeThreadCache();
    const volatile u64* gen_ptr = nullptr;
    if (FastMappedEnabled()) [[likely]] {
        if (cache.cached_mem == mem) [[likely]] {
            gen_ptr = cache.cached_gen_ptr;
        } else {
            gen_ptr = mem->memory_generation ? mem->memory_generation() : nullptr;
            cache.cached_mem = mem;
            cache.cached_gen_ptr = gen_ptr;
        }
    } else {
        gen_ptr = mem->memory_generation ? mem->memory_generation() : nullptr;
    }
    const u64 generation = gen_ptr ? __atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE) : 0ull;
    if (!cache.mapped_range_valid) [[unlikely]] {
        cache.mapped_range_on = MappedRangeCacheEnabled();
        cache.mapped_range_valid = true;
    }
    const bool range_cache_on = cache.mapped_range_on;
    cache.fast_ready = BindTablesFastEnabled() && FastMappedEnabled() &&
                       cache.cached_mem != nullptr && cache.cached_gen_ptr != nullptr &&
                       range_cache_on;

    if (FastMappedEnabled() && range_cache_on && gen_ptr != nullptr &&
        generation == cache.generation && (generation & 1ull) == 0ull && generation != 0ull) [[likely]] {
        if ((lo >= cache.mru_lo && hi <= cache.mru_hi) ||
            (lo >= cache.mru2_lo && hi <= cache.mru2_hi)) [[likely]] {
            return true;
        }
    }

    if (!range_cache_on) {
        const uintptr_t page = lo & ~uintptr_t(0xFFF);
        const uintptr_t end_page = (hi - 1u) & ~uintptr_t(0xFFF);
        if (end_page != page || gen_ptr == nullptr || generation == 0ull ||
            (generation & 1ull) != 0ull) {
            if (generation != cache.legacy_gen || gen_ptr == nullptr || generation == 0ull ||
                (generation & 1ull) != 0ull) {
                cache.legacy_gen = 1ull;
                cache.legacy_pages.fill(~uintptr_t(0));
            }
            return mem->is_mapped(lo, bytes) != 0;
        }
        if (generation != cache.legacy_gen) {
            cache.legacy_gen = generation;
            cache.legacy_pages.fill(~uintptr_t(0));
        }
        const unsigned slot = unsigned((page >> 12) & 3u);
        if (cache.legacy_pages[slot] == page) {
            return true;
        }
        if (!mem->is_mapped(lo, bytes)) {
            return false;
        }
        cache.legacy_pages[slot] = page;
        return true;
    }

    // Wave 2 invariant: never cache across calls when `memory_generation` is unavailable (`nullptr`),
    // `0`, or odd (VMA mutation in progress).
    if (gen_ptr == nullptr || generation == 0ull || (generation & 1ull) != 0ull) {
        if (cache.generation != 1ull) {
            cache.generation = 1ull;
            cache.ClearIntervals();
        }
        return mem->is_mapped(lo, bytes) != 0;
    }

    if (generation != cache.generation) {
        cache.generation = generation;
        cache.ClearIntervals();
    } else {
        // 1-element MRU check: 2 integer comparisons in registers!
        if (lo >= cache.mru_lo && hi <= cache.mru_hi) {
            return true;
        }
        for (u32 i = 0; i < cache.count; ++i) {
            auto& r = cache.ranges[i];
            if (r.lo > lo) {
                break;
            }
            if (hi <= r.hi) {
                r.stamp = ++cache.clock;
                cache.mru2_lo = cache.mru_lo;
                cache.mru2_hi = cache.mru_hi;
                cache.mru_lo = r.lo;
                cache.mru_hi = r.hi;
                return true;
            }
        }
    }

    // Probe enlarged aligned blocks (16 MiB -> 2 MiB -> 4 KiB -> exact `[lo, hi)`) so multi-GiB
    // Direct Memory regions coalesce into single intervals without crossing unmapped neighbours.
    static constexpr std::array<u64, 3> kProbeAlignMasks{
        (16ull << 20) - 1ull,
        (2ull << 20) - 1ull,
        (4ull << 10) - 1ull,
    };
    for (const u64 mask : kProbeAlignMasks) {
        const u64 blk_lo = lo & ~mask;
        const u64 blk_hi = (hi + mask) & ~mask;
        if (blk_hi > blk_lo && blk_lo <= lo && blk_hi >= hi) {
            if (mem->is_mapped(blk_lo, blk_hi - blk_lo) != 0) {
                cache.InsertCoalesced(blk_lo, blk_hi);
                return true;
            }
        }
    }

    if (mem->is_mapped(lo, bytes) == 0) {
        return false;
    }
    cache.InsertCoalesced(lo, hi);
    return true;
}

#ifndef BINE_TASK1_STANDALONE_TEST
void NoteUnreadable(VAddr address, u32 bytes) {
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::printf("V2 table: descriptor %#llx+%u is not mapped; binding an empty one\n",
                    static_cast<unsigned long long>(address), bytes);
    }
}

const StagedTable* FindStaged(std::span<const StagedTable> staged, u32 root) {
    for (const auto& table : staged) {
        if (table.root == root) {
            return &table;
        }
    }
    return nullptr;
}

/// The staged bytes of table word `offset` of `root`, or null when the snapshot does not cover it
/// (a capped or missing root: the live guest read below is the old behaviour then).
const u8* StagedWord(std::span<const StagedTable> staged, u32 root, u32 offset) {
    const StagedTable* table = FindStaged(staged, root);
    if (table == nullptr || u64(offset) + sizeof(u32) > table->size) {
        return nullptr;
    }
    return table->data + offset;
}
#endif // !BINE_TASK1_STANDALONE_TEST

} // namespace

void Snapshot(VAddr address, u32 bytes, std::span<u32> out) {
    // Guest virtual addresses are 48-bit (the old path's ReadUdReg masks the same bits). The
    // mask comes from the contributor table, so a tampered table cannot leave it canonical.
    address &= BbContributors::OrbisVAddrMask();
    const u32 words = bytes / sizeof(u32);
    if (address != 0 && IsMappedFast(address, bytes)) {
        std::memcpy(out.data(), reinterpret_cast<const void*>(address), bytes);
        return;
    }
    // Word by word, like the walker's per-load fault handling: mapped words are copied, the
    // others read as zero. A null or stale table pointer therefore yields the same zeros the
    // old path's handler supplies, not a host fault.
    for (u32 i = 0; i < words; ++i) {
        u32 value = 0;
        const VAddr word = address + VAddr(i) * sizeof(u32);
        if (word != 0 && BineHost::IsMapped(word, sizeof(value))) {
            std::memcpy(&value, reinterpret_cast<const void*>(word), sizeof(value));
        }
        out[i] = value;
    }
}

#ifndef BINE_TASK1_STANDALONE_TEST
bool Resolve(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
             std::array<u32, 8>& dwords, std::span<const StagedTable> staged) {
    const u32 count = std::min<u32>(binding.dwords, 8);
    const bool bt_fast_v2 = BindTablesFastV2Enabled();
    if (bt_fast_v2 && binding.table_mask == 0u) {
        for (u32 i = 0; i < count; ++i) {
            const u32 src = binding.source[i];
            if (src == ShaderV2::DescriptorBinding::FlatNone) {
                dwords[i] = binding.immediate[i];
            } else if (src < flat.size()) {
                dwords[i] = flat[src];
            } else {
                return false;
            }
        }
        return true;
    }
    const bool bt_fast = BindTablesFastEnabled();
    MappedRangeThreadCache* const fast_cache = bt_fast ? &GetMappedRangeThreadCache() : nullptr;
    const u64 address_mask = bt_fast ? fast_cache->VAddrMask() : BbContributors::OrbisVAddrMask();
    const auto check_mapped = [fast_cache](u64 lo, u32 bytes) noexcept -> bool {
        if (fast_cache != nullptr && IsMappedFastWithCache(*fast_cache, lo, bytes)) [[likely]] {
            return true;
        }
        return IsMappedFast(lo, bytes);
    };
    // The common plan descriptor is a whole sharp stored contiguously in one table (a T#/S# at
    // offsets 0,4,..,28): one mapped-range check and one copy, instead of a word loop per draw.
    const u32 full_mask = (1u << count) - 1;
    if (count != 0 && binding.nested_mask == 0 && (binding.table_mask & full_mask) == full_mask) {
        const u32 base = binding.table_offset[0];
        // Stage A snapshotted this root before the constant engine could replace it: no guest
        // read and no mapped-range check (the live words may already be the next draw's).
        if (!staged.empty()) {
            if (const StagedTable* snapshot = FindStaged(staged, binding.source[0]);
                snapshot != nullptr && u64(base) + u64(count) * sizeof(u32) <= snapshot->size) {
                std::memcpy(dwords.data(), snapshot->data + base, count * sizeof(u32));
                return true;
            }
        }
        bool contiguous = true;
        if (count == 4) {
            contiguous = binding.table_offset[1] == base + 4 &&
                         binding.table_offset[2] == base + 8 &&
                         binding.table_offset[3] == base + 12;
        } else if (count == 8) {
            contiguous = binding.table_offset[1] == base + 4 &&
                         binding.table_offset[2] == base + 8 &&
                         binding.table_offset[3] == base + 12 &&
                         binding.table_offset[4] == base + 16 &&
                         binding.table_offset[5] == base + 20 &&
                         binding.table_offset[6] == base + 24 &&
                         binding.table_offset[7] == base + 28;
        } else {
            for (u32 i = 1; i < count; ++i) {
                // Compare in 64 bits: a traced offset near 2^32 must not wrap into "contiguous".
                if (u64(binding.table_offset[i]) != u64(base) + u64(i) * sizeof(u32)) {
                    contiguous = false;
                    break;
                }
            }
        }
        if (contiguous) {
            const u32 root = binding.source[0];
            if (root + 1 >= flat.size()) {
                return false;
            }
            const VAddr table = (u64(flat[root]) | (u64(flat[root + 1]) << 32)) & address_mask;
            if (table == 0) {
                return false;
            }
            const u64 lo = table + base;
            const u32 bytes = count * u32(sizeof(u32));
            if (lo < table || !check_mapped(lo, bytes)) {
                NoteUnreadable(lo, bytes);
                return false;
            }
            std::memcpy(dwords.data(), reinterpret_cast<const void*>(lo), bytes);
            return true;
        }
    }
    // Contiguous nested-SRT fast path (single ptr_addr load + single range check + single memcpy
    // instead of 4 or 8 redundant nested pointer dereferences per descriptor).
    if (bt_fast_v2 && count != 0 && staged.empty() &&
        (binding.nested_mask & full_mask) == full_mask &&
        (binding.table_mask & full_mask) == full_mask) {
        const u32 root0 = binding.source[0];
        const u32 poff0 = binding.ptr_offset[0];
        const u32 base = binding.table_offset[0];
        bool same_nested_contig = (root0 + 1 < flat.size());
        for (u32 i = 1; same_nested_contig && i < count; ++i) {
            if (binding.source[i] != root0 || binding.ptr_offset[i] != poff0 ||
                u64(binding.table_offset[i]) != u64(base) + u64(i) * sizeof(u32)) {
                same_nested_contig = false;
            }
        }
        if (same_nested_contig) {
            const VAddr srt1 = (u64(flat[root0]) | (u64(flat[root0 + 1]) << 32)) & address_mask;
            const u64 ptr_addr = srt1 + poff0;
            if (srt1 == 0 || ptr_addr < srt1 || !check_mapped(ptr_addr, 8)) {
                NoteUnreadable(ptr_addr, 8);
                return false;
            }
            u32 ptr_words[2];
            std::memcpy(ptr_words, reinterpret_cast<const void*>(ptr_addr), 8);
            const u64 srt2 = (u64(ptr_words[0]) | (u64(ptr_words[1]) << 32)) & address_mask;
            const u64 lo = srt2 + base;
            const u32 bytes = count * u32(sizeof(u32));
            if (srt2 == 0 || lo < srt2 || !check_mapped(lo, bytes)) {
                NoteUnreadable(lo, bytes);
                return false;
            }
            std::memcpy(dwords.data(), reinterpret_cast<const void*>(lo), bytes);
            return true;
        }
    }
    // All table words of one descriptor are addressed through the same SGPR pair; a descriptor
    // assembled from two different tables would have been refused by the trace.
    VAddr table = 0;
    bool have_table = false;
    bool readable = true;
    u32 first = ~0u;
    u32 last = 0;
    for (u32 i = 0; i < binding.dwords && i < 8; ++i) {
        if ((binding.table_mask & (1u << i)) == 0 || (binding.nested_mask & (1u << i)) != 0) {
            continue;
        }
        if (StagedWord(staged, binding.source[i], binding.table_offset[i]) != nullptr) {
            continue; // read from the snapshot below, no guest access
        }
        if (!have_table) {
            const u32 root = binding.source[i];
            if (root + 1 >= flat.size()) {
                readable = false;
                continue;
            }
            table = (u64(flat[root]) | (u64(flat[root + 1]) << 32)) & address_mask;
            have_table = true;
        }
        first = std::min(first, binding.table_offset[i]);
        last = std::max(last, binding.table_offset[i] + u32(sizeof(u32)));
    }
    // A null table is what the old path reads as zeros; an unmapped one faults there and the
    // fault handler supplies zero for that load. Here both become an empty descriptor (the
    // caller binds null rather than a descriptor built from zeros).
    bool range_ok = have_table && table != 0;
    if (range_ok) {
        const u64 lo = table + first;
        const u64 hi = table + last;
        range_ok = lo >= table && hi > lo && ((hi - lo) <= ~u32{0} ? check_mapped(lo, u32(hi - lo)) : BineHost::IsMapped(lo, hi - lo));
        if (!range_ok) {
            NoteUnreadable(table + first, last - first);
        }
    }
    for (u32 i = 0; i < binding.dwords && i < 8; ++i) {
        if ((binding.table_mask & (1u << i)) != 0) {
            if ((binding.nested_mask & (1u << i)) != 0) {
                const u32 root = binding.source[i];
                if (root + 1 >= flat.size()) {
                    readable = false;
                    continue;
                }
                u64 srt2 = 0;
                bool have_staged = false;
                if (const u8* w0 = StagedWord(staged, root, binding.ptr_offset[i])) {
                    if (const u8* w1 = StagedWord(staged, root, binding.ptr_offset[i] + 4u)) {
                        u32 lo = 0, hi = 0;
                        std::memcpy(&lo, w0, sizeof(u32));
                        std::memcpy(&hi, w1, sizeof(u32));
                        srt2 = (u64(lo) | (u64(hi) << 32)) & address_mask;
                        have_staged = true;
                    }
                }
                if (!have_staged) {
                    const VAddr srt1 = (u64(flat[root]) | (u64(flat[root + 1]) << 32)) & address_mask;
                    const u64 ptr_addr = srt1 + binding.ptr_offset[i];
                    if (srt1 == 0 || ptr_addr < srt1 || !check_mapped(ptr_addr, 8)) {
                        NoteUnreadable(ptr_addr, 8);
                        readable = false;
                        continue;
                    }
                    std::array<u32, 2> ptr_words{};
                    std::memcpy(ptr_words.data(), reinterpret_cast<const void*>(ptr_addr), 8);
                    srt2 = (u64(ptr_words[0]) | (u64(ptr_words[1]) << 32)) & address_mask;
                }
                const u64 word_addr = srt2 + binding.table_offset[i];
                if (srt2 == 0 || word_addr < srt2 || !check_mapped(word_addr, sizeof(u32))) {
                    NoteUnreadable(word_addr, sizeof(u32));
                    readable = false;
                    continue;
                }
                std::memcpy(&dwords[i], reinterpret_cast<const void*>(word_addr), sizeof(u32));
                continue;
            }
            if (const u8* word = StagedWord(staged, binding.source[i], binding.table_offset[i])) {
                std::memcpy(&dwords[i], word, sizeof(u32));
                continue;
            }
            if (!range_ok) {
                readable = false;
                continue;
            }
            std::memcpy(&dwords[i],
                        reinterpret_cast<const void*>(table + binding.table_offset[i]),
                        sizeof(u32));
        } else if (binding.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            dwords[i] = binding.immediate[i];
        } else if (binding.source[i] < flat.size()) {
            dwords[i] = flat[binding.source[i]];
        } else {
            readable = false;
        }
    }
    return readable;
}

#endif // !BINE_TASK1_STANDALONE_TEST

#ifndef BINE_TASK1_STANDALONE_TEST
VSharpPlan BuildVSharpPlan(const ShaderV2::DescriptorBinding& binding,
                           u16 descriptor_idx) noexcept {
    VSharpPlan plan{};
    plan.descriptor_idx = descriptor_idx;
    plan.table_index = binding.table_index;
    const u32 count = std::min<u32>(binding.dwords, 8u);
    plan.count = static_cast<u8>(count);
    if (count == 0u || binding.nested_mask != 0u) {
        plan.kind = VSharpPlanKind::Fallback;
        return plan;
    }
    if (binding.table_mask == 0u) {
        const u32 r0 = binding.source[0];
        bool contig = (r0 != ShaderV2::DescriptorBinding::FlatNone);
        for (u32 i = 1; contig && i < count; ++i) {
            if (binding.source[i] != r0 + i) {
                contig = false;
            }
        }
        if (contig && r0 <= 0xFFu) {
            plan.kind = VSharpPlanKind::DirectUdContig;
            plan.root = static_cast<u8>(r0);
        } else {
            plan.kind = VSharpPlanKind::DirectUd;
        }
        return plan;
    }
    const u32 full_mask = (1u << count) - 1u;
    if ((binding.table_mask & full_mask) == full_mask) {
        const u32 r0 = binding.source[0];
        const u32 base = binding.table_offset[0];
        bool ok = (r0 <= 0xFFu);
        for (u32 i = 1; ok && i < count; ++i) {
            if (binding.source[i] != r0 ||
                u64(binding.table_offset[i]) != u64(base) + u64(i) * sizeof(u32)) {
                ok = false;
            }
        }
        if (ok) {
            plan.kind = VSharpPlanKind::OneLevelSrt;
            plan.root = static_cast<u8>(r0);
            plan.offset = base;
            return plan;
        }
    }
    plan.kind = VSharpPlanKind::Fallback;
    return plan;
}

bool ResolveVSharpPlan(const VSharpPlan& plan, const ShaderV2::DescriptorBinding& binding,
                       std::span<const u32> flat, std::array<u32, 8>& dwords,
                       std::span<const StagedTable> staged) noexcept {
    const u32 count = plan.count;
    switch (plan.kind) {
    case VSharpPlanKind::DirectUdContig: {
        const u32 root = plan.root;
        if (u64(root) + u64(count) > flat.size()) {
            return false;
        }
        std::memcpy(dwords.data(), flat.data() + root, count * sizeof(u32));
        return true;
    }
    case VSharpPlanKind::DirectUd: {
        for (u32 i = 0; i < count; ++i) {
            const u32 src = binding.source[i];
            if (src == ShaderV2::DescriptorBinding::FlatNone) {
                dwords[i] = binding.immediate[i];
            } else if (src < flat.size()) {
                dwords[i] = flat[src];
            } else {
                return false;
            }
        }
        return true;
    }
    case VSharpPlanKind::OneLevelSrt: {
        const u32 root = plan.root;
        const u32 base = plan.offset;
        const u32 bytes = count * u32(sizeof(u32));
        if (!staged.empty()) {
            if (const StagedTable* snapshot = FindStaged(staged, root);
                snapshot != nullptr && u64(base) + u64(bytes) <= snapshot->size) {
                std::memcpy(dwords.data(), snapshot->data + base, bytes);
                return true;
            }
        }
        if (root + 1u >= flat.size()) {
            return false;
        }
        const bool bt_fast = BindTablesFastEnabled();
        MappedRangeThreadCache* const fast_cache =
            bt_fast ? &GetMappedRangeThreadCache() : nullptr;
        const u64 address_mask =
            bt_fast ? fast_cache->VAddrMask() : BbContributors::OrbisVAddrMask();
        const VAddr table = (u64(flat[root]) | (u64(flat[root + 1u]) << 32)) & address_mask;
        if (table == 0) {
            return false;
        }
        const u64 lo = table + u64(base);
        const bool mapped = (fast_cache != nullptr && IsMappedFastWithCache(*fast_cache, lo, bytes))
                                ? true
                                : IsMappedFast(lo, bytes);
        if (lo < table || !mapped) {
            NoteUnreadable(lo, bytes);
            return false;
        }
        std::memcpy(dwords.data(), reinterpret_cast<const void*>(lo), bytes);
        return true;
    }
    case VSharpPlanKind::Fallback:
    default:
        return Resolve(binding, flat, dwords, staged);
    }
}
#endif

bool QueryIsMappedFast(VAddr address, u32 bytes) noexcept {
    return IsMappedFast(address, bytes);
}

void ResetMappedRangeCacheForTest() noexcept {
    GetMappedRangeThreadCache().ResetAll();
}

} // namespace Vulkan::V2BindTables
