// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport 3b-traps: the hook-side memo of the 64 KiB table chunks. The setPointerInUserData hook
// arms a chunk once; the game's own resource cache then writes the table, a trap fault lifts the
// chunk and the chunk-epoch counter moves, so the next hook call of the same chunk arms it again.
// The entry's epoch is that generation: an entry whose epoch no longer matches the chunk's counter
// is stale. The scan writes the generation that saw the chunk, which lets the shadow report the
// chunks only one of the two paths armed.
#pragma once

#include <atomic>

#include "platform/ps4_core_api.h"

namespace Vulkan {

class ReadyTrapMemo {
public:
    static constexpr u32 kSlots = 4096; ///< power of two
    static constexpr u32 kProbes = 4;

    struct Entry {
        std::atomic<u64> seq{0};        ///< seqlock: odd while a writer owns the entry
        std::atomic<u64> chunk{0};      ///< 0: empty
        std::atomic<u32> epoch{0};      ///< the chunk's epoch when it was armed
        std::atomic<u64> armed_tsc{0};  ///< when the arm was published
        std::atomic<u32> scan_gen{0};   ///< the scan generation that named the chunk
    };

    /// The memo's entry for `chunk` in `epoch`, if it was armed no later than `not_after`.
    /// Reads are seqlock reads: a writer in progress is skipped (the next probe is read).
    [[nodiscard]] bool Find(u64 chunk, u32 epoch, u64 not_after, u64& armed_tsc) const noexcept {
        for (u32 probe = 0; probe < kProbes; ++probe) {
            const Entry& entry = entries_[(Index(chunk) + probe) & kMask];
            u64 armed = 0;
            u32 entry_epoch = 0;
            u64 entry_chunk = 0;
            if (!Read(entry, entry_chunk, entry_epoch, armed)) {
                continue;
            }
            if (entry_chunk == 0) {
                return false;
            }
            if (entry_chunk == chunk && entry_epoch == epoch && armed <= not_after) {
                armed_tsc = armed;
                return true;
            }
        }
        return false;
    }

    /// Records an arm (or an arm that found the chunk trapped already). A concurrent writer of
    /// the same slot is retried; the memo is advisory, a lost store only costs one extra arm.
    void Store(u64 chunk, u32 epoch, u64 armed_tsc) noexcept {
        Entry& entry = Choose(chunk);
        u64 seq = entry.seq.load(std::memory_order_relaxed);
        for (u32 retry = 0; retry < 4; ++retry) {
            if ((seq & 1u) != 0) {
                seq = entry.seq.load(std::memory_order_relaxed);
                continue;
            }
            if (entry.seq.compare_exchange_weak(seq, seq + 1, std::memory_order_acquire,
                                                std::memory_order_relaxed)) {
                // A different chunk inherits no scan note; the same chunk keeps it (the note is
                // about the chunk, not about the arm's epoch).
                if (entry.chunk.load(std::memory_order_relaxed) != chunk) {
                    entry.scan_gen.store(0, std::memory_order_relaxed);
                }
                entry.chunk.store(chunk, std::memory_order_relaxed);
                entry.epoch.store(epoch, std::memory_order_relaxed);
                entry.armed_tsc.store(armed_tsc, std::memory_order_relaxed);
                entry.seq.store(seq + 2, std::memory_order_release);
                return;
            }
        }
    }

    /// The scan named `chunk` in `generation`. Written under the entry's seqlock: a concurrent
    /// Store may replace the chunk between the probe and the write.
    void NoteScan(u64 chunk, u32 generation) noexcept {
        for (u32 probe = 0; probe < kProbes; ++probe) {
            Entry& entry = entries_[(Index(chunk) + probe) & kMask];
            if (entry.chunk.load(std::memory_order_acquire) != chunk) {
                continue;
            }
            u64 seq = entry.seq.load(std::memory_order_relaxed);
            for (u32 retry = 0; retry < 4; ++retry) {
                if ((seq & 1u) != 0) {
                    seq = entry.seq.load(std::memory_order_relaxed);
                    continue;
                }
                if (entry.seq.compare_exchange_weak(seq, seq + 1, std::memory_order_acquire,
                                                    std::memory_order_relaxed)) {
                    if (entry.chunk.load(std::memory_order_relaxed) == chunk) {
                        entry.scan_gen.store(generation, std::memory_order_relaxed);
                    }
                    entry.seq.store(seq + 2, std::memory_order_release);
                    return;
                }
            }
            return; // advisory: a lost note only overcounts hook-only
        }
    }

    /// The generation whose scan last named `chunk`, 0 if none.
    [[nodiscard]] u32 Scanned(u64 chunk) const noexcept {
        for (u32 probe = 0; probe < kProbes; ++probe) {
            const Entry& entry = entries_[(Index(chunk) + probe) & kMask];
            if (entry.chunk.load(std::memory_order_acquire) == chunk) {
                return entry.scan_gen.load(std::memory_order_acquire);
            }
        }
        return 0;
    }

    /// Entries the hook armed that the `generation` scan never named (a hook-only arm). Approximate
    /// when a collision replaced an entry: the count is the live memo's, not a session total.
    [[nodiscard]] u64 CountHookOnly(u32 generation) const noexcept {
        u64 count = 0;
        for (const Entry& entry : entries_) {
            u64 chunk = 0, armed = 0;
            u32 epoch = 0;
            if (!Read(entry, chunk, epoch, armed) || chunk == 0) {
                continue;
            }
            (void)epoch;
            (void)armed;
            if (entry.scan_gen.load(std::memory_order_acquire) != generation) {
                ++count;
            }
        }
        return count;
    }

    /// Test/reset only: no entry survives.
    void Reset() noexcept {
        for (Entry& entry : entries_) {
            entry.seq.store(1, std::memory_order_relaxed);
            entry.chunk.store(0, std::memory_order_relaxed);
            entry.epoch.store(0, std::memory_order_relaxed);
            entry.armed_tsc.store(0, std::memory_order_relaxed);
            entry.scan_gen.store(0, std::memory_order_relaxed);
            entry.seq.store(0, std::memory_order_release);
        }
    }

private:
    static constexpr u32 kMask = kSlots - 1;

    static u32 Index(u64 chunk) noexcept {
        u64 mixed = chunk * 0x9E3779B97F4A7C15ull;
        mixed ^= mixed >> 29;
        return u32(mixed >> 32) & kMask;
    }

    static bool Read(const Entry& entry, u64& chunk, u32& epoch, u64& armed) noexcept {
        const u64 first = entry.seq.load(std::memory_order_acquire);
        if ((first & 1u) != 0) {
            return false;
        }
        chunk = entry.chunk.load(std::memory_order_relaxed);
        epoch = entry.epoch.load(std::memory_order_relaxed);
        armed = entry.armed_tsc.load(std::memory_order_relaxed);
        return entry.seq.load(std::memory_order_acquire) == first;
    }

    Entry& Choose(u64 chunk) noexcept {
        Entry* oldest = nullptr;
        u64 oldest_tsc = ~u64{0};
        for (u32 probe = 0; probe < kProbes; ++probe) {
            Entry& entry = entries_[(Index(chunk) + probe) & kMask];
            const u64 existing = entry.chunk.load(std::memory_order_acquire);
            if (existing == chunk) {
                return entry; // one entry per chunk: the new epoch replaces the old arm
            }
            if (existing == 0) {
                return entry;
            }
            const u64 armed = entry.armed_tsc.load(std::memory_order_relaxed);
            if (armed < oldest_tsc) {
                oldest_tsc = armed;
                oldest = &entry;
            }
        }
        return oldest != nullptr ? *oldest : entries_[Index(chunk) & kMask];
    }

    Entry entries_[kSlots];
};

} // namespace Vulkan
