// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "shader/abi_v2/ready.h"
#include "shader/profile.h"

namespace Vulkan::V2Ready {

/// Monotonic for the session: an address once used by CE must keep snapshot semantics even
/// after unmap/remap. The CP publishes the bits before it waits for earlier readers.
/// Under BB_GNM_LIB_ADMIT_CONTRACTS=1, tracks 64-byte sub-chunk lines and distinguishes a
/// genuine one-shot pre-draw CB-arena dump from reused/overwritten or external CE dumps.
class CeTracker {
public:
    CeTracker() : bits{std::make_unique<std::atomic<u64>[]>(Shader::AbiV2::ReadyCeBitmapWords)} {}

    bool Note(VAddr address, u64 size) noexcept {
        if (BbGnmAdmitContracts::Enabled()) {
            return NoteContract(address, size, false);
        }
        u64 first, end;
        if (!Range(address, size, first, end)) {
            return false;
        }
        bool changed = false;
        for (u64 chunk = first; chunk < end; ++chunk) {
            const u64 mask = u64{1} << (chunk % 64);
            changed |= (bits[chunk / 64].fetch_or(mask, std::memory_order_release) & mask) == 0;
        }
        if (changed) {
            any.store(true, std::memory_order_release);
        }
        return changed;
    }

    /// Contract-aware CE dump accounting (BB_GNM_LIB_ADMIT_CONTRACTS=1).
    /// When `one_shot_cb` is true, the first dump to a 64-byte line records `once` without
    /// tainting Ready; any second dump to an overlapping 64-byte line promotes the slice to
    /// `tainted` so StageTouchesCe blocks Ready on overwritten addresses.
    bool NoteContract(VAddr address, u64 size, bool one_shot_cb) noexcept {
        u64 first_line = 0;
        u64 end_line = 0;
        if (!LineRange(address, size, first_line, end_line)) {
            return false;
        }
        EnsureFineTables();
        bool tainted_changed = false;
        u64 line = first_line;
        while (line < end_line) {
            const u64 chunk = line >> kLinesPerChunkShift;
            const u64 chunk_end = std::min(end_line, (chunk + 1) << kLinesPerChunkShift);
            SubChunk* const sub = GetOrCreateSubChunk(chunk);
            bool chunk_tainted = false;
            u64 cur = line;
            while (cur < chunk_end) {
                const u32 word = u32((cur >> 6) & 15u);
                const u32 bit_lo = u32(cur & 63u);
                const u64 word_end = std::min(chunk_end, ((cur >> 6) + 1) << 6);
                const u32 bit_cnt = u32(word_end - cur);
                const u64 mask =
                    bit_cnt == 64 ? ~u64{0} : ((u64{1} << bit_cnt) - 1u) << bit_lo;
                if (!one_shot_cb) {
                    const u64 prev = sub->tainted[word].fetch_or(mask, std::memory_order_release);
                    tainted_changed |= (prev & mask) != mask;
                    chunk_tainted = true;
                } else {
                    const u64 prev_once =
                        sub->once[word].fetch_or(mask, std::memory_order_acq_rel);
                    if ((prev_once & mask) != 0) {
                        const u64 prev_taint =
                            sub->tainted[word].fetch_or(mask, std::memory_order_release);
                        tainted_changed |= (prev_taint & mask) != mask;
                        chunk_tainted = true;
                    }
                }
                cur = word_end;
            }
            if (chunk_tainted) {
                const u64 cmask = u64{1} << (chunk % 64);
                fine_bits[chunk / 64].fetch_or(cmask, std::memory_order_release);
                fine_any.store(true, std::memory_order_release);
            }
            line = chunk_end;
        }
        return tainted_changed;
    }

    bool Touches(VAddr address, u64 size) const noexcept {
        if (BbGnmAdmitContracts::Enabled()) {
            return TouchesFine(address, size);
        }
        if (!Any()) {
            return false;
        }
        u64 first, end;
        if (!Range(address, size, first, end)) {
            return false;
        }
        for (u64 chunk = first; chunk < end; ++chunk) {
            if ((bits[chunk / 64].load(std::memory_order_acquire) & (u64{1} << (chunk % 64))) != 0) {
                return true;
            }
        }
        return false;
    }

    bool Any() const noexcept {
        if (BbGnmAdmitContracts::Enabled()) {
            return fine_any.load(std::memory_order_acquire);
        }
        return any.load(std::memory_order_acquire);
    }

    void ResetForUnitTest() noexcept {
        for (u32 i = 0; i < Shader::AbiV2::ReadyCeBitmapWords; ++i) {
            bits[i].store(0, std::memory_order_relaxed);
        }
        any.store(false, std::memory_order_relaxed);
        std::scoped_lock lock{alloc_mutex};
        if (fine_bits) {
            for (u32 i = 0; i < Shader::AbiV2::ReadyCeBitmapWords; ++i) {
                fine_bits[i].store(0, std::memory_order_relaxed);
            }
        }
        for (auto& sub : owned_subchunks) {
            for (auto& w : sub->once) {
                w.store(0, std::memory_order_relaxed);
            }
            for (auto& w : sub->tainted) {
                w.store(0, std::memory_order_relaxed);
            }
        }
        fine_any.store(false, std::memory_order_relaxed);
    }

private:
    static constexpr u32 kLineShift = 6; // 64-byte lines
    static constexpr u32 kLinesPerChunkShift = Shader::AbiV2::ReadyCeChunkShift - kLineShift; // 10

    struct SubChunk {
        std::array<std::atomic<u64>, 16> once{};
        std::array<std::atomic<u64>, 16> tainted{};
    };

    static bool Range(VAddr address, u64 size, u64& first, u64& end) noexcept {
        constexpr u64 base = Shader::PageTableBase;
        constexpr u64 limit = base + Shader::PageTableSpan;
        if (size == 0 || address >= limit || (address < base && size <= base - address)) {
            return false;
        }
        if (address < base) {
            size -= base - address;
            address = base;
        }
        size = std::min(size, limit - address);
        first = (address - base) >> Shader::AbiV2::ReadyCeChunkShift;
        end = ((address - base + size - 1) >> Shader::AbiV2::ReadyCeChunkShift) + 1;
        return true;
    }

    static bool LineRange(VAddr address, u64 size, u64& first_line, u64& end_line) noexcept {
        constexpr u64 base = Shader::PageTableBase;
        constexpr u64 limit = base + Shader::PageTableSpan;
        if (size == 0 || address >= limit || (address < base && size <= base - address)) {
            return false;
        }
        if (address < base) {
            size -= base - address;
            address = base;
        }
        size = std::min(size, limit - address);
        first_line = (address - base) >> kLineShift;
        end_line = ((address - base + size - 1) >> kLineShift) + 1;
        return true;
    }

    void EnsureFineTables() noexcept {
        if (tables_ready.load(std::memory_order_acquire)) {
            return;
        }
        std::scoped_lock lock{alloc_mutex};
        if (tables_ready.load(std::memory_order_relaxed)) {
            return;
        }
        fine_bits = std::make_unique<std::atomic<u64>[]>(Shader::AbiV2::ReadyCeBitmapWords);
        subchunks =
            std::make_unique<std::atomic<SubChunk*>[]>(Shader::AbiV2::ReadyCeChunkCount);
        tables_ready.store(true, std::memory_order_release);
    }

    SubChunk* GetOrCreateSubChunk(u64 chunk) noexcept {
        SubChunk* sub = subchunks[chunk].load(std::memory_order_acquire);
        if (sub != nullptr) {
            return sub;
        }
        std::scoped_lock lock{alloc_mutex};
        sub = subchunks[chunk].load(std::memory_order_relaxed);
        if (sub == nullptr) {
            auto created = std::make_unique<SubChunk>();
            sub = created.get();
            owned_subchunks.push_back(std::move(created));
            subchunks[chunk].store(sub, std::memory_order_release);
        }
        return sub;
    }

    bool TouchesFine(VAddr address, u64 size) const noexcept {
        if (!fine_any.load(std::memory_order_acquire) ||
            !tables_ready.load(std::memory_order_acquire)) {
            return false;
        }
        u64 first_line = 0;
        u64 end_line = 0;
        if (!LineRange(address, size, first_line, end_line)) {
            return false;
        }
        u64 line = first_line;
        while (line < end_line) {
            const u64 chunk = line >> kLinesPerChunkShift;
            const u64 chunk_end = std::min(end_line, (chunk + 1) << kLinesPerChunkShift);
            if ((fine_bits[chunk / 64].load(std::memory_order_acquire) &
                 (u64{1} << (chunk % 64))) != 0) {
                const SubChunk* const sub = subchunks[chunk].load(std::memory_order_acquire);
                if (sub != nullptr) {
                    u64 cur = line;
                    while (cur < chunk_end) {
                        const u32 word = u32((cur >> 6) & 15u);
                        const u32 bit_lo = u32(cur & 63u);
                        const u64 word_end = std::min(chunk_end, ((cur >> 6) + 1) << 6);
                        const u32 bit_cnt = u32(word_end - cur);
                        const u64 mask =
                            bit_cnt == 64 ? ~u64{0} : ((u64{1} << bit_cnt) - 1u) << bit_lo;
                        if ((sub->tainted[word].load(std::memory_order_acquire) & mask) != 0) {
                            return true;
                        }
                        cur = word_end;
                    }
                }
            }
            line = chunk_end;
        }
        return false;
    }

    std::unique_ptr<std::atomic<u64>[]> bits;
    std::atomic<bool> any{false};

    mutable std::mutex alloc_mutex;
    std::atomic<bool> tables_ready{false};
    std::atomic<bool> fine_any{false};
    std::unique_ptr<std::atomic<u64>[]> fine_bits;
    std::unique_ptr<std::atomic<SubChunk*>[]> subchunks;
    std::vector<std::unique_ptr<SubChunk>> owned_subchunks;
};

} // namespace Vulkan::V2Ready
