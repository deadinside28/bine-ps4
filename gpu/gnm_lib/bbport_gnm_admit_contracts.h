// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: O(1) Ready draw admission contracts from intercepted libGnm + libc
// (BB_GNM_LIB_ADMIT_CONTRACTS=1). Game-thread entry points are strictly lock-free,
// allocation-free on the hot path, and never touch Vulkan. With the flag off every entry point
// is an inline test of one relaxed atomic.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <span>

namespace BbResources::ReadyValues {
struct ImageValue;
struct SamplerValue;
} // namespace BbResources::ReadyValues

namespace BbGnmAdmitContracts {

namespace Detail {
/// -1 = not resolved yet, 0 = off, 1 = on (the environment, or a unit-test override).
extern std::atomic<int> g_mode;
[[nodiscard]] bool ResolveEnabled() noexcept;
void NoteCbAllocSliceImpl(std::uint64_t address, std::uint32_t bytes) noexcept;
void NoteGpuCommandWriteImpl(std::uint64_t address, std::uint64_t bytes) noexcept;
[[nodiscard]] bool IsOneShotCbRangeImpl(std::uint64_t dcb_lo, std::uint64_t dcb_hi,
                                        std::uint64_t ib_lo, std::uint64_t ib_hi,
                                        std::uint64_t address, std::uint64_t size) noexcept;
void PrewarmImageFromGuestImpl(std::uint64_t sharp_ptr) noexcept;
void PrewarmSamplerFromGuestImpl(std::uint64_t sharp_ptr) noexcept;
void AdvanceEpochImpl() noexcept;
} // namespace Detail

/// True when BB_GNM_LIB_ADMIT_CONTRACTS=1 (or forced by a unit test).
[[nodiscard]] inline bool Enabled() noexcept {
    const int mode = Detail::g_mode.load(std::memory_order_relaxed);
    return mode > 0 || (mode < 0 && Detail::ResolveEnabled());
}

/// Unit-test override: -1 = read environment, 0 = force off, 1 = force on.
void SetEnabledForTest(int mode) noexcept;

/// Clears all tracked slices, GPU-write taints, CCB shadow state, prewarm slots and counters.
void ResetForTest() noexcept;

// ---- 1. One-shot command-buffer arena contracts (lock-free) -----------------------------------

/// Records a one-shot slice [address, address + bytes) returned by dcb.allocateFromCommandBuffer.
/// Lock-free and safe to call directly from game-thread libGnm hooks. The record lives for the
/// arena epoch it was made in plus the next one (see AdvanceEpoch): command-buffer memory is
/// reused by the guest only after the GPU retired the frames that read it.
///
/// A libGnm call that rolls over to a new DCB block is never recorded: the hook sees the slice the
/// call would take from the *old* block (`cmdptr + 8` aligned, which must fit below `endptr`), and
/// no slice is named when it does not fit. A rollover therefore costs an admission (the draw takes
/// the chunk traps), it can never name memory the allocation did not hand out.
inline void NoteCbAllocSlice(std::uint64_t address, std::uint32_t bytes) noexcept {
    if (Enabled()) {
        Detail::NoteCbAllocSliceImpl(address, bytes);
    }
}

/// Marks [address, address + bytes) as written by a GPU/CP command (WRITE_DATA, DMA_DATA,
/// COPY_DATA, labels, timestamps, counters) so an overlapping CB-arena range is never treated as
/// immutable without traps. Exact (a page bitmap, no eviction, no overflow); called before the
/// write lands.
inline void NoteGpuCommandWrite(std::uint64_t address, std::uint64_t bytes) noexcept {
    if (Enabled()) {
        Detail::NoteGpuCommandWriteImpl(address, bytes);
    }
}

/// True when BB_GNM_LIB_ADMIT_CONTRACTS=1 and [address, address + size) lies wholly inside an
/// immutable command-buffer arena (the draw's own submitted DCB/IB or a recorded CbAlloc slice)
/// and overlaps neither a GPU command write nor a CE constant dump. `size` must be the real byte
/// span the draw reads from the table (the SRT root span), not the width of one word.
[[nodiscard]] inline bool IsOneShotCbRange(std::uint64_t dcb_lo, std::uint64_t dcb_hi,
                                           std::uint64_t ib_lo, std::uint64_t ib_hi,
                                           std::uint64_t address, std::uint64_t size) noexcept {
    return Enabled() && Detail::IsOneShotCbRangeImpl(dcb_lo, dcb_hi, ib_lo, ib_hi, address, size);
}

/// The one-shot ranges an admission relied on instead of chunk traps. They are re-checked after
/// the admission read the tables (the GPU write that races a read taints first, see
/// NoteGpuCommandWrite) and again when the draw is recorded. A range merges with an overlapping or
/// adjacent one; a full set means the next range takes the chunk path.
struct OneShotRanges {
    static constexpr std::uint32_t kMax = 6;
    static constexpr unsigned kAddrBits = 40;
    static constexpr std::uint64_t kAddrMask = (std::uint64_t{1} << kAddrBits) - 1u;
    static constexpr std::uint64_t kMaxBytes = (std::uint64_t{1} << (64 - kAddrBits)) - 1u;

    std::array<std::uint64_t, kMax> packed{}; ///< begin | size << 40
    std::uint32_t count = 0;

    [[nodiscard]] static std::uint64_t Begin(std::uint64_t p) noexcept { return p & kAddrMask; }
    [[nodiscard]] static std::uint64_t Size(std::uint64_t p) noexcept { return p >> kAddrBits; }

    /// False when the range cannot be kept (too large, or the set is full).
    bool Add(std::uint64_t begin, std::uint64_t size) noexcept {
        if (size == 0) {
            return true;
        }
        if (begin > kAddrMask || size > kMaxBytes || size > kAddrMask + 1u - begin) {
            return false;
        }
        const std::uint64_t end = begin + size;
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint64_t b = Begin(packed[i]);
            const std::uint64_t e = b + Size(packed[i]);
            if (begin <= e && b <= end) {
                const std::uint64_t nb = b < begin ? b : begin;
                const std::uint64_t ne = e > end ? e : end;
                if (ne - nb > kMaxBytes) {
                    return false;
                }
                packed[i] = nb | ((ne - nb) << kAddrBits);
                return true;
            }
        }
        if (count >= kMax) {
            return false;
        }
        packed[count++] = begin | (size << kAddrBits);
        return true;
    }
};

/// True while no range of the set was GPU-written or CE-dumped. Call it after the reads the
/// ranges justified (it orders itself after them).
[[nodiscard]] bool OneShotRangesClean(const OneShotRanges& ranges) noexcept;

/// Ages the arena contracts: slices recorded two boundaries ago stop being one-shot. Called once
/// per displayed frame by the GPU's frame boundary.
inline void AdvanceEpoch() noexcept {
    if (Enabled()) {
        Detail::AdvanceEpochImpl();
    }
}

/// The page table lost a mapping: every recorded slice is forgotten.
void NoteAddressSpaceChanged() noexcept;

void NoteCbArenaHit() noexcept;
void NoteCbArenaOutside() noexcept;
[[nodiscard]] std::uint64_t CbArenaHits() noexcept;
[[nodiscard]] std::uint64_t CbArenaOutside() noexcept;

// ---- 2. Paired CCB deterministic pre-scan (submission order) ----------------------------------

/// Walks a submission's paired CCB (IT_DUMP_CONST_RAM 0x83, IT_DUMP_CONST_RAM_OFFSET 0x9E,
/// IT_SET_BASE index 2, IT_INDIRECT_BUFFER_CONST 0x33; the rest only has to parse) in submission
/// order, on the submitting thread before the draws of the same submission are admitted, and
/// taints every line the dumps will write. The constant engine writes guest memory later, on the
/// GPU thread, and keeps doing so; nothing is written here. The walk is transactional: nothing
/// is recorded unless the whole CCB parsed. Returns true when it did (the constant engine then
/// skips its own, later, CE accounting).
struct CeDumpRange {
    std::uint64_t va = 0;
    std::uint32_t bytes = 0;
};

[[nodiscard]] bool IsCcbBaseKnown() noexcept;
bool CommitPredecodedCcb(std::uint64_t final_ce_dst_base,
                         std::span<const CeDumpRange> dumps) noexcept;
void NoteIncompletePairedCcb() noexcept;
[[nodiscard]] bool ObservePairedCcb(std::span<const std::uint32_t> ccb) noexcept;

/// Forget the CE destination base (a submission the walk did not see, or did not parse).
void InvalidateCcbState() noexcept;

[[nodiscard]] std::uint64_t CcbDumpsNoted() noexcept;
[[nodiscard]] std::uint64_t CcbWalksIncomplete() noexcept;

// ---- 3. Early lock-free T#/S# pure derivation prewarm (game thread) ---------------------------

/// Lock-free pure bitfield derivation from game-thread dcb.set{T,S}sharpInUserData observers.
/// Never takes locks and never touches Vulkan.
void PrewarmImageWords(const std::array<std::uint32_t, 8>& words) noexcept;
void PrewarmSamplerWords(const std::array<std::uint32_t, 4>& words) noexcept;

/// Reads the sharp the game passed, guarded: an unmapped or unreadable pointer is a skipped
/// preparation, never a fault.
inline void PrewarmImageFromGuest(std::uint64_t sharp_ptr) noexcept {
    if (Enabled()) {
        Detail::PrewarmImageFromGuestImpl(sharp_ptr);
    }
}
inline void PrewarmSamplerFromGuest(std::uint64_t sharp_ptr) noexcept {
    if (Enabled()) {
        Detail::PrewarmSamplerFromGuestImpl(sharp_ptr);
    }
}

[[nodiscard]] bool LookupPrewarmedImage(const std::array<std::uint32_t, 8>& words,
                                        std::uint32_t usage, bool force_degamma,
                                        BbResources::ReadyValues::ImageValue& out) noexcept;
[[nodiscard]] bool LookupPrewarmedSampler(const std::array<std::uint32_t, 4>& words,
                                          std::uint32_t usage, std::uint32_t sampler_edits,
                                          BbResources::ReadyValues::SamplerValue& out) noexcept;

[[nodiscard]] std::uint64_t PrewarmImageHits() noexcept;
[[nodiscard]] std::uint64_t PrewarmSamplerHits() noexcept;

} // namespace BbGnmAdmitContracts
