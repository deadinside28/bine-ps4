// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: O(1) Ready draw admission contracts from intercepted libGnm + libc
// (BB_GNM_LIB_ADMIT_CONTRACTS=1). Game-thread entry points are strictly lock-free,
// allocation-free on the hot path, and never touch Vulkan.
#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace BbResources::ReadyValues {
struct ImageValue;
struct SamplerValue;
} // namespace BbResources::ReadyValues

namespace BbGnmAdmitContracts {

/// True when BB_GNM_LIB_ADMIT_CONTRACTS=1 (or forced by a unit test).
[[nodiscard]] bool Enabled() noexcept;

/// Unit-test override: -1 = read environment, 0 = force off, 1 = force on.
void SetEnabledForTest(int mode) noexcept;

/// Clears all tracked slices, GPU-write taints, CCB shadow state, prewarm slots and counters.
void ResetForTest() noexcept;

// ---- 1. One-shot command-buffer arena contracts (lock-free) -----------------------------------

/// Records a one-shot slice [address, address + bytes) returned by dcb.allocateFromCommandBuffer.
/// Lock-free and safe to call directly from game-thread libGnm hooks.
void NoteCbAllocSlice(std::uint64_t address, std::uint32_t bytes) noexcept;

/// Marks [address, address + bytes) as written by a GPU/CP command (WRITE_DATA, DMA_DATA,
/// COPY_DATA) so an overlapping CB-arena range is never treated as immutable without traps.
void NoteGpuCommandWrite(std::uint64_t address, std::uint64_t bytes) noexcept;

/// True when BB_GNM_LIB_ADMIT_CONTRACTS=1 and [address, address + size) lies wholly inside an
/// immutable command-buffer arena (the draw's own submitted DCB/IB or a recorded CbAlloc slice)
/// and overlaps neither a GPU command write nor a reused CE constant dump.
[[nodiscard]] bool IsOneShotCbRange(std::uint64_t dcb_lo, std::uint64_t dcb_hi,
                                    std::uint64_t ib_lo, std::uint64_t ib_hi,
                                    std::uint64_t address, std::uint64_t size) noexcept;

void NoteCbArenaHit() noexcept;
void NoteCbArenaOutside() noexcept;
[[nodiscard]] std::uint64_t CbArenaHits() noexcept;
[[nodiscard]] std::uint64_t CbArenaOutside() noexcept;

// ---- 2. Paired CCB deterministic pre-scan (submission order) ----------------------------------

/// Walks a submission's paired CCB (IT_WRITE_CONST_RAM 0x81, IT_DUMP_CONST_RAM 0x83,
/// IT_DUMP_CONST_RAM_OFFSET 0x9E, IT_INDIRECT_BUFFER_CONST 0x33) in submission order before
/// async fold / CP decode. One-shot pre-draw dumps into verified CB-arena slices are materialized
/// once and admitted; reused/overwritten addresses or non-CB dumps mark fine-grained 64-byte CE
/// taint lines so StageTouchesCe protects them deterministically.
/// Returns true when `ccb` was completely pre-accounted for CeTracker.
[[nodiscard]] bool ObservePairedCcb(std::span<const std::uint32_t> ccb, std::uint64_t dcb_lo,
                                    std::uint64_t dcb_hi,
                                    std::uint8_t* dcb_copy_bytes = nullptr) noexcept;

[[nodiscard]] std::uint64_t CcbOneShotDumps() noexcept;
[[nodiscard]] std::uint64_t CcbTaintedDumps() noexcept;

// ---- 3. Early lock-free T#/S# pure derivation prewarm (game thread) ---------------------------

/// Lock-free pure bitfield derivation from game-thread dcb.set{T,S}sharpInUserData observers.
/// Never takes locks and never touches Vulkan.
void PrewarmImageWords(const std::array<std::uint32_t, 8>& words) noexcept;
void PrewarmSamplerWords(const std::array<std::uint32_t, 4>& words) noexcept;
void PrewarmImageFromGuest(std::uint64_t sharp_ptr) noexcept;
void PrewarmSamplerFromGuest(std::uint64_t sharp_ptr) noexcept;

[[nodiscard]] bool LookupPrewarmedImage(const std::array<std::uint32_t, 8>& words,
                                        std::uint32_t usage, bool force_degamma,
                                        BbResources::ReadyValues::ImageValue& out) noexcept;
[[nodiscard]] bool LookupPrewarmedSampler(const std::array<std::uint32_t, 4>& words,
                                          std::uint32_t usage, std::uint32_t sampler_edits,
                                          BbResources::ReadyValues::SamplerValue& out) noexcept;

[[nodiscard]] std::uint64_t PrewarmImageHits() noexcept;
[[nodiscard]] std::uint64_t PrewarmSamplerHits() noexcept;

} // namespace BbGnmAdmitContracts
