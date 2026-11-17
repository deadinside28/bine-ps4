// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the fold-side entry points of the Ready admission from the record
// (BB_V2_READY_ADMIT_RECORD=1 with BB_V2_READY_SCAN_OFF_CAPTURED=1). The shim owns the fold and
// must build without the libGnm layer (gnm-state-test), so the calls go through function
// pointers the command processor installs; the Ready module implements them.
#pragma once

#include <array>
#include <cstdint>

#include "resources/ready_draw_admission.h"

namespace BbGnmShadow {

/// The folded register words the fallback scan needs after a captured submission: the two
/// 20-word stage blocks and their user-data library masks, i.e. what the skipped PM4 scan's
/// mirror would have learned from the same submission.
struct FoldContext {
    std::array<std::uint32_t, 20> ps_words{}; ///< SPI_SHADER_PGM_LO_PS..USER_DATA_PS_15
    std::array<std::uint32_t, 20> vs_words{}; ///< SPI_SHADER_PGM_LO_VS..USER_DATA_VS_15
    std::uint32_t ps_valid = 0;               ///< bit i: the fold has ps_words[i]
    std::uint32_t vs_valid = 0;
    std::uint16_t ps_lib = 0; ///< bit i: the packet that wrote ps_words[4 + i] was a libGnm call
    std::uint16_t vs_lib = 0;
};

/// The record admission's calls into the fold. Null (the default) keeps the old path: the fold
/// asks the scan's `ready_lookup` for every draw and publishes no verdict of its own.
struct FoldRecordHooks {
    /// Per draw, before the draw's pass record is published: the admission verdict computed from
    /// the recorded state, with the admission slot published for an admitted draw. True when the
    /// draw is admitted (this is the draw's `ready`).
    bool (*publish)(void* ctx, std::uint64_t packet, std::uint64_t stamp,
                    const BbResources::RecordedDrawState& draw) noexcept = nullptr;
    /// After the fold, once per submission: `captured` is true when every draw the record
    /// admitted got a record. Captured: the mirror learns the folded context. Not captured: the
    /// fallback scan walks the same words and publishes this submission's slots.
    void (*note_submission)(void* ctx, bool captured, const FoldContext& mirror,
                            const std::uint32_t* words, std::uint32_t dwords,
                            std::uint64_t guest_dcb, std::uint64_t stamp) noexcept = nullptr;
    void* ctx = nullptr;
};

void SetFoldRecordHooks(const FoldRecordHooks* hooks) noexcept;

[[nodiscard]] const FoldRecordHooks* FoldRecordHooksInstalled() noexcept;

/// Once, from the command processor (the only layer that links both): installs the Ready
/// module's callbacks when the two flags ask for the record admission. No-op otherwise.
void InstallFoldRecordHooks();

} // namespace BbGnmShadow
