// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the submission fold's own cost, in parts (BB_GNM_READY_CAPTURE_PROFILE=1, step 3c).
// The stitch used to be one number (capture submit cycles); this names where it goes, so the
// parts can be cheapened one at a time. Off by default: the rdtsc pairs cost.
#pragma once

#include <cstdint>

namespace BbGnmShadow {

enum FoldPart : unsigned {
    kFoldGenLookup = 0, ///< FindCaptureGenForSubmit, once per submission
    kFoldStateIn,       ///< fold.state = stitched_context
    kFoldWalk,          ///< the whole range walk, all recursion (inclusive)
    kFoldApply,         ///< NoteFoldedProvenance + ApplyPacket, per packet
    kFoldVerdict,       ///< the record admission's PublishRecordedAdmission, per draw
    kFoldRecord,        ///< PublishCaptureAt: marker lookup + the compact record, per Ready draw
    kFoldPass,          ///< PublishPassDraw, per draw
    kFoldNote,          ///< RecordTable::NoteSubmission, once per submission
    kFoldMirror,        ///< FoldContextOf + the copied fallback mirror, once per submission
    kFoldStateOut,      ///< stitched_context = fold.state
    kFoldVerdictPre,    ///< the verdict's own entry checks (hooks, epochs, ForgetSlot)
    kFoldVerdictAdmit,  ///< BbResources::Admit
    kFoldVerdictLate,   ///< the trap/epoch re-check before the slot is published
    kFoldVerdictSlot,   ///< PublishDrawSlot
    kFoldPartCount
};

/// Read once from the environment.
bool FoldProfileOn() noexcept;

void AddFoldPart(FoldPart part, std::uint64_t cycles) noexcept;
void CountFoldPackets() noexcept;

/// Diagnostic of a per-input verdict memo: how often the admission input repeats. Tags are
/// 64-bit hashes in a direct-mapped table, so a collision counts as a hit (1 in 2^64).
void NoteFoldVerdictInput(std::uint64_t hash) noexcept;
void ReportFoldVerdictInputs() noexcept;

/// Prints the parts and resets them. `draws` normalizes every part to us/draw (also the
/// per-submission ones, which are paid on the same thread).
void ReportFoldProfile(std::uint64_t draws, std::uint64_t submissions, double tsc_hz) noexcept;

} // namespace BbGnmShadow
