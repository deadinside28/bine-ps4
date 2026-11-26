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
    kFoldAdmitVisit,    ///< one VisitRecordedStages: the publish lock, the map, the variants
    kFoldAdmitChunk,    ///< Admit's collect pass: table words -> chunks
    kFoldAdmitResolve,  ///< Admit's evaluate pass: the guarded SRT resolve of one slot
    kFoldAdmitImage,    ///< the by-value image lookup (and its PreRegister on a miss)
    kFoldAdmitSampler,  ///< the by-value sampler lookup (and its PreRegister on a miss)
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

/// What one Admit walks, as counts (the verdict is split in time already): the number of
/// published variants and resource slots decides whether the registry lookups or the traversal
/// is the cost.
enum AdmitCounter : unsigned {
    kAdmitVariants = 0,   ///< every variant either pass visits
    kAdmitSlots,          ///< resource slots the evaluate pass resolves
    kAdmitImageSlots,     ///< sampled-image lookups
    kAdmitImageMemoHits,  ///< lookups whose registration memo was usable
    kAdmitSamplerSlots,   ///< sampler lookups
    kAdmitSamplerMemoHits,
    kAdmitGuarded,        ///< Resolve calls under a fault guard
    kAdmitChunkAdds,      ///< table words the collect pass turns into chunks
    kAdmitChunks,         ///< chunks the trap check walks
    kAdmitImageMissQuiet, ///< the memo was refused because the Ready table had flush work
    kAdmitImageMissStatus,///< the memo was never filled (the value's first sight)
    kAdmitImageMissOther, ///< another epoch input moved under the memo
    kAdmitImageMissWritten,///< I1: a render target was written since the memo
    kAdmitImageMissSeq,   ///< a registration advanced the registration sequence
    kAdmitImageMissEpoch, ///< a table/invalidation/local epoch or a publish moved
    kAdmitSamplerMissQuiet,
    kAdmitSamplerMissStatus,
    kAdmitSamplerMissOther,
    kAdmitCounterCount,
};

void CountAdmit(AdmitCounter counter, std::uint64_t n = 1) noexcept;

/// The cost of one remembered-value recall that answered (BB_V2_READY_ADMIT_FAST's memo): the
/// fold profile reports it as ns per hit, which is the per-resource price the memo is judged by.
void NoteMemoRecall(std::uint64_t cycles, bool hit) noexcept;

/// Prints the parts and resets them. `draws` normalizes every part to us/draw (also the
/// per-submission ones, which are paid on the same thread).
void ReportFoldProfile(std::uint64_t draws, std::uint64_t submissions, double tsc_hz) noexcept;

} // namespace BbGnmShadow
