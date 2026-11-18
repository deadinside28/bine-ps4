// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_STITCH_OVERLAP, step 3c-H2. With BB_V2_READY_ADMIT_RECORD=1 +
// BB_V2_READY_SCAN_OFF_CAPTURED=1 and the asynchronous capture fold, the command processor starts
// decoding a submission before the fold has stitched it. Stage A's BeginDraw waits for the one
// decision it needs (the fold's admission slot for this draw), bounded; a draw whose decision does
// not arrive goes the plain path. The fold publishes a keyed decision for every draw it walks
// (admitted or refused), so a wait ends as soon as that draw is stitched, not when the submission
// is.
#pragma once

#include <cstdint>

namespace BbGnmReady {

/// The whole mode: BB_V2_READY_STITCH_OVERLAP=1, the record admission and its fold. Latched once;
/// the test override (SetOverlapForTest) replaces the env.
[[nodiscard]] bool StitchOverlapWanted() noexcept;

/// Command processor, before it decodes `submit_stamp`: records whether the async fold still owes
/// this submission decisions (`fold_pending`). False means the fold already finished it, so the
/// draws' slots are either published or never will be; every wait is skipped.
void BeginOverlapSubmission(std::uint64_t submit_stamp, bool fold_pending) noexcept;

/// Stage A, per draw: whether the submission named by the last BeginOverlapSubmission is still
/// waiting for the fold. False makes BeginDraw's normal lookup the whole path.
[[nodiscard]] bool OverlapPendingForStamp(std::uint64_t submit_stamp) noexcept;

enum class OverlapWait : std::uint8_t {
    NotNeeded,     ///< no fold decision was asked for (flag off, another stamp, or the fold done)
    Decided,       ///< the fold published this draw's decision (admitted or refused)
    SubmissionDone,///< the fold finished the submission without a decision for this draw
    Timeout,       ///< the submission's wait budget ran out; the caller goes plain
};

/// Stage A, after the fast lookup found no admissible slot: wait for this draw's fold decision,
/// bounded by the per-submission budget. Counts the wait and a timeout; `NoteOverlapPlain` is the
/// caller's report of a draw that found no slot after the wait.
[[nodiscard]] OverlapWait WaitOverlapDraw(std::uint64_t guest_draw_addr,
                                          std::uint64_t submit_stamp) noexcept;

/// Stage A (BB_PASS_RECORD_SKIP + overlap): wait until the submission's pass stream and done
/// signal are published (`SettleLocked` / synchronous fold end), bounded by the same per-submission
/// budget. Returns immediately once `submit_stamp` is done or timed out.
[[nodiscard]] OverlapWait WaitOverlapSubmission(std::uint64_t submit_stamp) noexcept;

/// Stage A (BB_PASS_RECORD_STREAM): wait for one draw's own record decision, not for the whole
/// submission: `ready_fn(ctx)` re-reads the caller's slot (published and decided), the wait ends
/// as soon as it says so, when the submission's done signal passes `submit_stamp`, or at the same
/// per-submission budget. Counted like WaitOverlapSubmission.
using OverlapReadyFn = bool (*)(const void* ctx);
[[nodiscard]] OverlapWait WaitOverlapUntil(std::uint64_t submit_stamp, OverlapReadyFn ready_fn,
                                           const void* ctx) noexcept;

/// Fold thread, per draw it walks: the admission verdict the record produced (a slot or a
/// refusal) is published for this (address, stamp).
void NoteOverlapDraw(std::uint64_t guest_draw_addr, std::uint64_t submit_stamp,
                     bool admitted) noexcept;

/// Fold thread, after the submission's fold: no further decisions for this stamp will be
/// published (a stopped walk, or before the fallback scan runs).
void NoteOverlapSubmissionDone(std::uint64_t submit_stamp) noexcept;

/// Stage A: the draw found no admissible slot after its wait (it goes plain). Counted so the
/// timeout cost is visible next to the Ready share.
void NoteOverlapPlain() noexcept;

/// One report window of the overlap counters (`BbGnmReady overlap: ...`).
void ReportOverlap() noexcept;

/// Test-only state: a fresh decision table, no named submission, no counters. The env override
/// is separate (SetOverlapForTest).
void ResetOverlapForTest() noexcept;
void SetOverlapForTest(int wanted) noexcept;
/// Test only: the per-submission wait budget in microseconds (0 restores the default).
void SetOverlapBudgetUsForTest(std::uint64_t us) noexcept;

} // namespace BbGnmReady
