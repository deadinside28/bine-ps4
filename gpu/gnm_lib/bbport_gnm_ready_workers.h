// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_ADMIT_WORKERS, step 4/S5. The record admission's verdict is the fold's
// largest part (~2.4 us/draw, gpu/resources/ready_draw_admission.cpp) and the fold runs on the
// submission thread. With this flag the fold only snapshots each draw's admission inputs (the
// record state the verdict reads, plus the marker fields of the compact record) and hands them
// to a small worker pool; the verdict, the admission slot and the compact record are published
// by the workers. Stage A already waits for a draw's own decision (BB_V2_READY_STITCH_OVERLAP's
// table), so a draw whose verdict has not arrived goes the plain path unchanged.
//
// Order the pool keeps (the fold's own order, without the verdict):
//   * the fold enqueues a submission's draws in packet order and then closes the submission
//     (EndAdmitSubmission) with the walk's completeness; it never waits for a verdict;
//   * jobs complete out of order, but the per-submission note (RecordTable::NoteSubmission) and
//     the overlap module's done signal are settled in submission order: the monotonic done value
//     the waiter reads must never name a later submission while an earlier one is still open;
//   * a draw's slot is published before its record, so a failed record publish (the table is
//     full) costs the record, never the admission.
#pragma once

#include <cstdint>

namespace BbGnmShadow {
struct FoldDrawJob;
} // namespace BbGnmShadow

namespace BbGnmReady {

/// BB_V2_READY_ADMIT_WORKERS=N (N=1..8, off/0 = the fold computes the verdicts). Latched; needs
/// the record admission (BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1).
[[nodiscard]] bool AdmitWorkersWanted() noexcept;

/// The mode as the fold asks it: the flag on and the record admission publishing.
[[nodiscard]] bool AdmitWorkersActive() noexcept;

[[nodiscard]] unsigned AdmitWorkerCount() noexcept;

/// BB_PASS_RECORD_STREAM: the pool publishes the pass stream of the front submission in prefixes
/// as the verdicts of its draws arrive instead of holding the whole stream until the submission
/// closes. The consumers wait per draw (`WaitOverlapUntil`) rather than per submission.
[[nodiscard]] bool PassStreamWanted() noexcept;

/// Fold thread: one draw's inputs, in packet order.
void SubmitAdmitDraw(const BbGnmShadow::FoldDrawJob& job) noexcept;

/// Fold thread: the walk of `stamp` is over, `complete` its answer. Every draw of the submission
/// was enqueued before this call. Does not wait: the last finishing job settles the submission.
void EndAdmitSubmission(std::uint64_t stamp, bool complete) noexcept;

/// Command processor, before decoding `stamp`: the submission has verdicts in flight or still
/// unsettled. Stage A then waits per draw (overlap module) instead of trusting the lookup.
[[nodiscard]] bool AdmitPending(std::uint64_t stamp) noexcept;

/// Highest submission whose verdicts are all published (settled in order); 0 before the first.
[[nodiscard]] std::uint64_t AdmitSettledStamp() noexcept;

/// Waits until every submitted job is published and every closed submission settled (the report
/// window and the unit test; the fold never calls it).
void DrainAdmitWorkers() noexcept;

/// One report window of the pool's counters (`BbGnmReady admit workers: ...`).
void ReportAdmitWorkers() noexcept;

/// Test-only: a fresh pool state and no threads; the counter override replaces the env latch.
/// `verdict` (null restores the real one) runs instead of the admission to drive order/refusal.
void ResetAdmitWorkersForTest() noexcept;
void SetAdmitWorkersForTest(int count) noexcept;
/// Test-only: BB_PASS_RECORD_STREAM (0/1), -1 restores the env latch.
void SetPassStreamForTest(int wanted) noexcept;
using AdmitVerdictForTest = void (*)(const BbGnmShadow::FoldDrawJob& job, bool& admitted,
                                     bool& recorded) noexcept;
void SetAdmitVerdictForTest(AdmitVerdictForTest verdict) noexcept;

} // namespace BbGnmReady
