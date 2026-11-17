// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_ADMIT_WORKERS: the pool's order. Jobs complete out of order, but the per-submission
// note and the overlap module's done signal move in submission order: a later submission that
// finished first must not settle while an earlier one is still open. The verdict itself is
// replaced here (no guest, no admission tables): one job blocks on purpose, one runs to the end
// and then the test checks what the pool published. The last cases are a record publish failure
// (the table refused) and a plain refusal (no ready draw, so nothing is owed).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_record_table.h"

namespace {

std::atomic<bool> g_first_go{false};
std::atomic<bool> g_later_entered{false};
std::atomic<int> g_mode{0};

void TestVerdict(const BbGnmShadow::FoldDrawJob& job, bool& admitted, bool& recorded) noexcept {
    switch (g_mode.load(std::memory_order_acquire)) {
    case 1: // the admission succeeded, the compact record's table publish failed
        admitted = true;
        recorded = false;
        return;
    case 2: // the admission itself refused the draw
        admitted = false;
        recorded = false;
        return;
    default:
        break;
    }
    if (job.packet == 0x1000) { // the earlier submission's draw: held until the test releases it
        g_first_go.wait(false, std::memory_order_acquire);
        admitted = true;
        recorded = job.record;
        return;
    }
    // The later submission's draw finishes before the earlier one's: the pool must still keep
    // the later submission open until the earlier settles.
    g_later_entered.store(true, std::memory_order_release);
    admitted = true;
    recorded = job.record;
}

/// Bounded wait for a flag the pool's threads set (a failure would otherwise hang the test).
bool WaitFlag(const std::atomic<bool>& flag, std::chrono::milliseconds limit) {
    const auto start = std::chrono::steady_clock::now();
    while (!flag.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() - start > limit) {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

BbGnmShadow::FoldDrawJob Job(std::uint64_t stamp, std::uint64_t packet) {
    BbGnmShadow::FoldDrawJob job;
    job.stamp = stamp;
    job.packet = packet;
    job.op = 0x2D;
    job.count = 3;
    job.kind = 1;
    job.record = true;
    return job;
}

} // namespace

int main() {
    int failures = 0;
    const auto expect = [&failures](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };

    // The record admission and the overlap mode the pool publishes into, forced on without env.
    BbGnmReady::SetAdmitRecordForTest(1);
    BbGnmReady::SetScanOffCapturedForTest(1);
    BbGnmReady::SetOverlapForTest(1);
    BbGnmReady::ResetOverlapForTest();
    BbGnmReady::SetAdmitWorkersForTest(2);
    BbGnmReady::ResetAdmitWorkersForTest();
    BbGnmReady::SetAdmitVerdictForTest(&TestVerdict);
    expect(BbGnmReady::AdmitWorkersActive(), "the test overrides turn the pool on");
    expect(BbGnmReady::AdmitWorkerCount() == 2, "two workers");

    // A submission the fold walked with no draws still settles, and it settles immediately.
    BbGnmReady::EndAdmitSubmission(5, true);
    expect(BbGnmReady::AdmitSettledStamp() == 5, "an empty submission settles at its close");
    expect(!BbGnmReady::AdmitPending(5), "a settled submission is not pending");

    // Two submissions, the later one's draw finishing first. The earlier draw is held, so nothing
    // may settle: the done value the waiters read would then name a submission still open.
    BbGnmReady::SubmitAdmitDraw(Job(10, 0x1000));
    BbGnmReady::SubmitAdmitDraw(Job(11, 0x2000));
    BbGnmReady::EndAdmitSubmission(10, true);
    BbGnmReady::EndAdmitSubmission(11, true);
    expect(WaitFlag(g_later_entered, std::chrono::seconds(2)),
           "the later submission's verdict ran while the earlier one is open");
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // the later job's settle attempt
    expect(BbGnmReady::AdmitSettledStamp() == 5,
           "a finished later submission does not settle past an open earlier one");
    expect(BbGnmReady::AdmitPending(10), "the open submission is pending");
    expect(BbGnmReady::AdmitPending(11), "the finished later submission is still unsettled");

    // The overlap waiter must see the same order: its done signal has not reached stamp 11.
    BbGnmReady::SetOverlapBudgetUsForTest(1000);
    BbGnmReady::BeginOverlapSubmission(11, true);
    expect(BbGnmReady::WaitOverlapDraw(0x00000000'AAAA'0000ull, 11) ==
               BbGnmReady::OverlapWait::Timeout,
           "the done signal does not pass an unsettled earlier submission");

    g_first_go.store(true, std::memory_order_release);
    g_first_go.notify_all();
    BbGnmReady::DrainAdmitWorkers();
    expect(BbGnmReady::AdmitSettledStamp() == 11, "both submissions settle in order");
    expect(!BbGnmReady::AdmitPending(10) && !BbGnmReady::AdmitPending(11),
           "nothing is pending after the settle");
    expect(BbGnmShadow::RecordTable::SubmissionCaptured(10) &&
               BbGnmShadow::RecordTable::SubmissionCaptured(11),
           "the settled notes name both submissions captured");
    BbGnmReady::BeginOverlapSubmission(11, true);
    expect(BbGnmReady::WaitOverlapDraw(0x00000000'AAAA'0000ull, 11) ==
               BbGnmReady::OverlapWait::SubmissionDone,
           "the done signal follows the settle");

    // An admitted draw whose record the table could not hold makes the submission uncaptured.
    g_mode.store(1, std::memory_order_release);
    BbGnmReady::SubmitAdmitDraw(Job(20, 0x3000));
    BbGnmReady::EndAdmitSubmission(20, true);
    BbGnmReady::DrainAdmitWorkers();
    expect(BbGnmReady::AdmitSettledStamp() == 20, "the refusal settles");
    expect(!BbGnmShadow::RecordTable::SubmissionCaptured(20),
           "a failed record publish is a refused submission, not a silent capture");

    // A refused admission owes no record, so the submission's note is not a table refusal.
    g_mode.store(2, std::memory_order_release);
    BbGnmReady::SubmitAdmitDraw(Job(21, 0x4000));
    BbGnmReady::EndAdmitSubmission(21, true);
    BbGnmReady::DrainAdmitWorkers();
    expect(BbGnmReady::AdmitSettledStamp() == 21, "the plain refusal settles");
    expect(BbGnmShadow::RecordTable::SubmissionCaptured(21),
           "a draw refused by the admission is not a record-publish failure");

    BbGnmReady::SetAdmitVerdictForTest(nullptr);
    BbGnmReady::SetAdmitWorkersForTest(-1);
    BbGnmReady::SetOverlapForTest(-1);
    BbGnmReady::SetScanOffCapturedForTest(-1);
    BbGnmReady::SetAdmitRecordForTest(-1);

    if (failures == 0) {
        std::printf("ready admit workers: order, empty submission, table refusal and admission "
                    "refusal PASS\n");
    }
    return failures == 0 ? 0 : 1;
}
