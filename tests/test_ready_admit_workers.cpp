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
#include <mutex>
#include <thread>
#include <vector>

#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_record_table.h"

namespace {

/// BB_PASS_RECORD_WORKERS: what the pass record received, in the order it received it. The fold
/// queues the stream, the pool publishes it at the settle with the draw's admitted bit.
struct Delivered {
    bool draw = false;
    std::uint64_t stamp = 0;
    std::uint64_t packet = 0;
    bool ready = false;
};
std::mutex g_delivered_mutex;
std::vector<Delivered> g_delivered;
std::atomic<size_t> g_delivered_count{0};
std::atomic<int> g_delivered_after_done{0};

/// The submission's done signal and its settled stamp must not be visible while its pass stream
/// is still being published: stage B is released by that signal and joins the draws at once.
void NoteDeliveryOrder(std::uint64_t stamp) {
    if (BbGnmReady::AdmitSettledStamp() >= stamp) {
        g_delivered_after_done.fetch_add(1, std::memory_order_relaxed);
    }
}

void TestDrawSink(const BbGnmShadow::PassDraw& draw) {
    NoteDeliveryOrder(draw.stamp);
    std::lock_guard lock{g_delivered_mutex};
    g_delivered.push_back({true, draw.stamp, draw.packet, draw.ready});
    g_delivered_count.fetch_add(1, std::memory_order_release);
}
void TestEventSink(const BbGnmShadow::PassEvent& event) {
    NoteDeliveryOrder(event.stamp);
    std::lock_guard lock{g_delivered_mutex};
    g_delivered.push_back({false, event.stamp, event.packet, false});
    g_delivered_count.fetch_add(1, std::memory_order_release);
}

std::vector<Delivered> DeliveredSoFar() {
    std::lock_guard lock{g_delivered_mutex};
    return g_delivered;
}

std::atomic<bool> g_first_go{false};
std::atomic<bool> g_later_entered{false};
std::atomic<bool> g_stream_go{false};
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
    case 3: // the streaming test: one draw is held, the prefix must not wait for it
        if (job.packet == 0x10028) {
            g_stream_go.wait(false, std::memory_order_acquire);
        }
        admitted = true;
        recorded = job.record;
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

/// Bounded wait for the pass sink to receive `count` entries.
bool WaitDelivered(size_t count, std::chrono::milliseconds limit) {
    const auto start = std::chrono::steady_clock::now();
    while (g_delivered_count.load(std::memory_order_acquire) < count) {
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

    // BB_PASS_RECORD_WORKERS: the fold's pass stream. Events and draws are queued in stream
    // order (an event before/between draws, a draw, an event); the pool must deliver exactly
    // that order and each draw's own admitted bit when the submission settles.
    BbGnmShadow::SetPassSink(&TestDrawSink, &TestEventSink);
    BbGnmShadow::PassEvent event;
    event.stamp = 10;
    event.packet = 0x900;
    event.op = 0x12;
    event.cls = 1;
    BbGnmShadow::QueuePassEventForTest(10, event);
    BbGnmShadow::PassDraw pass_draw;
    pass_draw.stamp = 10;
    pass_draw.packet = 0x1000;
    BbGnmShadow::QueuePassDrawForTest(10, pass_draw);
    event.packet = 0x901;
    BbGnmShadow::QueuePassEventForTest(10, event);
    pass_draw.packet = 0x1001;
    BbGnmShadow::QueuePassDrawForTest(10, pass_draw);
    pass_draw.stamp = 11;
    pass_draw.packet = 0x2000;
    BbGnmShadow::QueuePassDrawForTest(11, pass_draw);

    // Two submissions, the later one's draw finishing first. The earlier draw is held, so nothing
    // may settle: the done value the waiters read would then name a submission still open.
    auto first = Job(10, 0x1000);
    first.pass_draw_index = 0;
    auto second = Job(10, 0x1001);
    second.pass_draw_index = 1;
    auto later = Job(11, 0x2000);
    later.pass_draw_index = 0;
    BbGnmReady::SubmitAdmitDraw(first);
    BbGnmReady::SubmitAdmitDraw(second);
    BbGnmReady::SubmitAdmitDraw(later);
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
    {
        const std::vector<Delivered> delivered = DeliveredSoFar();
        expect(delivered.size() == 5, "the pass stream is published once, in full");
        if (delivered.size() == 5) {
            expect(!delivered[0].draw && delivered[0].stamp == 10 &&
                       delivered[0].packet == 0x900,
                   "the event before the first draw keeps its place");
            expect(delivered[1].draw && delivered[1].stamp == 10 &&
                       delivered[1].packet == 0x1000 && delivered[1].ready,
                   "the first draw follows its event with its admitted bit");
            expect(!delivered[2].draw && delivered[2].stamp == 10 &&
                       delivered[2].packet == 0x901,
                   "the event between the draws keeps its place");
            expect(delivered[3].draw && delivered[3].stamp == 10 &&
                       delivered[3].packet == 0x1001 && delivered[3].ready,
                   "the second draw keeps its place");
            expect(delivered[4].draw && delivered[4].stamp == 11 &&
                       delivered[4].packet == 0x2000 && delivered[4].ready,
                   "the later submission follows in submission order");
        }
        expect(g_delivered_after_done.load(std::memory_order_relaxed) == 0,
               "the pass stream is published before the submission's done signal");
    }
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

    // A refused admission owes no record, so the submission's note is not a table refusal. Its
    // pass draw must carry ready=false (the fold does not guess the verdict).
    g_mode.store(2, std::memory_order_release);
    BbGnmShadow::PassDraw refused_draw;
    refused_draw.stamp = 21;
    refused_draw.packet = 0x4000;
    BbGnmShadow::QueuePassDrawForTest(21, refused_draw);
    auto refused_job = Job(21, 0x4000);
    refused_job.pass_draw_index = 0;
    BbGnmReady::SubmitAdmitDraw(refused_job);
    BbGnmReady::EndAdmitSubmission(21, true);
    BbGnmReady::DrainAdmitWorkers();
    expect(BbGnmReady::AdmitSettledStamp() == 21, "the plain refusal settles");
    expect(BbGnmShadow::RecordTable::SubmissionCaptured(21),
           "a draw refused by the admission is not a record-publish failure");
    {
        const std::vector<Delivered> delivered = DeliveredSoFar();
        expect(!delivered.empty() && delivered.back().draw && delivered.back().stamp == 21 &&
                   delivered.back().packet == 0x4000 && !delivered.back().ready,
               "a refused draw reaches the pass record with ready=false");
    }

    // BB_PASS_RECORD_STREAM: the pool publishes the decided prefix of a submission's pass stream
    // while the fold still has not closed it; the tail and the submit-end event come with the
    // final flush, exactly once, before the done signal.
    BbGnmReady::ResetAdmitWorkersForTest();
    BbGnmReady::SetPassStreamForTest(1);
    expect(BbGnmReady::PassStreamWanted(), "the stream override turns prefix publishing on");
    const size_t base = DeliveredSoFar().size();
    const std::uint64_t stream_stamp = 30;
    constexpr std::uint32_t kStreamDraws = 48;
    for (std::uint32_t i = 0; i < kStreamDraws; ++i) {
        BbGnmShadow::PassDraw stream_draw;
        stream_draw.stamp = stream_stamp;
        stream_draw.packet = 0x10000 + i;
        expect(BbGnmShadow::QueuePassDrawForTest(stream_stamp, stream_draw) == i,
               "the stream draw index follows the fold's order");
    }
    BbGnmShadow::PassEvent stream_end;
    stream_end.stamp = stream_stamp;
    stream_end.packet = 0x9000;
    stream_end.cls = BbGnmShadow::PassEventSubmitEnd;
    BbGnmShadow::QueuePassEventForTest(stream_stamp, stream_end);
    g_mode.store(3, std::memory_order_release);
    for (std::uint32_t i = 0; i < kStreamDraws; ++i) {
        auto stream_job = Job(stream_stamp, 0x10000 + i);
        stream_job.pass_draw_index = i;
        BbGnmReady::SubmitAdmitDraw(stream_job);
    }
    // Draws 0..31 are decided (two full batches), 32..39 wait for the batch and 40..47 for the
    // held verdict: the pool must publish the prefix now, with the submission still open.
    expect(WaitDelivered(base + 32, std::chrono::seconds(2)),
           "the decided prefix reaches the pass record before the submission closes");
    expect(BbGnmReady::AdmitPending(stream_stamp) &&
               BbGnmReady::AdmitSettledStamp() < stream_stamp,
           "the streamed submission is still open");
    {
        const std::vector<Delivered> got = DeliveredSoFar();
        for (size_t i = 0; i < 32 && base + i < got.size(); ++i) {
            expect(got[base + i].draw && got[base + i].packet == 0x10000 + i &&
                       got[base + i].ready,
                   "the prefix arrives in fold order with its verdicts");
        }
        bool end_seen = false;
        for (size_t i = base; i < got.size(); ++i) {
            end_seen = end_seen || !got[i].draw;
        }
        expect(!end_seen, "the submit-end event waits for the final flush");
    }
    g_stream_go.store(true, std::memory_order_release);
    g_stream_go.notify_all();
    BbGnmReady::EndAdmitSubmission(stream_stamp, true);
    BbGnmReady::DrainAdmitWorkers();
    expect(BbGnmReady::AdmitSettledStamp() >= stream_stamp, "the streamed submission settles");
    {
        const std::vector<Delivered> got = DeliveredSoFar();
        const size_t tail = got.size() - base;
        expect(tail == kStreamDraws + 1,
               "the tail and one submit-end event are published exactly once");
        if (tail == kStreamDraws + 1) {
            for (size_t i = 0; i < kStreamDraws; ++i) {
                expect(got[base + i].draw && got[base + i].packet == 0x10000 + i &&
                           got[base + i].ready,
                       "the whole stream arrives in order");
            }
            expect(!got.back().draw && got.back().packet == 0x9000,
                   "the submit-end event closes the stream");
        }
        expect(g_delivered_after_done.load(std::memory_order_relaxed) == 0,
               "no part of the stream follows the done signal");
    }
    BbGnmReady::SetPassStreamForTest(-1);

    BbGnmReady::SetAdmitVerdictForTest(nullptr);
    BbGnmReady::SetAdmitWorkersForTest(-1);
    BbGnmReady::SetOverlapForTest(-1);
    BbGnmReady::SetScanOffCapturedForTest(-1);
    BbGnmReady::SetAdmitRecordForTest(-1);

    if (failures == 0) {
        std::printf("ready admit workers: order, empty submission, table refusal, admission "
                    "refusal and streamed pass prefixes PASS\n");
    }
    return failures == 0 ? 0 : 1;
}
