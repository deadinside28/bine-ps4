// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_STITCH_OVERLAP: stage A's per-draw wait for the fold's admission decision. The
// module is driven directly here (no guest, no fold): a decision published for the draw before
// the wait, one published later by another thread, a refusal, the submission's done signal, and
// the bounded wait that runs out and leaves the draw to the plain path.
#include <chrono>
#include <cstdio>
#include <thread>

#include "gnm_lib/bbport_gnm_ready_overlap.h"

int main() {
    using BbGnmReady::OverlapWait;
    int failures = 0;
    const auto expect = [&failures](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };

    BbGnmReady::SetOverlapForTest(1);
    BbGnmReady::ResetOverlapForTest();
    expect(BbGnmReady::StitchOverlapWanted(), "the test override turns the mode on");
    constexpr std::uint64_t kAddr = 0x00000000'1234'5678ull;

    expect(!BbGnmReady::OverlapPendingForStamp(7), "no submission has been announced");
    expect(BbGnmReady::WaitOverlapDraw(kAddr, 7) == OverlapWait::NotNeeded,
           "no announced submission, no wait");

    BbGnmReady::BeginOverlapSubmission(7, true);
    expect(BbGnmReady::OverlapPendingForStamp(7), "the pending submission is named");
    expect(!BbGnmReady::OverlapPendingForStamp(8), "another stamp is not the pending one");
    BbGnmReady::NoteOverlapDraw(kAddr, 7, true);
    expect(BbGnmReady::WaitOverlapDraw(kAddr, 7) == OverlapWait::Decided,
           "a published admitted decision ends the wait without spinning");

    BbGnmReady::BeginOverlapSubmission(8, true);
    BbGnmReady::NoteOverlapDraw(kAddr, 8, false);
    expect(BbGnmReady::WaitOverlapDraw(kAddr, 8) == OverlapWait::Decided,
           "a refusal is a decision too (the draw goes plain, not waiting)");

    BbGnmReady::BeginOverlapSubmission(9, true);
    BbGnmReady::NoteOverlapSubmissionDone(9);
    expect(BbGnmReady::WaitOverlapDraw(kAddr, 9) == OverlapWait::SubmissionDone,
           "the submission's done signal ends a wait without a decision");

    BbGnmReady::BeginOverlapSubmission(10, false);
    expect(!BbGnmReady::OverlapPendingForStamp(10),
           "a submission the fold already finished asks for no waits");

    // The bounded wait: a decision for a draw the fold refuses never comes; the budget ends it and
    // the caller reads the normal lookup (no slot -> plain).
    BbGnmReady::SetOverlapBudgetUsForTest(50);
    BbGnmReady::BeginOverlapSubmission(11, true);
    const auto start = std::chrono::steady_clock::now();
    expect(BbGnmReady::WaitOverlapDraw(0x00000000'2222'0000ull, 11) == OverlapWait::Timeout,
           "no decision, the budget runs out");
    expect(std::chrono::steady_clock::now() - start < std::chrono::seconds(2),
           "the timeout is bounded");
    expect(BbGnmReady::WaitOverlapDraw(0x00000000'3333'0000ull, 11) == OverlapWait::Timeout,
           "the spent budget also covers the submission's later draws");

    // A decision that arrives while the draw waits: another thread stitches it.
    BbGnmReady::SetOverlapBudgetUsForTest(20000);
    BbGnmReady::BeginOverlapSubmission(12, true);
    std::thread fold([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        BbGnmReady::NoteOverlapDraw(kAddr, 12, true);
    });
    const OverlapWait late = BbGnmReady::WaitOverlapDraw(kAddr, 12);
    fold.join();
    expect(late == OverlapWait::Decided, "a decision published while waiting ends the wait");

    BbGnmReady::ResetOverlapForTest();
    BbGnmReady::SetOverlapForTest(-1);
    expect(!BbGnmReady::StitchOverlapWanted(), "the override is dropped");

    if (failures == 0) {
        std::printf("ready overlap: decision, refusal, done, timeout and a late decision PASS\n");
    }
    return failures == 0 ? 0 : 1;
}
