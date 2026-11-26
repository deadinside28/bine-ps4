// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/gnm_fold_record.h"

#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"

namespace BbGnmShadow {
namespace {

bool PublishRecorded(void*, std::uint64_t packet, std::uint64_t stamp,
                     const BbResources::RecordedDrawState& draw) noexcept {
    const bool admitted = BbGnmReady::PublishRecordedAdmission(draw, packet, stamp);
    // BB_V2_READY_STITCH_OVERLAP: the draw's decision (slot published or refused) wakes its
    // BeginDraw wait. No-op unless the flag is on.
    BbGnmReady::NoteOverlapDraw(packet, stamp, admitted);
    return admitted;
}

void NoteSubmission(void*, bool captured, bool workers, const FoldContext& mirror,
                    const std::uint32_t* words, std::uint32_t dwords, std::uint64_t guest_dcb,
                    std::uint64_t stamp) noexcept {
    BbGnmReady::NoteFoldedSubmission(captured, workers, mirror, words, dwords, guest_dcb, stamp);
}

// BB_V2_READY_ADMIT_WORKERS: the fold snapshots a draw's inputs and closes the submission; the
// pool computes the verdict, publishes the slot and the record (gnm_lib/bbport_gnm_ready_workers).
bool AdmitOnWorkers(void*) noexcept {
    return BbGnmReady::AdmitWorkersActive();
}

void EnqueueDraw(void*, const FoldDrawJob& job) noexcept {
    BbGnmReady::SubmitAdmitDraw(job);
}

void CloseSubmission(void*, std::uint64_t stamp, bool complete) noexcept {
    BbGnmReady::EndAdmitSubmission(stamp, complete);
}

const FoldRecordHooks kHooks{&PublishRecorded, &NoteSubmission, &AdmitOnWorkers, &EnqueueDraw,
                             &CloseSubmission, nullptr};

} // namespace

void InstallFoldRecordHooks() {
    if (!BbGnmReady::RecordAdmissionWanted()) {
        return;
    }
    SetFoldRecordHooks(&kHooks);
}

} // namespace BbGnmShadow
