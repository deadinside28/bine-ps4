// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the compact capture record table (BB_GNM_READY_CAPTURE*). One record per
// Ready-admitted draw carries only what the record admission verdict reads (both stages'
// program addresses and user data with their valid/library masks) and the draw's own
// arguments; the full register State is not copied. A record is reused only when it was
// consumed or its submission was decoded; an unconsumed live record is never overwritten
// (the table grows, and at the cap the whole submission is marked uncaptured).
#pragma once

#include <array>
#include <cstdint>

#include "resources/ready_draw_admission.h"

namespace BbGnmShadow {

/// One compact capture record: the admission verdict's inputs plus the draw's own arguments.
struct CaptureRecord {
    std::uint64_t packet = 0; ///< guest address of the draw packet (the join key)
    std::uint64_t stamp = 0;  ///< the submission
    std::uint64_t index_addr = 0; ///< drawIndex's index buffer address
    std::uint32_t count = 0;
    std::uint32_t op = 0;
    std::uint32_t kind = 0; ///< the libGnm call kind (drawIndexAuto/drawIndex/...)
    BbResources::RecordedDrawState admission;
};

namespace RecordTable {

/// Publishes one record. False when the table cannot hold it without reusing an unread record:
/// the whole submission is then uncaptured (the caller must run the scan for it).
bool Publish(const CaptureRecord& record);

/// BB_V2_READY_ADMIT_WORKERS: more than one thread publishes (the verdict pool). Off, Publish
/// takes no lock; the caller sets it once, before the pool's first record, and never clears it.
void SetMultiWriter(bool on);

/// Finds the record for (packet, stamp) and marks it consumed: its slot may then be reused by a
/// later publish. False when it was never published or its slot was already reused. A record an
/// earlier execution of the same packet consumed may still be returned until its slot is reused:
/// a repeated draw compares against it again.
bool Find(std::uint64_t packet, std::uint64_t stamp, CaptureRecord& out);

/// The command processor is about to decode `stamp`: records of a lower stamp can never be
/// asked for again and their slots may be reused. Monotonic.
void RetireBefore(std::uint64_t stamp);

/// Diagnostics: a draw the fold saw before the scan published its decision (no record is
/// published for it, and in 3b it goes to the scan). Kept apart from the records.
void NoteUnready(std::uint64_t packet, std::uint64_t stamp);
bool WasUnready(std::uint64_t packet, std::uint64_t stamp);

/// Per-submission accounting after the fold: how many Ready draws wanted a record, how many got
/// one, whether a publish failed (`refused`) and whether the fold walked the whole submission
/// (`complete`). The note ring is smaller than the stamp space: old stamps lose their note.
void NoteSubmission(std::uint64_t stamp, std::uint32_t ready_draws, std::uint32_t records,
                    bool refused, bool complete);

/// Whether every Ready draw of the submission got a record: a publish never failed, the fold
/// walked the whole submission, and the note is still in the ring. A draw the fold saw before
/// the scan's decision is not Ready at fold and is not covered: 3b must still fall back to Find.
bool SubmissionCaptured(std::uint64_t stamp);

/// Diagnostics only: any record with this packet under another stamp (a key or reuse mismatch
/// rather than a missing draw call). Scans the table; call it for a handful of misses.
bool FindAnyStamp(std::uint64_t packet);

struct Stats {
    std::uint64_t published = 0;         ///< records claimed
    std::uint64_t consumed = 0;          ///< records found and consumed
    std::uint64_t overwritten_unread = 0; ///< a live unconsumed record was reused (must be 0)
    std::uint64_t refused = 0;           ///< publishes that could not claim a slot
    std::uint64_t dropped_on_grow = 0;   ///< live records a grow could not reinsert (should be 0)
    std::uint64_t submissions = 0;       ///< submissions folded with a record note
    std::uint64_t uncaptured = 0;        ///< of those, not every Ready draw got a record
    std::uint64_t unready = 0;           ///< draws the fold saw before their decision
    std::uint64_t slots = 0;             ///< current table size
    std::uint64_t grows = 0;
};

/// Exchanges the counters (a report window).
Stats TakeStats();

/// Test-only: frees the table and the retire list.
void Reset();

#if defined(BB_GNM_STATE_TEST)
/// Test-only: resets with a small table (`initial_slots`, growth cap twice that) so growth and
/// refusal are exercised without filling the production 50 MiB table.
void ResetForTest(std::uint32_t initial_slots);
#endif

} // namespace RecordTable
} // namespace BbGnmShadow
