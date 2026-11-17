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
    std::uint32_t index_offset = 0; ///< DRAW_INDEX_OFFSET_2's offset
    std::uint32_t op = 0;
    std::uint32_t kind = 0; ///< the libGnm call kind (drawIndexAuto/drawIndex/...)
    BbResources::RecordedDrawState admission;
};

namespace RecordTable {

/// A slot the publish could not claim without overwriting an unread live record; the caller
/// marks the whole submission uncaptured and leaves it to the scan.
enum Refusal : std::uint32_t {
    RefusalNone = 0,
    RefusalTableFull, ///< the table reached its cap with every probed slot live
};

/// Publishes one record. False when the table cannot hold it without reusing an unread record:
/// the whole submission is then uncaptured (the caller must run the scan for it).
bool Publish(const CaptureRecord& record);

/// Finds and consumes the record for (packet, stamp). False when it was never published, was
/// already consumed, or belonged to a submission the decoder already passed.
bool Find(std::uint64_t packet, std::uint64_t stamp, CaptureRecord& out);

/// The command processor is about to decode `stamp`: records of a lower stamp can never be
/// asked for again and their slots may be reused. Monotonic.
void RetireBefore(std::uint64_t stamp);

/// Diagnostics: a draw the fold saw before the scan published its decision (no record is
/// published for it, and in 3b it goes to the scan). Kept apart from the records.
void NoteUnready(std::uint64_t packet, std::uint64_t stamp);
bool WasUnready(std::uint64_t packet, std::uint64_t stamp);

/// Per-submission accounting: after the fold, whether every draw that needed a record got one.
void NoteSubmission(std::uint64_t stamp, std::uint32_t draws, std::uint32_t records,
                    bool refused);

/// Whether the whole submission is captured: a publish never failed. False when the table hit
/// its cap (the submission must go to the scan) or the note is older than the note ring.
bool SubmissionCaptured(std::uint64_t stamp);

/// Diagnostics only: any record with this packet under another stamp (a key or reuse mismatch
/// rather than a missing draw call). Scans the table; call it for a handful of misses.
bool FindAnyStamp(std::uint64_t packet);

struct Stats {
    std::uint64_t published = 0;         ///< records claimed
    std::uint64_t consumed = 0;          ///< records found and consumed
    std::uint64_t overwritten_unread = 0; ///< a live unconsumed record was reused (must be 0)
    std::uint64_t refused = 0;           ///< publishes that could not claim a slot
    std::uint64_t submissions = 0;       ///< submissions folded with a record note
    std::uint64_t uncaptured = 0;        ///< of those, at least one publish failed
    std::uint64_t unready = 0;           ///< draws the fold saw before their decision
    std::uint64_t slots = 0;             ///< current table size
    std::uint64_t grows = 0;
};

/// Exchanges the counters (a report window).
Stats TakeStats();

/// Test-only: frees the table and the retire list.
void Reset();

} // namespace RecordTable
} // namespace BbGnmShadow
