// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the recorded pass and its verdict (plan 2b-2b, slice S2). The fold of the libGnm record
// cuts the draw stream into passes by the recorded target signature and publishes each pass with
// its draws: the pipeline key the admission slot names, the read-only cache lookup of that key, the
// draw arguments and both stages' user data. A pass is certified when every draw of it was admitted
// from the record, its key resolved to a Ready pipeline and no task, port task or special draw
// crossed it; slice S3 will let stage A skip a certified draw. BB_PASS_RECORD_DECIDE=shadow builds
// the record and joins it with stage B's choice without writing a single command; off is a static
// false and costs nothing.
#pragma once

#include <cstdint>

namespace BbGnmShadow {
struct PassDraw;
struct PassEvent;
struct PassPortTask;
} // namespace BbGnmShadow

namespace Vulkan {

class PipelineCache;

namespace ReadyKeyShadow {
struct RecordKey;
} // namespace ReadyKeyShadow

namespace PassRecord {

/// BB_PASS_RECORD_DECIDE (read once): "shadow" (S2) or "1" (S3, not implemented yet).
[[nodiscard]] bool Enabled();
/// "=shadow": the record is built and compared; the draw path is unchanged.
[[nodiscard]] bool Shadow();

/// The cache the fold searches; called once from the rasterizer before the first submission.
void SetCache(PipelineCache* bine_cache);

// The producer (the fold thread) and the consumer (stage B) both run under the pass shadow's ring
// lock (gpu/render/ready_pass_shadow.cpp), so the record's own state needs no second lock.

/// Fold thread: one recorded draw, the key the admission slot named and its pass's target
/// signature; a stream event; an ordered task the port queued itself.
void InsertRecorded(const BbGnmShadow::PassDraw& bine_draw,
                    const ReadyKeyShadow::RecordKey& bine_key, std::uint64_t bine_signature);
void NoteRecordedEvent(const BbGnmShadow::PassEvent& bine_event);
void NotePortTask(const BbGnmShadow::PassPortTask& bine_task);

/// Stage B thread: the pipeline it picked for the draw and whether the pass began there, a
/// packet-less (special) draw of the stamp and whether it began a pass, and a task.
void NoteStageBDraw(std::uint64_t bine_pipeline, std::uint64_t bine_keyHash, bool bine_hasKey,
                    bool bine_ready, std::uint64_t bine_packet, std::uint64_t bine_stamp,
                    bool bine_begins);
void NoteStageBSpecial(std::uint64_t bine_stamp, bool bine_begins);
void NoteStageBTask();

/// Prints and resets one window (from the pass shadow's report, under the same lock).
void Report();

} // namespace PassRecord
} // namespace Vulkan
