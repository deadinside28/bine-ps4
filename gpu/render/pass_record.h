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

namespace Gcn {
union Regs;
struct RegDirty;
} // namespace Gcn

namespace BbGnmShadow {
struct PassDraw;
struct PassEvent;
struct PassPortTask;
} // namespace BbGnmShadow

namespace Vulkan {

class PipelineCache;
class Rasterizer;

namespace ReadyKeyShadow {
struct RecordKey;
} // namespace ReadyKeyShadow

namespace PassRecord {

/// BB_PASS_RECORD_DECIDE (read once): "shadow" (S2) or "1" (S3). BB_PASS_RECORD_SKIP=1 also
/// turns S3 on; =shadow only builds and compares the record.
[[nodiscard]] bool Enabled();
/// "=shadow" (or no skip flag): the record is built and compared; the draw path is unchanged.
[[nodiscard]] bool Shadow();
/// S3: stage A may skip a certified pass and the pool worker replays it from the record.
[[nodiscard]] bool SkipEnabled();
/// BB_PASS_RECORD_MAX=N: certified passes skipped per frame (0 = no limit).
[[nodiscard]] std::uint32_t MaxPasses();
/// BB_PASS_RECORD_TASKS=1: passes beginning after a task may be skipped too.
[[nodiscard]] bool TasksAllowed();
/// BB_PASS_RECORD_MIXED=1: a draw the record cannot replay no longer excludes the whole target
/// pass; the certified Ready runs on both sides of it are their own subpasses (one stage B pass).
[[nodiscard]] bool MixedAllowed();
/// BB_PASS_RECORD_MOTION=1 with BB_V2_READY_MOTION=1 and BB_V2_JITTER_SHADER=1 (read once): draws
/// with object motion vectors stay in the record's replay instead of being refused as `motion`.
[[nodiscard]] bool MotionAllowed();

enum class SkipAction : std::uint8_t {
    None,    ///< the draw takes the ordinary stage A path
    Marker,  ///< the first draw of a certified pass: stage A sends the marker packet
    Draw,    ///< another skipped draw of the pinned pass (per-draw register delta recorded)
    Refused, ///< the pass looked certified but the pin or the budget refused it
};

struct SkipDecision {
    SkipAction action = SkipAction::None;
    std::uint64_t pass = 0; ///< the record's pass number (Marker/Draw)
};

/// Stage A, before selecting the pipeline: pin the certified pass and take the current draw's
/// register delta. `epoch` is V2Ready::InvalidationEpoch() sampled for this draw. The caller sends
/// the marker packet on Marker and returns immediately on Draw (leaving `dirty` uncleared).
[[nodiscard]] SkipDecision SkipDraw(std::uint64_t packet, std::uint64_t stamp,
                                    const Gcn::Regs& regs, Gcn::RegDirty& dirty,
                                    std::uint64_t epoch);

/// Stage A: this draw is not part of the pass being skipped (a task, a filtered draw, a record
/// mismatch). The replay keeps what stage A already skipped and hands the rest back to the
/// ordinary path; the pool worker waiting for the pass wakes up at once instead of its timeout.
void FlushOpenSkip();

/// The pool worker (or stage B, for a pass it cannot hand over) records the pinned pass from the
/// record: per-draw register deltas applied to `regs`, the recorded user data as the draw's
/// snapshots, then Rasterizer::DrawLight. `light` is the worker's recorder (the sequencer's
/// fallback records the ordinary way). Releases the pin.
std::uint32_t Replay(std::uint64_t pass, Rasterizer& rasterizer, Gcn::Regs& regs, bool light);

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
                    bool bine_begins, bool bine_special);

/// Prints and resets one window (from the pass shadow's report, under the same lock).
void Report();

/// Unit test (tests/test_pass_record_cut.cpp): records one draw whose class the caller names,
/// through the same cut, stage A slot publication and close as InsertRecorded, without the
/// admission/cache lookup those tests cannot provide. Never called by the port.
void TestRecordDraw(std::uint64_t packet, std::uint64_t stamp, std::uint64_t signature,
                    std::uint8_t draw_class);

/// Unit test: the name of the first reason the light replay refuses `draw` ("ok": none), with the
/// motion admission given instead of read from the environment.
[[nodiscard]] const char* TestPlainRefusal(const BbGnmShadow::PassDraw& draw,
                                           const ReadyKeyShadow::RecordKey& key,
                                           bool allow_motion);

} // namespace PassRecord
} // namespace Vulkan
