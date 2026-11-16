// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_DRAW_POOL=shadow, stage 2b-2a. The fold of the libGnm records (the
// BB_GNM_READY_CAPTURE stream) builds a RecordedPass for every pass it cuts: the signature, the
// start, the ordered draws with the GraphicsPipelineKey the admission slot names and the draw
// arguments. A read-only PipelineCache::FindGraphicsPipeline resolves each key; stage B publishes
// the pipeline it actually picked for the same packet and submission stamp. This module joins the
// two and reports how much of the frame is already a "whole pass of Ready draws with a found
// pipeline" — the class the pool will record in 2b-2b. It writes no commands and changes no
// state; with the flag off it is a static false and costs nothing.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace BbGnmShadow {
struct PassDraw;
struct PassEvent;
struct PassPortTask;
} // namespace BbGnmShadow

namespace Vulkan {
class PipelineCache;
struct GraphicsPipelineKey;

namespace ReadyKeyShadow {
struct RecordKey;
} // namespace ReadyKeyShadow

namespace ReadyDrawPool {

/// BB_V2_READY_DRAW_POOL=shadow (read once; also turns the pass/key capture on).
[[nodiscard]] bool Enabled();

/// The cache the producer searches (the rasterizer's); called once before the first submission.
void SetCache(PipelineCache* bine_cache);

/// Fold thread: a recorded draw with the key assembled from its admission slot, a stream event,
/// and an ordered task the port queued itself (the side channel).
void InsertRecorded(const BbGnmShadow::PassDraw& bine_draw,
                    const ReadyKeyShadow::RecordKey& bine_key);
void NoteRecordedEvent(const BbGnmShadow::PassEvent& bine_event);
void NotePortTask(const BbGnmShadow::PassPortTask& bine_task);

/// Stage B thread: the pipeline it picked for the draw and its pass cut. The key is only
/// meaningful when `bine_hasKey`; it lets the report split a mismatch into its key fields.
void NoteStageBDraw(std::uint64_t bine_pipeline, std::uint64_t bine_packet,
                    std::uint64_t bine_stamp, std::uint64_t bine_signature,
                    std::uint64_t bine_keyHash, const GraphicsPipelineKey& bine_key,
                    bool bine_hasKey, bool bine_ready, bool bine_begins,
                    std::uint8_t bine_reason, std::uint32_t bine_refusal,
                    std::uint32_t bine_refusalStage);
void NoteStageBTask(bool bine_boundary);
void NoteStageBDispatch();

/// Prints and resets the window's counters (from the stage B thread).
void Report();

} // namespace ReadyDrawPool
} // namespace Vulkan
