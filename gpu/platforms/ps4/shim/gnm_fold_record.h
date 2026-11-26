// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the fold-side entry points of the Ready admission from the record
// (BB_V2_READY_ADMIT_RECORD=1 with BB_V2_READY_SCAN_OFF_CAPTURED=1). The shim owns the fold and
// must build without the libGnm layer (gnm-state-test), so the calls go through function
// pointers the command processor installs; the Ready module implements them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "resources/ready_draw_admission.h"
#include "shim/gnm_state.h"

namespace BbGnmShadow {

/// The folded register words the fallback scan needs after a captured submission: the two
/// 20-word stage blocks and their user-data library masks, i.e. what the skipped PM4 scan's
/// mirror would have learned from the same submission.
struct FoldContext {
    std::array<std::uint32_t, 20> ps_words{}; ///< SPI_SHADER_PGM_LO_PS..USER_DATA_PS_15
    std::array<std::uint32_t, 20> vs_words{}; ///< SPI_SHADER_PGM_LO_VS..USER_DATA_VS_15
    std::array<std::uint32_t, 20> gs_words{}; ///< SPI_SHADER_PGM_LO_GS..USER_DATA_GS_15
    std::array<std::uint32_t, 20> es_words{}; ///< SPI_SHADER_PGM_LO_ES..USER_DATA_ES_15
    std::array<std::uint32_t, 20> hs_words{}; ///< SPI_SHADER_PGM_LO_HS..USER_DATA_HS_15
    std::array<std::uint32_t, 20> ls_words{}; ///< SPI_SHADER_PGM_LO_LS..USER_DATA_LS_15
    std::uint32_t ps_valid = 0;               ///< bit i: the fold has ps_words[i]
    std::uint32_t vs_valid = 0;
    std::uint32_t gs_valid = 0;
    std::uint32_t es_valid = 0;
    std::uint32_t hs_valid = 0;
    std::uint32_t ls_valid = 0;
    std::uint32_t stage_enable = 0;           ///< VGT_SHADER_STAGES_EN
    std::uint32_t stage_enable_known = 1;     ///< 1 when stage_enable is known (u32: zero padding)
    std::uint16_t ps_lib = 0; ///< bit i: the packet that wrote ps_words[4 + i] was a libGnm call
    std::uint16_t vs_lib = 0;
    std::uint16_t gs_lib = 0;
    std::uint16_t es_lib = 0;
    std::uint16_t hs_lib = 0;
    std::uint16_t ls_lib = 0;
};
static_assert(sizeof(FoldContext) == 524);

/// One draw's admission inputs, snapshotted by the fold for BB_V2_READY_ADMIT_WORKERS. The fold
/// thread fills it and hands it off; the marker fields of the compact record are copied here
/// because the marker ring is written by the game thread. `record` is the fold's publish-range
/// answer (an indirect-called buffer brings its own range, so its draws publish records too).
struct FoldDrawJob {
    std::uint64_t packet = 0;
    std::uint64_t stamp = 0;
    std::uint64_t index_addr = 0;
    std::uint32_t count = 0;
    std::uint32_t op = 0;
    std::uint32_t kind = 0; ///< the libGnm call kind; 0 when the packet's marker was evicted
    /// BB_PASS_RECORD_WORKERS: the index of this draw in the submission's queued pass stream,
    /// filled by the worker with the verdict's `admitted` when the submission settles.
    std::uint32_t pass_draw_index = ~0u;
    bool record = false;
    BbResources::RecordedDrawState draw;
};

/// The record admission's calls into the fold. Null (the default) keeps the old path: the fold
/// asks the scan's `ready_lookup` for every draw and publishes no verdict of its own.
struct FoldRecordHooks {
    /// Per draw, before the draw's pass record is published: the admission verdict computed from
    /// the recorded state, with the admission slot published for an admitted draw. True when the
    /// draw is admitted (this is the draw's `ready`).
    bool (*publish)(void* ctx, std::uint64_t packet, std::uint64_t stamp,
                    const BbResources::RecordedDrawState& draw) noexcept = nullptr;
    /// After the fold, once per submission: `captured` is true when every draw the record
    /// admitted got a record. Captured: the mirror learns the folded context. Not captured: the
    /// fallback scan walks the same words and publishes this submission's slots. `workers` is the
    /// fold's own answer to `admit_workers` (which also checks the pass sinks): the policy owner
    /// of the note and the done signal must see that answer, not a second query of the flag.
    void (*note_submission)(void* ctx, bool captured, bool workers, const FoldContext& mirror,
                            const std::uint32_t* words, std::uint32_t dwords,
                            std::uint64_t guest_dcb, std::uint64_t stamp) noexcept = nullptr;
    /// BB_V2_READY_ADMIT_WORKERS: the verdicts of this fold go to the worker pool. The fold then
    /// snapshots each draw (`enqueue_draw`), publishes no verdict/record itself and closes the
    /// submission with `end_submission`.
    bool (*admit_workers)(void* ctx) noexcept = nullptr;
    /// Hands one draw's inputs to the workers (instead of `publish`).
    void (*enqueue_draw)(void* ctx, const FoldDrawJob& job) noexcept = nullptr;
    /// The walk of `stamp` is over; no more draws will be enqueued (`complete` the walk's answer).
    void (*end_submission)(void* ctx, std::uint64_t stamp, bool complete) noexcept = nullptr;
    void* ctx = nullptr;
};

void SetFoldRecordHooks(const FoldRecordHooks* hooks) noexcept;

[[nodiscard]] const FoldRecordHooks* FoldRecordHooksInstalled() noexcept;

/// BB_V2_READY_ADMIT_WORKERS, worker thread: the compact record of one folded draw when it was
/// admitted and its packet is in the submission's publish range, the unready note otherwise.
/// Returns whether a record was published (a draw the table could not hold is a refusal).
bool PublishFoldedDraw(const FoldDrawJob& job, bool admitted) noexcept;

/// BB_PASS_RECORD_WORKERS, pool thread at the settle (one-shot form): the fold queued this
/// submission's pass events and draws in stream order (it published no `ready` itself);
/// `admitted[i]` is the verdict of the submission's i-th draw (1 rejected, 2 admitted). Called
/// before the submission's done signal, so stage B finds the record when it joins the same draws.
/// The pool now publishes through FlushPassPrefix (streaming prefixes or the final tail).
void FlushPassSubmission(std::uint64_t stamp, const std::uint8_t* admitted,
                         std::size_t count) noexcept;

/// BB_PASS_RECORD_STREAM, pool thread: publishes the ready prefix of `stamp`'s pass stream and
/// keeps the rest queued. `draw_states[i]` is the verdict of draw `first_draw + i` (1 rejected,
/// 2 admitted, 0 pending — a prefix never contains a pending draw); entries are published in
/// stream order up to the first draw at or past `ready_draws`. `finish_submission` takes the
/// whole tail, including the `PassEventSubmitEnd`, and drops the submission's queue: the caller
/// then publishes the note and the done signal. The sinks run outside every pool lock.
void FlushPassPrefix(std::uint64_t stamp, const std::uint8_t* draw_states,
                     std::size_t first_draw, std::size_t ready_draws,
                     bool finish_submission) noexcept;

/// Unit test (tests/test_ready_admit_workers.cpp): queue one event/draw for `stamp` as the fold
/// does with BB_PASS_RECORD_WORKERS; returns the draw's index in the submission. Never called by
/// the port.
void QueuePassEventForTest(std::uint64_t stamp, const PassEvent& event) noexcept;
std::uint32_t QueuePassDrawForTest(std::uint64_t stamp, const PassDraw& draw) noexcept;

/// Once, from the command processor (the only layer that links both): installs the Ready
/// module's callbacks when the two flags ask for the record admission. No-op otherwise.
void InstallFoldRecordHooks();

} // namespace BbGnmShadow
