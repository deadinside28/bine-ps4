// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_VK_GAME_SECONDARIES: the tail of a certified Ready pass recorded into one native Vulkan
// 1.3 secondary command buffer. The pass-opening draw stays on the primary (it resolves the
// render targets and begins the pass); once every later draw of the record is recorded, the
// primary's instance is closed and the same state is re-begun with
// VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT and eLoad (Vulkan 1.3 without
// VK_KHR_maintenance7 may not mix inline draws and executeCommands in one instance), the
// secondary is executed there and the pass is closed again. Dynamic state is not inherited, so
// the capture invalidates it and the first secondary draw emits all of it.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace Vulkan {

class Instance;
class Scheduler;
struct PipelineRenderingFormats;
struct RenderState;

namespace VkGameSecondaries {

/// BB_VK_GAME_SECONDARIES=1 (read once): off costs one cached bool per pass.
[[nodiscard]] bool Enabled();

/// Number of draws recorded and executed through secondary buffers since the last window.
struct Counters {
    std::uint64_t passes{0};       ///< secondary buffers recorded and executed
    std::uint64_t draws{0};        ///< draws in them
    std::uint64_t refused{0};      ///< passes whose preflight refused the secondary
    std::uint64_t aborted{0};      ///< captures discarded after an illegal command
};
[[nodiscard]] Counters Snapshot();
/// Prints one window's counters when the feature is on (PassRecord::Report's window).
void Report();

/// Starts a capture for `draw_count` draws (the pass after its opening draw). `formats` are the
/// first draw's pipeline formats, already checked against every draw of the pass; the open
/// render pass is the primary's. False: the feature is off, a capture is already open, or no
/// buffer is free.
bool Begin(Scheduler& scheduler, const Instance& instance, const PipelineRenderingFormats& formats);

/// Whether a capture is recording on this thread.
[[nodiscard]] bool Active() noexcept;

/// Ends the capture and executes it: the primary's pass is closed, re-begun with the
/// secondary-contents bit and eLoad, gets vkCmdExecuteCommands and is closed; the next draw of
/// the same state resumes it without clearing. `draws` is the number of draws the capture
/// recorded. False (the buffer was released and the caller must replay the pass inline) when an
/// illegal command was recorded.
[[nodiscard]] bool Execute(Scheduler& scheduler, const RenderState& primary_state, u32 draws);

/// Drops the capture before Execute: the buffer is returned to the pool unrecorded-by-the-GPU.
/// Why a capture was abandoned (Report prints the counts): every one of these is a command that a
/// RENDER_PASS_CONTINUE secondary cannot hold, so the buffer is discarded and the pass replayed
/// inline.
enum class AbortReason : u32 {
    PassBegin,   ///< a draw began another render pass
    PassEnd,     ///< a draw ended the pass (a profiler mark before a stamp, a resolve)
    SegmentCut,  ///< the stream cut a segment (HandOver)
    Sync,        ///< SyncRecording needed every command in the command buffer
    Direct,      ///< EnterDirectMode: a raw command buffer was needed
    Submission,  ///< a submission was requested inside the pass
    PendingOps,  ///< deferred operations (dead images/buffers) had to run
    Ordered,     ///< an ordered task (a copy or a fence signal)
    Transfer,    ///< a buffer/image transfer or a barrier inside the pass
    Query,       ///< an occlusion query command (begin/end/reset/resolve) inside the pass
    NonReady,    ///< a draw fell back to its non-Ready twin (no V# snapshot for it)
    Count,
};

/// Drops the recording of `scheduler`'s open capture: the owner discards the buffer and replays the
/// pass inline.
void Abort(Scheduler& scheduler, const RenderState& primary_state);

/// Counts one abandoned capture by the command that refused it.
void NoteAbort(AbortReason bine_reason) noexcept;
/// Counts one candidate pass whose preflight refused the secondary before Begin.
void NoteRefused() noexcept;
/// Destroys the recorders this scheduler created (Scheduler's destructor, after its threads
/// stopped; the device is still alive).
void ReleaseScheduler(const Scheduler& scheduler);

} // namespace VkGameSecondaries
} // namespace Vulkan
