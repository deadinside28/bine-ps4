// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the GPU thread's side of a recorded span. A span is taken out of the
// directory before the command processor walks the draw packet it starts at; this file decides
// whether the span's recorded pass still fits the live state and, if it does, executes it.
#pragma once

#include "common/types.h"
#include "gcn/regs.h"

namespace BbCp {
class CommandProcessor;
}
namespace Vulkan {
class GraphicsPipeline;
class Pipeline;
class Rasterizer;
namespace GameVkDirect {

struct RecordedSpan;

/// Fast preconditions, then the execution itself (`Rasterizer::ExecuteGameVkSpan`). A rejected
/// or verified span is recycled by the callee; a taken span is never left owned.
[[nodiscard]] bool TryExecuteSpan(Rasterizer& rasterizer, BbCp::CommandProcessor& cp,
                                  Gcn::Regs& regs, RecordedSpan& span) noexcept;

/// Verify mode: remembers the span's expected delta and the packet address its walk resumes at.
void VerifyArm(const RecordedSpan& span, const u32* end) noexcept;
/// Verify mode: when `at` is the armed end, compares the expected deltas with `regs`.
void VerifyCheck(const u32* at, const Gcn::Regs& regs) noexcept;
/// Verify mode: the draw's selected pipeline and the base offsets it is drawn with must be the
/// ones the recorded draw carries (the register comparison alone cannot see an aliased pipeline,
/// and the register delta cannot see a base vertex/instance read from the fetch shader SGPRs or
/// the DRAW_INDEX_OFFSET_2 index offset the ordinary path resolves the index buffer with; only a
/// mismatch is counted).
void VerifyPipeline(const GraphicsPipeline& pipeline, u32 first_vertex, u32 first_instance,
                    u32 index_offset) noexcept;
/// Verify mode: Report starts a new window; the per-window limit of printed mismatch details
/// restarts so the steady-state draws are not crowded out by the loading screens.
void ResetVerifyWindow() noexcept;
/// Verify mode: a span's packets are being walked normally; no other span may be armed.
[[nodiscard]] bool VerifyArmed() noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
