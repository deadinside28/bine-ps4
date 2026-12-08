// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the GPU thread's side of a recorded span. A span is taken out of the
// directory before the command processor walks the draw packet it starts at; this file decides
// whether the span's recorded pass still fits the live state and, if it does, executes it.
#pragma once

#include <array>
#include <utility>
#include <vector>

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

/// Speculatively applies a span's preamble register writes to `regs` and rolls them back on
/// rejection. When `track_gen` is true, `reg_gen` is bumped on mutation AND bumped again on
/// rollback so cached hashes from the speculative state cannot cause an ABA collision.
struct PreambleGuard {
    u64& reg_gen;
    Gcn::Regs& regs;
    std::array<std::pair<u32, u32>, 64> stack_undo{};
    u32 stack_count = 0;
    std::vector<std::pair<u32, u32>> heap_undo{};
    bool any_mutated = false;
    bool track_reg_gen = false;
    bool committed = false;

    PreambleGuard(u64& gen, Gcn::Regs& r, const std::vector<std::pair<u32, u32>>& delta,
                  bool track_gen)
        : reg_gen{gen}, regs{r}, track_reg_gen{track_gen} {
        for (const auto& [word, value] : delta) {
            if (word >= Gcn::Regs::NumRegs) {
                continue;
            }
            const u32 prev = regs.reg_array[word];
            if (track_reg_gen && prev == value) {
                continue;
            }
            if (stack_count < stack_undo.size()) {
                stack_undo[stack_count++] = {word, prev};
            } else {
                heap_undo.emplace_back(word, prev);
            }
            regs.reg_array[word] = value;
            any_mutated = true;
        }
        if (track_reg_gen && any_mutated) {
            ++reg_gen;
        }
    }
    ~PreambleGuard() {
        if (committed) {
            return;
        }
        for (auto it = heap_undo.rbegin(); it != heap_undo.rend(); ++it) {
            regs.reg_array[it->first] = it->second;
        }
        while (stack_count > 0) {
            const auto [word, prev] = stack_undo[--stack_count];
            regs.reg_array[word] = prev;
        }
        if (track_reg_gen && any_mutated) {
            // Keep reg_gen strictly monotonic on rollback so cached hashes from the
            // speculative preamble cannot collide (ABA) with a subsequent mutation.
            ++reg_gen;
        }
    }
};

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
