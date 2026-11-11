// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: what BB_FAST_DRAW_STATE's stage B cache holds for the command buffer's dynamic
// state (viewports, scissors, depth/stencil, blend, primitive assembly). Rasterizer::UpdateDynamicState
// reads the pipeline's colour write masks and nothing else from it, so a draw that changes only
// the masks records one command instead of rebuilding the state.
#pragma once

#include <array>
#include <cstring>

#include "common/types.h"
#include "gcn/regs_targets.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class GraphicsPipeline;

/// The inputs UpdateDynamicState last built the command buffer state from (stage B only; invalid
/// while another path set the state).
struct DynamicStateCache {
    u64 epoch = ~0ull;
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> write_masks{};
    /// BB_FAST_DRAW_STATE=pipeline: the pipeline the state was built from (the keying before the
    /// write masks replaced it, kept for an A/B on one binary).
    const GraphicsPipeline* pipeline = nullptr;
    bool indexed = false;
    bool feedback_loop = false;
    std::array<float, 2> jitter{};
    std::array<float, 2> scale{};
    bool valid = false;

    /// The packet's epoch and every input UpdateDynamicState reads besides the pipeline's colour
    /// write masks: whether rebuilding the state from these inputs would change nothing.
    /// `bine_noDirty`: CommitWith would emit nothing now.
    [[nodiscard]] bool SameBase(u64 bine_epoch, bool bine_indexed, bool bine_feedbackLoop,
                                const std::array<float, 2>& bine_jitter,
                                const std::array<float, 2>& bine_scale,
                                bool bine_noDirty) const noexcept {
        return valid && epoch == bine_epoch && indexed == bine_indexed &&
               feedback_loop == bine_feedbackLoop &&
               std::memcmp(jitter.data(), bine_jitter.data(), sizeof(jitter)) == 0 &&
               std::memcmp(scale.data(), bine_scale.data(), sizeof(scale)) == 0 && bine_noDirty;
    }
};

} // namespace Vulkan
