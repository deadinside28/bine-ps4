// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the register words UpdateDynamicState reads. Stage A advances a draw packet's
// epoch only when one of those words changes; Stage B then rebuilds the draw's dynamic state only
// when that epoch (or one of the state's other inputs) changed.
#pragma once

#include <algorithm>
#include <bitset>
#include <memory>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"

namespace Vulkan {

using DynamicStateWordMask = std::bitset<Gcn::Regs::NumRegs>;
using DynamicStateBlockMask = std::bitset<Gcn::RegDirty::NumBlocks>;

/// The register words UpdateDynamicState reads: viewports and scissors, depth and stencil, blend
/// constants, primitive assembly, rasterization, and VGT_PRIMITIVE_TYPE (uconfig). A word outside
/// this set cannot change what UpdateDynamicState produces.
[[nodiscard]] inline DynamicStateWordMask DynamicStateRegWords(const Gcn::Regs& regs) {
    DynamicStateWordMask words;
    const auto* const base = reinterpret_cast<const u8*>(regs.reg_array.data());
    const auto mark = [&](const auto& field) {
        const size_t first = size_t(reinterpret_cast<const u8*>(&field) - base) / sizeof(u32);
        const size_t count = (sizeof(field) + sizeof(u32) - 1) / sizeof(u32);
        for (size_t word = first; word < first + count; ++word) {
            words.set(word);
        }
    };
    // Viewport and scissor state (UpdateViewportScissorState).
    mark(regs.window_offset);
    mark(regs.window_scissor);
    mark(regs.screen_scissor);
    mark(regs.generic_scissor);
    mark(regs.viewport_scissors);
    mark(regs.viewports);
    mark(regs.viewport_control);
    mark(regs.mode_control);
    // Culling and clipping (UpdatePrimitiveState and IsClipDisabled).
    mark(regs.clipper_control);
    mark(regs.polygon_control);
    mark(regs.primitive_type);
    mark(regs.enable_primitive_restart);
    mark(regs.primitive_restart_index);
    // Depth, stencil and depth bias (UpdateDepthStencilState).
    mark(regs.depth_render_control);
    mark(regs.depth_render_override);
    mark(regs.depth_buffer);
    mark(regs.depth_bounds_min);
    mark(regs.depth_bounds_max);
    mark(regs.depth_control);
    mark(regs.stencil_control);
    mark(regs.stencil_ref_front);
    mark(regs.stencil_ref_back);
    mark(regs.poly_offset);
    // Blending, and the line width (UpdateColorBlendingState, UpdateRasterizationState).
    mark(regs.blend_constants);
    mark(regs.line_control);
    return words;
}

[[nodiscard]] inline DynamicStateBlockMask DynamicStateRegBlocks(const Gcn::Regs& regs) {
    const DynamicStateWordMask words = DynamicStateRegWords(regs);
    DynamicStateBlockMask blocks;
    for (size_t word = 0; word < Gcn::Regs::CompactNumWords; ++word) {
        if (words.test(word)) {
            blocks.set(word / Gcn::RegDirty::BlockWords);
        }
    }
    return blocks;
}

/// The same masks, from the fields' offsets alone (the values do not matter).
[[nodiscard]] inline const DynamicStateWordMask& DynamicStateWords() {
    static const DynamicStateWordMask mask = [] {
        const auto regs = std::make_unique<Gcn::Regs>();
        return DynamicStateRegWords(*regs);
    }();
    return mask;
}

[[nodiscard]] inline const DynamicStateBlockMask& DynamicStateBlocks() {
    static const DynamicStateBlockMask mask = [] {
        const auto regs = std::make_unique<Gcn::Regs>();
        return DynamicStateRegBlocks(*regs);
    }();
    return mask;
}

/// Stage A's epoch: it advances only when the dynamic-state words in a register delta changed.
/// A block carries draw parameters that UpdateDynamicState does not read (VGT_NUM_INDICES shares
/// VGT_PRIMITIVE_TYPE's block, VGT_INDX_OFFSET the blend and viewport block): comparing the
/// marked words keeps those writes from rebuilding every draw's state.
class DynamicStateEpoch {
public:
    /// The packet's epoch after `dirty`; the first call initializes the snapshot.
    [[nodiscard]] u64 Next(const Gcn::Regs& regs, const Gcn::RegDirty& dirty) {
        if (!initialized) {
            *snapshot = regs;
            initialized = true;
            return epoch;
        }
        if (dirty.reset) {
            // CLEAR_STATE: the words may be back at their defaults; rebuild the snapshot (its
            // words only: the rest of the file is irrelevant here) and let Stage B rebuild too.
            for (const u32 word : Words()) {
                snapshot->CompactData()[word] = regs.CompactData()[word];
            }
            return ++epoch;
        }
        if ((dirty.blocks & DynamicStateBlocks()).none()) {
            return epoch;
        }
        const DynamicStateWordMask& words = DynamicStateWords();
        const DynamicStateBlockMask& watched_blocks = DynamicStateBlocks();
        bool changed = false;
        dirty.ForEachBlock([&](size_t block) {
            if (!watched_blocks.test(block)) {
                return;
            }
            const size_t first = block * Gcn::RegDirty::BlockWords;
            const size_t last = std::min(first + Gcn::RegDirty::BlockWords, size_t(Gcn::Regs::CompactNumWords));
            for (size_t word = first; word < last; ++word) {
                if (!words.test(word) || regs.CompactData()[word] == snapshot->CompactData()[word]) {
                    continue;
                }
                changed = true;
                snapshot->CompactData()[word] = regs.CompactData()[word];
            }
        });
        if (changed) {
            ++epoch;
        }
        return epoch;
    }

private:
    static const std::vector<u32>& Words() {
        static const std::vector<u32> words = [] {
            std::vector<u32> list;
            const DynamicStateWordMask& mask = DynamicStateWords();
            for (u32 word = 0; word < Gcn::Regs::CompactNumWords; ++word) {
                if (mask.test(word)) {
                    list.push_back(word);
                }
            }
            return list;
        }();
        return words;
    }

    u64 epoch = 0;
    bool initialized = false;
    std::unique_ptr<Gcn::Regs> snapshot = std::make_unique<Gcn::Regs>();
};

} // namespace Vulkan
