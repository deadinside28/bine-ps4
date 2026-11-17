// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the command processor's render-target hand-off to the Ready by-value registry. The
// signature is over the raw CB/DB register blocks the draw will use, so a pass that re-binds the
// same targets but issues hundreds of draws inserts once, not per draw. BB_READY_VALUE_REGISTRY
// off makes this a cached-bool check.
#include <array>
#include <cstring>

#include "cp/command_processor.h"
#include "resources/ready_target_registry.h"
#include "resources/ready_value_key.h"
#include "resources/ready_value_registry.h"

namespace BbCp {

void CommandProcessor::NoteReadyTargets() {
    if (!BbResources::ReadyValues::TargetsWanted()) {
        return;
    }
    using namespace BbResources::ReadyValues;
    constexpr size_t ColorDwords = sizeof(Gcn::ColorBuffer) / sizeof(u32);
    constexpr size_t DepthDwords = sizeof(Gcn::DepthBuffer) / sizeof(u32);
    static_assert(sizeof(Gcn::ColorBuffer) % sizeof(u32) == 0);
    static_assert(sizeof(Gcn::DepthBuffer) % sizeof(u32) == 0);

    u64 signature = MixHash(regs.color_target_mask.raw);
    std::array<u32, ColorDwords> color_words{};
    bool color_bound[Gcn::NUM_COLOR_BUFFERS]{};
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        color_bound[i] = regs.color_target_mask.GetMask(i) != 0 &&
                         regs.color_buffers[i].Address() != 0;
        if (!color_bound[i]) {
            continue;
        }
        std::memcpy(color_words.data(), &regs.color_buffers[i], sizeof(Gcn::ColorBuffer));
        signature = HashWords(color_words.data(), u32(ColorDwords), signature ^ i);
        signature = MixHash(signature ^ last_cb_extent[i].raw);
    }
    const bool depth_bound = regs.depth_buffer.DepthValid();
    std::array<u32, DepthDwords> depth_words{};
    if (depth_bound) {
        std::memcpy(depth_words.data(), &regs.depth_buffer, sizeof(Gcn::DepthBuffer));
        signature = HashWords(depth_words.data(), u32(DepthDwords), signature ^ 0x9e37u);
        signature = MixHash(signature ^ last_db_extent.raw);
        // The depth view decides the registered slice range; a view change is a new target.
        static_assert(sizeof(Gcn::DepthView) == sizeof(u32));
        u32 depth_view_raw = 0;
        std::memcpy(&depth_view_raw, &regs.depth_view, sizeof(depth_view_raw));
        signature = MixHash(signature ^ depth_view_raw);
    }
    if (signature == ready_targets_signature) {
        return;
    }
    ready_targets_signature = signature;

    DrawTargets targets{};
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        if (!color_bound[i]) {
            continue;
        }
        const Gcn::ColorBuffer& cb = regs.color_buffers[i];
        DrawTargetDesc& target = targets.targets[targets.count++];
        target.base = cb.Address();
        target.width = last_cb_extent[i].width;
        target.height = last_cb_extent[i].height;
        target.depth = cb.NumSlices();
        target.format = cb.info.raw;
        target.kind = 0;
        target.index = u8(i);
    }
    if (depth_bound) {
        const Gcn::DepthBuffer& db = regs.depth_buffer;
        DrawTargetDesc& target = targets.targets[targets.count++];
        target.base = db.DepthAddress();
        target.width = last_db_extent.width;
        target.height = last_db_extent.height;
        target.depth = regs.depth_view.NumSlices();
        target.format = u32(db.z_info.format);
        target.kind = 1;
        target.index = 0;
    }
    NoteDrawTargets(targets);
}

} // namespace BbCp
