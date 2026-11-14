// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/raster_internal.h"
#include <algorithm>
#include <cstring>
#include "render/v2_ready.h"
#include "render/v2_bind_tables.h"
#include "shader/abi_v2/ready.h"

namespace Vulkan {
void Rasterizer::PrepareReadyResources(const Pipeline& pipeline, DrawBindingContext& ctx) {
    ctx.ClearDescriptorWrites();
    ctx.pipeline_is_compute = false;
    // The camera remains a CPU reader; only its two known plan slots are resolved, rather
    // than enumerating and binding every V#. CE roots never reach this path.
    const auto* plan = pipeline.V2MotionPlan(u32(Shader::SwStage::Vertex));
    if (!universal_camera_draw || !V2MotionWanted() || !plan || !plan->Valid()) return;
    const auto& stage = pipeline.GetStage(Shader::SwStage::Vertex);
    const auto descriptors = pipeline.V2Descriptors(u32(stage.sw_stage));
    for (u32 slot : {plan->camera_slot, plan->projection_slot}) {
        if (slot >= descriptors.size()) continue;
        const auto& descriptor = descriptors[slot];
        if (descriptor.kind == ShaderV2::DescriptorKind::Constants) {
            const auto ud = stage.UserData();
            const u32 root = descriptor.source[0];
            if (root + 1 >= ud.size()) continue;
            const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
            NoteV2Motion(pipeline, stage, descriptor, address,
                         descriptor.immediate[0] + descriptor.dwords * 4u, 0, true);
        } else if (descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            std::array<u32, 8> words{};
            if (!V2BindTables::Resolve(descriptor, stage.UserData(), words)) continue;
            Gcn::Buffer sharp;
            std::memcpy(&sharp, words.data(), sizeof(sharp));
            NoteV2Motion(pipeline, stage, descriptor, sharp.base_address, sharp.GetSize(),
                         sharp.GetStride(), false);
        }
    }
}

void Rasterizer::RecordReadyBindings(const Pipeline& pipeline, DrawBindingContext& ctx) {
    Shader::AbiV2::ReadyPushData push;
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) continue;
        auto& ud = stage->sw_stage == Shader::SwStage::Vertex ? push.vs_ud : push.ps_ud;
        const auto source = stage->UserData();
        std::copy_n(source.begin(), std::min(ud.size(), source.size()), ud.begin());
    }
    push.xoffset = ctx.push_data.xoffset;
    push.yoffset = ctx.push_data.yoffset;
    push.xscale = ctx.push_data.xscale;
    push.yscale = ctx.push_data.yscale;
    push.motion_param = ctx.push_data.motion_param;
    push.scene_size = ctx.push_data.scene_size;
    const auto zero = V2Ready::ZeroBda();
    push.zero_bda_lo = u32(zero);
    push.zero_bda_hi = u32(zero >> 32);
    V2Ready::MarkBoundThisPass();
    V2Ready::RecordPushes(scheduler, push);
    BbStats::v2_ready_draws.fetch_add(1, std::memory_order_relaxed);
    V2Ready::NoteReadyDraw(true);
}
}
