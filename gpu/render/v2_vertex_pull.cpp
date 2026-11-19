// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_vertex_pull.h"

#include <array>
#include <cstdio>
#include <cstring>

#include "render/multi_draw.h"
#include "render/pass_light.h"
#include "render/pipeline.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shim/bb_env.h"

namespace Vulkan::V2VertexPull {

namespace {
/// The formats spirv_vertex_pull.cpp decodes (raw V# fields, before any Vulkan remap).
bool Decodable(u32 dfmt, u32 nfmt) {
    switch (dfmt) {
    case 1: case 2: case 3: case 4: case 5: case 6: case 9:
    case 10: case 11: case 12: case 13: case 14:
        break;
    default:
        return false;
    }
    if (nfmt <= 5) {
        return true;
    }
    if (nfmt != 7) {
        return false; // SNORM_NZ, sRGB and the rest keep the vertex input path
    }
    // Float data: 32-bit, half, the packed small floats, and the 8-bit "float" passed as uint
    // (RemapNumberFormat). 8_8, 8_8_8_8 and 2_10_10_10 have no float form.
    return dfmt != 3 && dfmt != 10 && dfmt != 9;
}

VAddr TablePointer(std::span<const u32> ud, u32 sgpr_base) {
    return u64(ud[sgpr_base]) | (u64(ud[sgpr_base + 1] & 0xFFFFu) << 32);
}

/// BB_GAME_VK_DIRECT=1/on/true/verify: the recorder's secondaries bind pulled pipelines only
/// (a fixed-function vertex input would make the draw ineligible), so the switch follows it.
bool GameVkDirectRequested() {
    static const bool on = [] {
        const char* value = bb_env("BB_GAME_VK_DIRECT");
        return value != nullptr &&
               (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
                std::strcmp(value, "true") == 0 || std::strcmp(value, "verify") == 0);
    }();
    return on;
}

/// Each guest range the pulled module of `pipeline` reads for this user data; stops at the
/// first `visit` returning false. False also when a range cannot be bounded.
bool ForEachRange(const Pipeline& pipeline, std::span<const u32> vs_ud,
                  const std::function<bool(VAddr, u64)>& visit);
} // namespace

bool Wanted() {
    // BB_PASS_LIGHT_VERTEX=pull is the pass-light experiment's way in: the pulled module is the
    // only draw form that makes a light draw's vertex cost disappear. A pulled pipeline keeps the
    // kStageVertexPulled flag in the Ready key, not a StageState bit, so the gate sees it as the
    // module it is. BB_GAME_VK_DIRECT records secondaries only for pipelines without a
    // fixed-function vertex input, so it pulls unless BB_V2_READY_VERTEX_PULL=0 says otherwise.
    static const bool on = [] {
        if (!ShaderV2::ReadyWanted()) {
            return false;
        }
        return bb_env_on("BB_V2_READY_VERTEX_PULL") || PassLight::VertexPull() ||
               (GameVkDirectRequested() && !bb_env_off("BB_V2_READY_VERTEX_PULL"));
    }();
    return on;
}

bool MakePulled(const Shader::Info& vs, const GcnV2::Spirv::VertexStageInfo& in,
                GcnV2::Spirv::VertexStageInfo& out) {
    if (!Wanted() || !vs.has_fetch_shader ||
        (in.motion_vectors && !ShaderV2::ReadyMotionWanted())) {
        return false;
    }
    const Shader::Gcn::FetchShaderData* fetch = Shader::Gcn::ParseFetchShaderRef(vs);
    if (fetch == nullptr || fetch->attributes.empty()) {
        return false;
    }
    out = in;
    out.attributes.clear();
    out.pulled.clear();
    for (const auto& attrib : fetch->attributes) {
        if (attrib.sgpr_base >= 15 || attrib.instance_data > 3) {
            return false;
        }
        const auto sharp = attrib.GetSharp(vs);
        if (!Decodable(u32(sharp.data_format), u32(sharp.num_format))) {
            return false;
        }
        out.pulled.push_back({
            .dest_vgpr = attrib.dest_vgpr,
            .sgpr_base = attrib.sgpr_base,
            .dword_offset = attrib.dword_offset,
            .inst_offset = attrib.inst_offset,
            .instance_data = attrib.instance_data,
            .data_format = attrib.data_format,
            .num_format = attrib.num_format,
        });
    }
    return true;
}

bool NoteReads(const Pipeline& pipeline, std::span<const u32> vs_ud,
               const std::function<void(VAddr, u64)>& note) {
    if (!pipeline.VertexPulled() || pipeline.IsCompute()) {
        return true;
    }
    return ForEachRange(pipeline, vs_ud, [&](VAddr base, u64 bytes) {
        note(base, bytes);
        return true;
    });
}

bool DataBacked(const Pipeline& pipeline, std::span<const u32> vs_ud) {
    if (!pipeline.VertexPulled() || pipeline.IsCompute()) {
        return true;
    }
    // As StageInlineBuffersBacked for a storage V#: the module reads the data through the
    // guest page table, so every range must be mapped there, or the draw takes the old path.
    return ForEachRange(pipeline, vs_ud, [](VAddr base, u64 bytes) {
        return V2Ready::IsReadyRangeBacked(base, bytes);
    });
}

namespace {
bool ForEachRange(const Pipeline& pipeline, std::span<const u32> vs_ud,
                  const std::function<bool(VAddr, u64)>& visit) {
    const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
    if (!fetch.has_value()) {
        return false;
    }
    for (const auto& attrib : fetch->attributes) {
        if (u32(attrib.sgpr_base) + 1 >= vs_ud.size()) {
            return false;
        }
        const VAddr table = TablePointer(vs_ud, attrib.sgpr_base);
        if (table == 0) {
            continue; // the module reads the zero page
        }
        std::array<u32, 4> words{};
        V2BindTables::Snapshot(table + u64(attrib.dword_offset) * 4, 16, words);
        const VAddr base = u64(words[0]) | (u64(words[1] & 0xFFu) << 32);
        const u64 stride = (words[1] >> 16) & 0x3FFFu;
        const u64 size = stride == 0 ? u64(words[2]) : u64(words[2]) * stride;
        if (base == 0 || words[2] == 0) {
            continue;
        }
        // The last element may be wider than the stride; 16 bytes is the widest format.
        const u64 span = u64(attrib.inst_offset) + size + 16;
        if (span > (256ull << 20)) {
            return false;
        }
        if (!visit(base, span)) {
            return false;
        }
    }
    return true;
}
} // namespace

void EnsureVertexInput(Scheduler& scheduler, bool dynamic_input) {
    if (!dynamic_input) {
        return;
    }
    auto& state = scheduler.GetMultiDrawState();
    const u64 cb_ep = scheduler.CommandBufferEpoch();
    if (state.vi_cb_epoch == cb_ep) {
        return;
    }
    state.vi_cb_epoch = cb_ep;
    state.vi_num_bindings = 0;
    state.vi_num_attrs = 0;
    scheduler.Record([](vk::CommandBuffer cmdbuf) { cmdbuf.setVertexInputEXT({}, {}); });
}

} // namespace Vulkan::V2VertexPull

namespace Vulkan::V2VertexPull {
void NoteDraw() {
    static u64 draws = 0; // the recording thread only
    if ((++draws & 0xFFFFu) == 0) {
        std::printf("V2 vertex pull: %llu draws recorded pulled\n", (unsigned long long)draws);
    }
}
} // namespace Vulkan::V2VertexPull
