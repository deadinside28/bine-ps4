// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_cache.h"
#include <cstring>
#include <tuple>
#include "common/hash.h"
#include "cp/command_processor.h"
#include "gnm_lib/bbport_game_async.h"
#include "render/v2_ready.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/draw_sharps.h"

namespace Vulkan {
u64 PipelineCache::ReadyFetchSpec(const Shader::Info& info,
    const Shader::Gcn::FetchShaderData* fetch, Shader::DrawSharps* capture) const {
    u64 hash = FetchDrawSpec(fetch);
    u32 count = 0;
    if (fetch) for (const auto& attr : fetch->attributes) {
        const auto sharp = attr.GetSharp(info);
        u32 word3 = 0;
        std::memcpy(&word3, reinterpret_cast<const u8*>(&sharp) + 12, 4);
        hash = HashCombine(hash, u64(word3));
        hash = HashCombine(hash, u64(sharp.GetNumberFmt()) | (u64(sharp.GetNumberConversion()) << 32));
        if (capture && count < capture->vertex_attributes.sharps.size()) {
            capture->vertex_attributes.sharps[count] = sharp;
        }
        ++count;
    }
    if (capture) {
        capture->vertex_attributes.info = &info;
        capture->vertex_attributes.count = count;
        capture->vertex_attributes.valid = true;
    }
    return hash;
}

const GraphicsPipeline* PipelineCache::TryReadySelection(RememberedHeader& h,
    Shader::DrawSharps* capture) {
    if (suppress_ready_ || !V2Ready::Available() || sel.indirect || !h.vs) return nullptr;
    bool candidate = false;
    for (const auto& v : h.variants) candidate |= v.pipeline && v.pipeline->UsesReady();
    if (!candidate) return nullptr;
    const auto& regs = liverpool->regs;
    if (MotionPossible(regs) && MotionWanted(&h.vs->info)) return nullptr;
    for (auto [program, hash, hw] : {
        std::tuple{h.vs, h.vs_hash, Shader::HwStage::Vertex},
        std::tuple{h.ps, h.ps_hash, Shader::HwStage::Fragment}}) {
        const auto* pgm = regs.ProgramForStage(u32(hw));
        if (!program) {
            if (pgm && pgm->Address<u32*>()) return nullptr;
            continue;
        }
        if (!pgm || !pgm->Address<u32*>() || !LooksLikeProgram(pgm->Address<u32*>(), hw, true)) return nullptr;
        const auto params = Gcn::GetParams(*pgm);
        if (params.hash != hash) return nullptr;
        program->info.pgm_base = params.Base();
        program->info.user_data = params.user_data;
    }
    if (h.vs->info.has_fetch_shader && program_write_sync) {
        const auto* code = Shader::Gcn::GetFetchShaderCode(h.vs->info, h.vs->info.fetch_shader_sgpr_base);
        if (!code) return nullptr;
        program_write_sync(reinterpret_cast<VAddr>(code), 256);
    }
    const auto* fetch = Shader::Gcn::ParseFetchShaderRef(h.vs->info);
    if (h.vs->info.has_fetch_shader && !fetch) return nullptr;
    const auto spec = ReadyFetchSpec(h.vs->info, fetch, capture);
    for (const auto& v : h.variants) {
        if (!v.pipeline || !v.pipeline->UsesReady() || v.ready_fetch != spec ||
            !V2Ready::PipelineAllowed(*v.pipeline)) continue;
        sel.motion = false;
        ++remembered_hits;
        ++draw_memo_hits;
        V2Ready::NoteReadySelection(true);
        return v.pipeline;
    }
    return nullptr;
}
}
