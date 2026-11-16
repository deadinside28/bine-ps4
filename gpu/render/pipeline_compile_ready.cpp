// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_cache.h"
#include <atomic>
#include <cstdio>
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pipeline_store.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gate.h"
#include "render/v2_vertex_pull.h"
#include "render/shader_v2.h"
#include "common/hash.h"
#include "shader/info.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan {
const V2ProgramModule* PipelineCache::ReadyModule(const Shader::Info& info,
    std::span<const u32> code, u64 state, const GcnV2::Spirv::VertexStageInfo* vertex,
    const GcnV2::Spirv::FragmentStageInfo* fragment,
    const GcnV2::Spirv::FloatModes& modes, bool worker, u64& key) {
    if (suppress_ready_ || !V2Ready::Available() || !ShaderV2::Allowed(info.pgm_hash) ||
        info.pgm_hash == 0x38d65b32ull) {
        return nullptr;
    }
    state = V2Ready::StageState(state, profile.sparse_page_shift, ShaderV2::ReadyImagesWanted(),
                                ShaderV2::ReadyVerifyWanted());
    key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(info.pgm_hash, u32(info.sw_stage), state));
    if (!worker) CompileV2Module(info, code, state, vertex, fragment, modes,
        nullptr, false, false, nullptr, nullptr, false, true);
    const auto* module = FindV2ModuleByKey(key);
    if (!module || !module->ready) return nullptr;
    if (!worker && info.pgm_base != 0) {
        BbGnmReady::PublishReadyStage({
            .pgm_addr = info.pgm_base,
            .pgm_hash = info.pgm_hash,
            .sw_stage = u32(info.sw_stage),
            .stage_state = state,
            .root_ptr_mask = module->ready_root_mask,
            .root_read_bytes = module->ready_root_bytes,
            .sharp_ud_mask = module->ready_sharp_ud_mask,
            .force_degamma = module->ready_force_degamma,
            .has_images = !module->ready_resources.empty(),
            .ready = true,
            .resources = module->ready_resources,
        });
    }
    if (V2Ready::StageTouchesCe(module->ready_root_mask, info.UserData(),
                               module->ready_root_bytes)) {
        if (!worker) V2Ready::NoteReadySelection(false, "ce");
        return nullptr;
    }
    if (!V2Ready::StageRootsBacked(module->ready_root_mask, info.UserData(),
                                   module->ready_root_bytes) ||
        !V2Ready::StageInlineBuffersBacked(module->descriptors, info.UserData())) {
        if (!worker) V2Ready::NoteReadySelection(false, "unbacked");
        return nullptr;
    }
    if (!module->ready_resources.empty() &&
        !BbGnmReady::IsStageAdmitted(u32(info.sw_stage), info.pgm_hash, state)) {
        if (!worker) V2Ready::NoteReadySelection(false, "gnm_unadmitted");
        return nullptr;
    }
    return module;
}

const V2ProgramModule* PipelineCache::ReadyVertexModule(const Shader::Info& info,
    std::span<const u32> code, u64 state, const GcnV2::Spirv::VertexStageInfo& vertex,
    const GcnV2::Spirv::FloatModes& modes, bool worker, u64& key, bool& pulled) {
    pulled = false;
    GcnV2::Spirv::VertexStageInfo pulled_state;
    if (V2VertexPull::MakePulled(info, vertex, pulled_state)) {
        // Keyed under the plain state too: the plain state names the current V# formats, which
        // the pulled module does not depend on, so this only adds variants, never aliases.
        const u64 pulled_hash = HashCombine(state, ShaderV2::VertexStageHash(pulled_state));
        if (const auto* module = ReadyModule(info, code, pulled_hash, &pulled_state, nullptr,
                                             modes, worker, key)) {
            pulled = true;
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
                std::printf("V2 vertex pull: program %#llx, %zu attributes pulled\n",
                            (unsigned long long)info.pgm_hash, pulled_state.pulled.size());
            }
            return module;
        }
    }
    return ReadyModule(info, code, state, &vertex, nullptr, modes, worker, key);
}
}
