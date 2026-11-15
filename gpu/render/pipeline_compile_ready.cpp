// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_cache.h"
#include "render/pipeline_store.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gate.h"
#include "shader/info.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan {
const V2ProgramModule* PipelineCache::ReadyModule(const Shader::Info& info,
    std::span<const u32> code, u64 state, const GcnV2::Spirv::VertexStageInfo* vertex,
    const GcnV2::Spirv::FragmentStageInfo* fragment,
    const GcnV2::Spirv::FloatModes& modes, bool worker, u64& key) {
    if (!V2Ready::Available() || !ShaderV2::Allowed(info.pgm_hash) ||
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
    if (V2Ready::StageTouchesCe(module->ready_root_mask, info.UserData(),
                               module->ready_root_bytes)) {
        V2Ready::NoteReadySelection(false, "ce");
        return nullptr;
    }
    return module;
}
}
