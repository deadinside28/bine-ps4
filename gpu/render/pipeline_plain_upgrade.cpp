// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_plain_upgrade.h"

#include <atomic>

#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pipeline.h"
#include "render/pipeline_cache.h"
#include "render/shader_v2.h"
#include "render/v2_ready_gate.h"
#include "shader/info.h"

namespace Vulkan {

u64 ReadyPublishGeneration(const Program* vertex, const Program* fragment) {
    const u64 vs = vertex != nullptr
        ? vertex->ready_publish_gen.load(std::memory_order_relaxed) : 0;
    const u64 ps = fragment != nullptr
        ? fragment->ready_publish_gen.load(std::memory_order_relaxed) : 0;
    return (vs << 32) | ps;
}

bool PlainUpgradeDue(u64& seen, u64 current) {
    if (seen == current) {
        return false;
    }
    seen = current;
    return true;
}

bool PlainUpgradeAdmissionOpen(const GraphicsPipeline& pipeline, u64 vs_v2_state,
                               u64 ps_v2_state, u32 page_shift) {
    // Only the admission refusal can be lifted by this draw's slot: a module or memory refusal
    // has no Ready variant to take, and the draw-time gates are asked by the full selection.
    if (pipeline.UsesReady() || pipeline.ReadyRefusal() != ShaderV2::ReadyRefusal::GateGnm) {
        return false;
    }
    // A Ready pair needs both stages admitted; one stage that is not is the refusal the next
    // selection would record, and re-asking on it every draw would be the hot-path cost this
    // upgrade exists to avoid. A stage without a v2 state (the module found none) is skipped.
    bool probed = false;
    for (const auto* stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        const u32 sw_stage = u32(stage->sw_stage);
        const u64 raw = sw_stage == u32(Shader::SwStage::Vertex)      ? vs_v2_state
                      : sw_stage == u32(Shader::SwStage::Fragment)    ? ps_v2_state
                                                                     : 0;
        if (raw == 0) {
            continue;
        }
        const u64 state = V2Ready::StageState(raw, page_shift, ShaderV2::ReadyImagesWanted(),
                                              ShaderV2::ReadyVerifyWanted());
        if (!BbGnmReady::ProbeStageAdmitted(sw_stage, stage->pgm_hash, state)) {
            return false;
        }
        probed = true;
    }
    return probed;
}

void PipelineCache::NoteReadyStagePublished(u64 pgm_hash, u32 sw_stage) {
    // The publication runs on the draw thread that owns program_cache (a Ready module compiled
    // by a draw-preparation worker is never published: ReadyModule skips the publish for it).
    const auto found = program_cache.find(pgm_hash);
    if (found == program_cache.end()) {
        return;
    }
    Program& program = *found->second;
    if (u32(program.info.sw_stage) != sw_stage) {
        return;
    }
    program.ready_publish_gen.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Vulkan
