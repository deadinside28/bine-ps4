// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_recipe_input.h"
#include "render/shader_v2_input.h"
#include "shader/runtime_info.h"
#include "shader/v2/pipeline.h"
#include <algorithm>
#include <string>

namespace BbShaderRebuild {
bool PortableRecipeInput(const Vulkan::PipelineStore::V2Input& input, std::span<const u32> code) {
    if (code.empty() || input.vertex.motion_vectors || input.vertex.scene_jitter ||
        input.fragment.motion_vectors || input.num_user_data > 16 ||
        !((input.sw_stage == u32(Shader::SwStage::Vertex) && input.has_vertex && !input.has_fragment) ||
          (input.sw_stage == u32(Shader::SwStage::Fragment) && input.has_fragment && !input.has_vertex)))
        return false;
    GcnV2::Plan::Plan plan;
    std::string reason, detail;
    if (!GcnV2::BuildProgramPlan(code, plan, reason, detail)) return false;
    return std::ranges::none_of(plan.resources, [](const auto& resource) {
        return (resource.usage & GcnV2::Plan::UsageFormatted) != 0;
    });
}
}
