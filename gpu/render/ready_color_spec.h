// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstring>
#include "render/pipeline.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/abi_v2/spec_constants.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {
inline Shader::AbiV2::PackedDynamicColorSpec ReadyColorSpec(const Pipeline& pipeline) {
    if (!BbToggle::GplFsDynamicSpec() || pipeline.IsCompute() || pipeline.IsMultiStageReady()) {
        return {};
    }
    const auto& key = static_cast<const GraphicsPipeline&>(pipeline).GetGraphicsKey();
    return Shader::AbiV2::EncodeDynamicColorSpec(
        key.color_buffers, key.mrt_mask, !bb_env_off("BB_GPL_CANONICAL_COLOR_SPEC"));
}

inline bool StoreReadyColorSpec(const Pipeline& pipeline, Shader::AbiV2::UserClipPlanes& planes) {
    const auto spec = ReadyColorSpec(pipeline);
    if (!spec.needs_row_fallback) {
        return false;
    }
    constexpr auto offset = Shader::AbiV2::DynamicColorSpecRowClipDwordBase * sizeof(u32);
    static_assert(offset + sizeof(spec.words) <= sizeof(planes));
    std::memcpy(reinterpret_cast<u8*>(&planes) + offset, spec.words.data(), sizeof(spec.words));
    return true;
}
} // namespace Vulkan
