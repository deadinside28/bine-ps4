// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "gcn/regs.h"
#include "shader/abi_v2/ready_gpu_prep.h"

namespace Vulkan {

[[nodiscard]] inline bool HasDynamicClipPlanes(const Gcn::Regs& regs) {
    return regs.clipper_control.user_clip_plane_enable != 0 && Gcn::DynamicUserClipPlanes();
}

[[nodiscard]] inline Shader::AbiV2::UserClipPlanes ReadClipPlanes(const Gcn::Regs& regs) {
    Shader::AbiV2::UserClipPlanes planes{};
    for (u32 i = 0; i < planes.size(); ++i) {
        const auto& plane = regs.clip_user_data[i];
        planes[i] = {plane.data_x, plane.data_y, plane.data_z, plane.data_w};
    }
    return planes;
}

inline void FillPrepClipPlanes(Shader::AbiV2::ReadyGpuPrepInput& input, const Gcn::Regs& regs) {
    if (HasDynamicClipPlanes(regs)) {
        input.clip_planes = ReadClipPlanes(regs);
        input.flags |= Shader::AbiV2::ReadyGpuPrepInputClipPlanes;
    }
}

} // namespace Vulkan
