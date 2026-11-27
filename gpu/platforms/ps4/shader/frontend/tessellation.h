// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: the tessellation constants buffer the PS4 driver binds for hull
// and domain shaders (sizes and offsets of the control point and patch regions in LDS).
#pragma once

#include "platform/ps4_core_api.h"

namespace Shader {

struct TessellationDataConstantBuffer {
    u32 ls_stride = 0;         ///< input control point stride
    u32 hs_cp_stride = 0;      ///< output control point stride (ls_stride if the hull passes through)
    u32 num_patches = 0;       ///< patches in the thread group
    u32 hs_output_base = 0;    ///< LDS offset of the output control points (0 for passthrough)
    u32 patch_const_size = 0;  ///< 16 * per-patch attributes
    u32 patch_const_base = 0;  ///< hs_output_base + patch_output_size
    u32 patch_output_size = 0; ///< output control point stride * output control points
    f32 off_chip_tessellation_factor_threshold = 0.0f;
    u32 first_edge_tess_factor_index = 0;
};

/// The buffer's dwords by name.
enum class TessConstantAttribute : u32 {
    LsStride = 0,
    HsCpStride = 1,
    HsNumPatch = 2,
    HsOutputBase = 3,
    PatchConstSize = 4,
    PatchConstBase = 5,
    PatchOutputSize = 6,
    OffChipTessellationFactorThreshold = 7,
    FirstEdgeTessFactorIndex = 8,
};

} // namespace Shader
