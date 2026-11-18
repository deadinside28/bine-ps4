// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <string>
#include "common/types.h"

namespace GcnV2::Ir { struct Program; }

namespace Vulkan::V2Ready {
[[nodiscard]] u64 StageState(u64 state, u32 page_shift, bool allow_images, bool verify,
                             bool scene_mip_bias = false, bool multistage = false);
/// The initial live subset requires bounded, direct UD roots or proven library SRTs.
bool RootSpans(const GcnV2::Ir::Program& program, u16& mask,
               std::array<u32, 16>& bytes, std::string& reason);
}
