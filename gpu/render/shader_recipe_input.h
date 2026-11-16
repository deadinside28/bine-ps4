// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <span>
#include "common/types.h"
namespace Vulkan::PipelineStore { struct V2Input; }
namespace BbShaderRebuild {
// Current native inputs omit V# format snapshots and session-address relocation. Refuse
// those records before generation, including when a future translator accepts null sharps.
bool PortableRecipeInput(const Vulkan::PipelineStore::V2Input& input, std::span<const u32> code);
}
