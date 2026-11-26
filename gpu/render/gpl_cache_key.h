// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Platform-neutral compatibility key and attachment/specialization limits shared by GPL caches.
#pragma once

#include "bine/shader_frontend_abi.h"
#include "common/types.h"

namespace Vulkan::ShaderV2 {

inline constexpr u32 GplMaxColorAttachments = 8;
inline constexpr u32 GplMaxSpecConstants = 56;

/// Compatibility key validated against `gpl_states.bin` and `gpl_spirv_cache.bin` headers.
using GplStateCacheKey = BineGplStateCacheKey;

} // namespace Vulkan::ShaderV2
