// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Platform-neutral compatibility key and attachment/specialization limits shared by GPL caches.
#pragma once

#include "common/types.h"

namespace Vulkan::ShaderV2 {

inline constexpr u32 GplMaxColorAttachments = 8;
inline constexpr u32 GplMaxSpecConstants = 56;

/// Compatibility key validated against `gpl_states.bin` and `gpl_spirv_cache.bin` headers.
struct GplStateCacheKey {
    u32 v2_module_version = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_scan_fingerprint = 0; ///< 0 skips fingerprint comparison
};

} // namespace Vulkan::ShaderV2
