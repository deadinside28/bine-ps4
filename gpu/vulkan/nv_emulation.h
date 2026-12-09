// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for NVIDIA limits
// / Wave32 emulation queries.
#pragma once

#include <string>
#include <string_view>

#include <bine/gpu_vulkan_abi.h>

namespace Vulkan::NvEmulation {

enum class LimitsMode : unsigned char {
    Off = BINE_VK_NV_LIMITS_OFF,
    Pascal = BINE_VK_NV_LIMITS_PASCAL,
    Turing = BINE_VK_NV_LIMITS_TURING,
};

[[nodiscard]] inline LimitsMode Mode() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    return static_cast<LimitsMode>(api->nv_emulation_mode());
}

[[nodiscard]] inline bool Enabled() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    return api->nv_emulation_enabled() != 0;
}

[[nodiscard]] inline bool BarycentricsKept() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    return api->nv_emulation_barycentrics_kept() != 0;
}

[[nodiscard]] inline bool ExtensionMissing(std::string_view name) {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    const std::string terminated{name};
    return api->nv_emulation_extension_missing(terminated.c_str()) != 0;
}

} // namespace Vulkan::NvEmulation
