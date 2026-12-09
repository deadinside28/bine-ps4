// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for SPIR-V shader
// module creation.
#pragma once

#include <span>

#include <bine/gpu_vulkan_abi.h>

#include "common/assert.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

inline vk::ShaderModule CompileSPV(std::span<const u32> code, vk::Device device) {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    BineGpuVkShaderModule raw_mod = VK_NULL_HANDLE;
    const vk::Result result = static_cast<vk::Result>(api->compile_spv(
        static_cast<BineGpuVkDevice>(static_cast<VkDevice>(device)), code.data(), code.size(),
        &raw_mod));
    ASSERT_MSG(result == vk::Result::eSuccess, "shader module: {}", vk::to_string(result));
    return vk::ShaderModule{static_cast<VkShaderModule>(raw_mod)};
}

} // namespace Vulkan
