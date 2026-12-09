// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for Vulkan
// instance/surface helpers, debug object naming, and breadcrumb-integrated `Check<>`.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

#include <bine/gpu_vulkan_abi.h>
#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/string_literal.h"
#include "common/types.h"
#include "render/vk_breadcrumbs.h"
#include "vulkan/vk_common.h"

namespace Frontend {
enum class WindowSystemType : u8;
class WindowSDL;
} // namespace Frontend

namespace Vulkan {

constexpr u32 TargetVulkanApiVersion = VK_API_VERSION_1_3;

vk::UniqueInstance CreateInstance(Frontend::WindowSystemType bine_windowType,
                                  bool bine_enableValidation);
vk::SurfaceKHR CreateSurface(vk::Instance bine_instance, const Frontend::WindowSDL& bine_window);
vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance bine_instance);

template <typename T>
concept VulkanHandleType = vk::isVulkanHandleType<T>::value;

template <VulkanHandleType Handle>
void SetObjectName(vk::Device bine_device, const Handle& bine_handle, std::string_view bine_name) {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    const std::string bine_terminated{bine_name};
    const auto native = static_cast<typename Handle::NativeType>(bine_handle);
    u64 raw_handle = 0;
    if constexpr (std::is_pointer_v<decltype(native)>) {
        raw_handle = static_cast<u64>(reinterpret_cast<std::uintptr_t>(native));
    } else {
        raw_handle = static_cast<u64>(native);
    }
    const vk::Result bine_result = static_cast<vk::Result>(api->set_object_name(
        static_cast<BineGpuVkDevice>(static_cast<VkDevice>(bine_device)),
        static_cast<int32_t>(Handle::objectType), raw_handle, bine_terminated.c_str()));
    if (bine_result != vk::Result::eSuccess) {
        LOG_DEBUG(Render_Vulkan, "Could not set object debug name: {}", vk::to_string(bine_result));
    }
}
template <VulkanHandleType Handle, typename... Args>
void SetObjectName(vk::Device bine_device, const Handle& bine_handle, const char* bine_format,
                   const Args&... bine_args) {
    SetObjectName(bine_device, bine_handle,
                  std::string_view{fmt::vformat(bine_format, fmt::make_format_args(bine_args...))});
}

template <StringLiteral what = "">
void Check(vk::Result bine_result) {
    if (bine_result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("a Vulkan call");
    }
    if constexpr (what.len <= 1) {
        ASSERT_MSG(bine_result == vk::Result::eSuccess, "vk::Result={}", vk::to_string(bine_result));
    } else {
        ASSERT_MSG(bine_result == vk::Result::eSuccess, "Failed to {}: vk::Result={}", what.value,
                   vk::to_string(bine_result));
    }
}
template <StringLiteral what = "", typename T>
T Check(vk::ResultValue<T> bine_result) {
    Check<what>(bine_result.result);
    return std::move(bine_result.value);
}

} // namespace Vulkan
