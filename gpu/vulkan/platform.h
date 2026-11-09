// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: the Vulkan instance (with validation and crash diagnostic layers on request),
// window surfaces (X11 and Wayland), debug names of objects, and checked results.
#pragma once

#include <string>
#include <string_view>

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

vk::UniqueInstance CreateInstance(Frontend::WindowSystemType bine_windowType, bool bine_enableValidation,
                                  bool bine_enableCrashDiagnostic);
vk::SurfaceKHR CreateSurface(vk::Instance bine_instance, const Frontend::WindowSDL& bine_window);
/// Validation and driver messages into the log.
vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance bine_instance);

template <typename T>
concept VulkanHandleType = vk::isVulkanHandleType<T>::value;

/// Names the object for debuggers and validation messages (when debug utils are there).
template <VulkanHandleType Handle>
void SetObjectName(vk::Device bine_device, const Handle& bine_handle, std::string_view bine_name) {
    const std::string bine_terminated{bine_name};
    const vk::Result bine_result = bine_device.setDebugUtilsObjectNameEXT({
        .objectType = Handle::objectType,
        .objectHandle = reinterpret_cast<u64>(static_cast<typename Handle::NativeType>(bine_handle)),
        .pObjectName = bine_terminated.c_str(),
    });
    if (bine_result != vk::Result::eSuccess) {
        LOG_DEBUG(Render_Vulkan, "Could not set object debug name: {}", vk::to_string(bine_result));
    }
}
template <VulkanHandleType Handle, typename... Args>
void SetObjectName(vk::Device bine_device, const Handle& bine_handle, const char* bine_format,
                   const Args&... bine_args) {
    SetObjectName(bine_device, bine_handle, std::string_view{fmt::vformat(bine_format, fmt::make_format_args(bine_args...))});
}

/// Stops the port on a failed call (a lost device with a report of the GPU's last steps).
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
