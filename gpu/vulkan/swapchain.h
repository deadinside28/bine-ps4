// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for window
// swapchain management, HDR10 switching, and acquire/present synchronization. All getters read
// inline from the live `BineVkSwapchainState` POD snapshot with 0 ns ABI overhead.
#pragma once

#include <bine/gpu_vulkan_abi.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Frontend {
class WindowSDL;
}

namespace Vulkan {

class Instance;

class Swapchain {
public:
    Swapchain(const Instance& vk_instance, const Frontend::WindowSDL& sdl_window);
    ~Swapchain();

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;
    Swapchain(Swapchain&&) = delete;
    Swapchain& operator=(Swapchain&&) = delete;

    [[nodiscard]] bool AcquireNextImage();
    [[nodiscard]] bool Present(u64 present_id = 0);
    void Recreate(u32 new_width, u32 new_height) {
        api_->swapchain_recreate(handle_, new_width, new_height);
    }
    void SetHDR(bool enable_hdr) {
        api_->swapchain_set_hdr(handle_, enable_hdr ? 1 : 0);
    }

    [[nodiscard]] auto GetWidth() const noexcept -> u32 {
        return state_->width;
    }
    [[nodiscard]] auto GetHeight() const noexcept -> u32 {
        return state_->height;
    }
    [[nodiscard]] auto GetImageCount() const noexcept -> u32 {
        return state_->image_count;
    }
    [[nodiscard]] vk::PresentModeKHR GetPresentMode() const noexcept {
        return static_cast<vk::PresentModeKHR>(state_->present_mode);
    }
    [[nodiscard]] auto GetExtent() const noexcept -> vk::Extent2D {
        return vk::Extent2D{state_->extent_width, state_->extent_height};
    }
    [[nodiscard]] auto GetSurfaceFormat() const noexcept -> vk::SurfaceFormatKHR {
        return vk::SurfaceFormatKHR{
            static_cast<vk::Format>(state_->sdr_format),
            static_cast<vk::ColorSpaceKHR>(state_->sdr_color_space),
        };
    }
    [[nodiscard]] auto Image() const noexcept -> vk::Image {
        return vk::Image{static_cast<VkImage>(state_->current_image)};
    }
    [[nodiscard]] auto ImageView() const noexcept -> vk::ImageView {
        return vk::ImageView{static_cast<VkImageView>(state_->current_image_view)};
    }
    [[nodiscard]] auto GetImageAcquiredSemaphore() const noexcept -> vk::Semaphore {
        return vk::Semaphore{static_cast<VkSemaphore>(state_->current_acquired_semaphore)};
    }
    [[nodiscard]] auto GetPresentReadySemaphore() const noexcept -> vk::Semaphore {
        return vk::Semaphore{static_cast<VkSemaphore>(state_->current_present_ready_semaphore)};
    }
    [[nodiscard]] auto IsPresentable() const noexcept -> bool {
        return state_->is_presentable != 0u;
    }
    [[nodiscard]] auto HasHDR() const noexcept -> bool {
        return state_->supports_hdr != 0u;
    }
    [[nodiscard]] auto GetHDR() const noexcept -> bool {
        return state_->use_hdr != 0u;
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkSwapchainHandle handle_{nullptr};
    const BineVkSwapchainState* state_{nullptr};
};

} // namespace Vulkan
