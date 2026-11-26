// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine vulkan: window swapchain management, HDR10 switching, and acquire/present sync.
#pragma once

#include <vector>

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
    void Recreate(u32 new_width, u32 new_height);
    void SetHDR(bool enable_hdr);

    [[nodiscard]] auto GetWidth() const noexcept -> u32 {
        return width;
    }
    [[nodiscard]] auto GetHeight() const noexcept -> u32 {
        return height;
    }
    [[nodiscard]] auto GetImageCount() const noexcept -> u32 {
        return image_count;
    }
    [[nodiscard]] auto GetExtent() const noexcept -> vk::Extent2D {
        return extent;
    }
    [[nodiscard]] auto GetSurfaceFormat() const noexcept -> vk::SurfaceFormatKHR {
        return sdr_format;
    }
    [[nodiscard]] auto Image() const noexcept -> vk::Image {
        return images[image_index];
    }
    [[nodiscard]] auto ImageView() const noexcept -> vk::ImageView {
        return views[image_index];
    }
    [[nodiscard]] auto GetImageAcquiredSemaphore() const noexcept -> vk::Semaphore {
        return acquired[frame_index];
    }
    [[nodiscard]] auto GetPresentReadySemaphore() const noexcept -> vk::Semaphore {
        return present_ready[image_index];
    }
    [[nodiscard]] auto IsPresentable() const noexcept -> bool {
        return swapchain && !zero_extent;
    }
    [[nodiscard]] auto HasHDR() const noexcept -> bool {
        return supports_hdr;
    }
    [[nodiscard]] auto GetHDR() const noexcept -> bool {
        return use_hdr;
    }

private:
    void DestroyResources();
    void Create(u32 new_width, u32 new_height);
    void QuerySurface();
    void ChoosePresentMode();
    void ChooseFormat();

    const Instance& instance;
    vk::SurfaceKHR surface{};
    vk::SwapchainKHR swapchain{};
    std::vector<vk::Image> images;
    std::vector<vk::ImageView> views;
    std::vector<vk::Semaphore> acquired;
    std::vector<vk::Semaphore> present_ready;

    vk::SurfaceFormatKHR sdr_format{};
    vk::PresentModeKHR present_mode{vk::PresentModeKHR::eFifo};
    vk::Extent2D extent{};
    vk::SurfaceTransformFlagBitsKHR transform{vk::SurfaceTransformFlagBitsKHR::eIdentity};
    vk::CompositeAlphaFlagBitsKHR composite_alpha{vk::CompositeAlphaFlagBitsKHR::eOpaque};

    u32 width = 0;
    u32 height = 0;
    u32 image_count = 0;
    u32 image_index = 0;
    u32 frame_index = 0;

    bool zero_extent = false;
    bool use_hdr = false;
    bool needs_recreation = true;
    bool supports_hdr = false;
};

} // namespace Vulkan
