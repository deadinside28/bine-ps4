// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/swapchain.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

#include "bbport_timeline.h"
#include "core/emulator_settings.h"
#include "render/direct_submit_batch.h"
#include "render/submit_mutex.h"
#include "render/vk_low_latency.h"
#include "sdl_window.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"

namespace Vulkan {

namespace {

constexpr vk::SurfaceFormatKHR kHdr10PqFormat{
    vk::Format::eA2B10G10R10UnormPack32,
    vk::ColorSpaceKHR::eHdr10St2084EXT,
};

[[nodiscard]] vk::PresentModeKHR ParseRequestedPresentMode() {
    const std::string_view setting = EmulatorSettings.GetPresentMode();
    struct ModeEntry {
        std::string_view name;
        vk::PresentModeKHR mode;
    };
    constexpr std::array<ModeEntry, 4> kModes = {{
        {"Fifo", vk::PresentModeKHR::eFifo},
        {"Immediate", vk::PresentModeKHR::eImmediate},
        {"FifoRelaxed", vk::PresentModeKHR::eFifoRelaxed},
        {"Mailbox", vk::PresentModeKHR::eMailbox},
    }};
    for (const auto& entry : kModes) {
        if (entry.name == setting) {
            return entry.mode;
        }
    }
    LOG_ERROR(Render_Vulkan, "Unknown present mode {}, using Mailbox", setting);
    return vk::PresentModeKHR::eMailbox;
}

[[nodiscard]] vk::ImageView CreateSwapchainView(vk::Device device, vk::Image img, vk::Format fmt) {
    vk::ImageViewCreateInfo ci{};
    ci.image = img;
    ci.viewType = vk::ImageViewType::e2D;
    ci.format = fmt;
    ci.subresourceRange = vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    return Check<"create swapchain view">(device.createImageView(ci));
}

} // namespace

Swapchain::Swapchain(const Instance& vk_instance, const Frontend::WindowSDL& sdl_window)
    : instance{vk_instance}, surface{CreateSurface(instance.GetInstance(), sdl_window)} {
    ChooseFormat();
    ChoosePresentMode();
    Create(static_cast<u32>(sdl_window.GetWidth()), static_cast<u32>(sdl_window.GetHeight()));
}

Swapchain::~Swapchain() {
    DestroyResources();
    if (swapchain) {
        LowLatency::Get().SwapchainDestroying(swapchain);
        instance.GetDevice().destroySwapchainKHR(swapchain);
    }
    instance.GetInstance().destroySurfaceKHR(surface);
}

void Swapchain::ChooseFormat() {
    const auto surface_formats =
        Check<"query surface formats">(instance.GetPhysicalDevice().getSurfaceFormatsKHR(surface));
    supports_hdr =
        EmulatorSettings.IsHdrAllowed() && std::ranges::contains(surface_formats, kHdr10PqFormat);

    if (surface_formats.size() == 1 && surface_formats[0].format == vk::Format::eUndefined) {
        sdr_format = vk::SurfaceFormatKHR{vk::Format::eR8G8B8A8Unorm,
                                          vk::ColorSpaceKHR::eSrgbNonlinear};
        return;
    }
    const auto match = std::ranges::find_if(surface_formats, [](const vk::SurfaceFormatKHR& sf) {
        return sf.format == vk::Format::eR8G8B8A8Unorm || sf.format == vk::Format::eB8G8R8A8Unorm;
    });
    ASSERT_MSG(match != surface_formats.end(), "the surface has no RGBA8 or BGRA8 format");
    sdr_format = *match;
}

void Swapchain::ChoosePresentMode() {
    const auto [res, available] = instance.GetPhysicalDevice().getSurfacePresentModesKHR(surface);
    present_mode = ParseRequestedPresentMode();
#ifdef _WIN32
    if (present_mode == vk::PresentModeKHR::eMailbox && instance.GetVendorID() == 0x10DE &&
        !bb_env("BB_NVIDIA_MAILBOX")) {
        std::printf("Swapchain: Mailbox -> FIFO on NVIDIA (Windows: Mailbox shows frames in "
                    "bursts; BB_NVIDIA_MAILBOX=1 keeps it)\n");
        present_mode = vk::PresentModeKHR::eFifo;
    }
#endif
    if (res == vk::Result::eSuccess && std::ranges::contains(available, present_mode)) {
        return;
    }
    const bool use_mailbox = (res == vk::Result::eSuccess) &&
                             (present_mode == vk::PresentModeKHR::eFifoRelaxed) &&
                             std::ranges::contains(available, vk::PresentModeKHR::eMailbox);
    const auto chosen_fallback =
        use_mailbox ? vk::PresentModeKHR::eMailbox : vk::PresentModeKHR::eFifo;
    LOG_WARNING(Render_Vulkan, "Present mode {} is not supported, using {}",
                vk::to_string(present_mode), vk::to_string(chosen_fallback));
    present_mode = chosen_fallback;
}

void Swapchain::QuerySurface() {
    const auto caps = Check<"query surface capabilities">(
        instance.GetPhysicalDevice().getSurfaceCapabilitiesKHR(surface));
    if (caps.currentExtent.width == std::numeric_limits<u32>::max()) {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    } else {
        extent = caps.currentExtent;
    }

    static const u32 requested_images = [] {
        const char* env = bb_env("BB_SWAPCHAIN_IMAGES");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    image_count = requested_images != 0u ? std::max(requested_images, caps.minImageCount)
                                         : (caps.minImageCount + 1u);
    if (caps.maxImageCount > 0u) {
        image_count = std::min(image_count, caps.maxImageCount);
    }

    transform = (caps.supportedTransforms & vk::SurfaceTransformFlagBitsKHR::eIdentity)
                    ? vk::SurfaceTransformFlagBitsKHR::eIdentity
                    : caps.currentTransform;
    composite_alpha = (caps.supportedCompositeAlpha & vk::CompositeAlphaFlagBitsKHR::eOpaque)
                          ? vk::CompositeAlphaFlagBitsKHR::eOpaque
                          : vk::CompositeAlphaFlagBitsKHR::eInherit;
}

void Swapchain::Create(u32 new_width, u32 new_height) {
    width = new_width;
    height = new_height;
    needs_recreation = false;

    QuerySurface();
    zero_extent = (extent.width == 0u || extent.height == 0u);
    if (zero_extent) {
        needs_recreation = true;
        return;
    }

    DestroyResources();
    const vk::Device dev = instance.GetDevice();
    const std::array queue_families = {instance.GetGraphicsQueueFamilyIndex(),
                                       instance.GetPresentQueueFamilyIndex()};
    const bool single_queue = (queue_families[0] == queue_families[1]);
    const vk::SurfaceFormatKHR active_fmt = use_hdr ? kHdr10PqFormat : sdr_format;
    const vk::SwapchainKHR retired = swapchain;

    vk::SwapchainLatencyCreateInfoNV nv_latency{};
    nv_latency.latencyModeEnable = VK_TRUE;

    vk::SwapchainCreateInfoKHR sc_ci{};
    sc_ci.pNext = instance.HasLowLatency() ? &nv_latency : nullptr;
    sc_ci.surface = surface;
    sc_ci.minImageCount = image_count;
    sc_ci.imageFormat = active_fmt.format;
    sc_ci.imageColorSpace = active_fmt.colorSpace;
    sc_ci.imageExtent = extent;
    sc_ci.imageArrayLayers = 1u;
    sc_ci.imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                       vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
    sc_ci.imageSharingMode =
        single_queue ? vk::SharingMode::eExclusive : vk::SharingMode::eConcurrent;
    sc_ci.queueFamilyIndexCount = single_queue ? 1u : 2u;
    sc_ci.pQueueFamilyIndices = queue_families.data();
    sc_ci.preTransform = transform;
    sc_ci.compositeAlpha = composite_alpha;
    sc_ci.presentMode = present_mode;
    sc_ci.clipped = VK_TRUE;
    sc_ci.oldSwapchain = retired;

    swapchain = Check<"create swapchain">(dev.createSwapchainKHR(sc_ci));
    if (retired) {
        LowLatency::Get().SwapchainDestroying(retired);
        dev.destroySwapchainKHR(retired);
    }
    LowLatency::Get().SwapchainCreated(swapchain);

    images = Check<"get swapchain images">(dev.getSwapchainImagesKHR(swapchain));
    image_count = static_cast<u32>(images.size());

    static vk::PresentModeKHR last_mode{};
    static u32 last_count = 0;
    if (last_mode != present_mode || last_count != image_count) {
        last_mode = present_mode;
        last_count = image_count;
        std::printf("Swapchain: %s, %u images, %ux%u\n", vk::to_string(present_mode).c_str(),
                    image_count, extent.width, extent.height);
    }

    views.resize(image_count);
    acquired.resize(image_count);
    present_ready.resize(image_count);
    for (u32 idx = 0; idx < image_count; ++idx) {
        views[idx] = CreateSwapchainView(dev, images[idx], active_fmt.format);
        acquired[idx] = Check<"create swapchain semaphore">(dev.createSemaphore({}));
        present_ready[idx] = Check<"create swapchain semaphore">(dev.createSemaphore({}));
        SetObjectName(dev, images[idx], "swapchain image {}", idx);
        SetObjectName(dev, views[idx], "swapchain view {}", idx);
        SetObjectName(dev, acquired[idx], "swapchain acquired {}", idx);
        SetObjectName(dev, present_ready[idx], "swapchain present ready {}", idx);
    }
    frame_index = 0;
}

void Swapchain::DestroyResources() {
    const vk::Device dev = instance.GetDevice();
    vk::Result wait_res = vk::Result::eSuccess;
    {
        SubmitLock queue_guard{QueueMutex(), "swapchain.waitIdle"};
        wait_res = dev.waitIdle();
    }
    if (wait_res != vk::Result::eSuccess) {
        LOG_WARNING(Render_Vulkan, "Device idle wait before swapchain changes: {}",
                    vk::to_string(wait_res));
    }
    for (const vk::ImageView view : views) {
        dev.destroyImageView(view);
    }
    for (const vk::Semaphore sem : acquired) {
        dev.destroySemaphore(sem);
    }
    for (const vk::Semaphore sem : present_ready) {
        dev.destroySemaphore(sem);
    }
    views.clear();
    acquired.clear();
    present_ready.clear();
}

void Swapchain::Recreate(u32 new_width, u32 new_height) {
    LOG_DEBUG(Render_Vulkan, "Recreating the swapchain: {}x{}, HDR {}", new_width, new_height,
              use_hdr);
    Create(new_width, new_height);
}

void Swapchain::SetHDR(bool enable_hdr) {
    if (use_hdr == enable_hdr) {
        return;
    }
    use_hdr = enable_hdr;
    Recreate(width, height);
}

bool Swapchain::AcquireNextImage() {
    const bool trace_lat = SubmitLatencyTraceEnabled();
    const u64 acq_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
    const vk::Result res = instance.GetDevice().acquireNextImageKHR(
        swapchain, std::numeric_limits<u64>::max(), acquired[frame_index], VK_NULL_HANDLE,
        &image_index);
    if (trace_lat) [[unlikely]] {
        const u64 acq_t1 = SubmitLatencyTrace::NowNs();
        if (acq_t1 >= acq_t0) {
            SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WsiAcquire, acq_t1 - acq_t0);
        }
    }
    if (res == vk::Result::eSuboptimalKHR || res == vk::Result::eErrorSurfaceLostKHR ||
        res == vk::Result::eErrorOutOfDateKHR || res == vk::Result::eErrorUnknown) {
        needs_recreation = true;
    } else if (res != vk::Result::eSuccess) {
        Check<"acquire a swapchain image">(res);
    }
    return !needs_recreation;
}

bool Swapchain::Present(u64 present_id) {
    vk::PresentIdKHR id_ext{};
    id_ext.swapchainCount = 1u;
    id_ext.pPresentIds = &present_id;

    const bool attach_id =
        (present_id != 0ull) && instance.HasPresentId() && instance.HasLowLatency();

    vk::PresentInfoKHR present_ci{};
    present_ci.pNext = attach_id ? &id_ext : nullptr;
    present_ci.waitSemaphoreCount = 1u;
    present_ci.pWaitSemaphores = &present_ready[image_index];
    present_ci.swapchainCount = 1u;
    present_ci.pSwapchains = &swapchain;
    present_ci.pImageIndices = &image_index;

    const bool trace_lat = SubmitLatencyTraceEnabled();
    const u64 pres_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
    const auto start_ticks = BbTimeline::Now();
    vk::Result res = vk::Result::eSuccess;
    {
        SubmitLock queue_guard{QueueMutex(), "swapchain.present"};
        res = instance.GetPresentQueue().presentKHR(present_ci);
    }
    if (trace_lat) [[unlikely]] {
        const u64 pres_t1 = SubmitLatencyTrace::NowNs();
        if (pres_t1 >= pres_t0) {
            SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WsiPresent, pres_t1 - pres_t0);
        }
    }
    BbTimeline::Note(BbTimeline::Presented, 0,
                     static_cast<u64>(BbTimeline::Now() - start_ticks));

    if (res == vk::Result::eErrorOutOfDateKHR || res == vk::Result::eSuboptimalKHR) {
        needs_recreation = true;
    } else {
        Check<"present">(res);
    }
    frame_index = (frame_index + 1u) % image_count;
    return !needs_recreation;
}

} // namespace Vulkan
