// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/presenter.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <cstdlib>
#include <limits>

#include <vk_mem_alloc.h>

#include "bbport_game_menu.h"
#include "bbport_overlay.h"
#include "bbport_timeline.h"
#include "bbport_toggles.h"
#include "core/emulator_settings.h"
#include "sdl_window.h"
#include "textures/image.h"
#include "textures/texture_cache.h"
#include "bbport_settings.h"
#include "render/bindless.h"
#include "render/submit_mutex.h"
#include "render/vk_low_latency.h"
#include "upscale/vk_frame_generation.h"
#include "upscale/vk_temporal_upscaler.h"
#include "render/rasterizer.h"
#include "vulkan/platform.h"

namespace Vulkan {

namespace {

constexpr vk::ImageSubresourceRange ColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};

/// How the display buffer is read: its format as a view (the 10-bit sRGB one has no sRGB
/// Vulkan format: it is decoded in the encode pass).
/// The shown frame's aspect (bbgpu_frame_aspect): any thread.
std::atomic<float> shown_aspect{16.0f / 9.0f};

vk::Format FrameViewFormat(BbVideoOut::PixelFormat bine_format) {
    switch (bine_format) {
    case BbVideoOut::PixelFormat::A8B8G8R8Srgb:
        return vk::Format::eR8G8B8A8Srgb;
    case BbVideoOut::PixelFormat::A8R8G8B8Srgb:
        return vk::Format::eB8G8R8A8Srgb;
    case BbVideoOut::PixelFormat::A2R10G10B10:
    case BbVideoOut::PixelFormat::A2R10G10B10Srgb:
    case BbVideoOut::PixelFormat::A2R10G10B10Bt2020Pq:
        return vk::Format::eA2R10G10B10UnormPack32;
    default:
        UNREACHABLE_MSG("display buffer format {:#x}", u32(bine_format));
    }
}

/// `frame` fitted into `target` keeping its aspect, centered.
vk::Rect2D Letterbox(vk::Extent2D bine_frame, vk::Extent2D bine_target) {
    const float bine_frameAspect = float(bine_frame.width) / float(bine_frame.height);
    const float bine_targetAspect = float(bine_target.width) / float(bine_target.height);
    vk::Extent2D bine_size = bine_target;
    if (bine_frameAspect > bine_targetAspect) {
        bine_size.height = u32(float(bine_target.width) / bine_frameAspect);
    } else {
        bine_size.width = u32(float(bine_target.height) * bine_frameAspect);
    }
    return {{s32(bine_target.width - bine_size.width) / 2, s32(bine_target.height - bine_size.height) / 2}, bine_size};
}

bool PacingOverlapEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_PACING_OVERLAP") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

bool PresentDirectPathEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_PRESENT_DIRECT_PATH") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

bool PresentPaceGpuEnabled(vk::PresentModeKHR mode) noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 4ull) != 0ull) {
        const u64 policy = cur & 3ull;
        return policy == 1 || (policy == 2 && mode == vk::PresentModeKHR::eMailbox);
    }
    const u64 policy = bb_env_off("BB_PRESENT_PACE_GPU") ? 0
                       : bb_env_on("BB_PRESENT_PACE_GPU") ? 1 : 2;
    cached_state.store((static_cast<u64>(ep) << 32) | 4ull | policy,
                       std::memory_order_relaxed);
    return policy == 1 || (policy == 2 && mode == vk::PresentModeKHR::eMailbox);
}

/// BB_FRAMES_AHEAD (default 1, or 2 under BB_PACING_OVERLAP=1 when LowLatency is inactive):
/// how many guest frames the command processor thread may run ahead of the GPU (0: unbounded).
u32 FramesAhead() {
    static std::atomic<u64> cached_env{0};
    const u32 ep = bb_env_cache_epoch();
    u64 cur = cached_env.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) != ep || (cur & (1ull << 31)) == 0ull) {
        const char* bine_env = bb_env("BB_FRAMES_AHEAD");
        const u32 explicit_flag = bine_env != nullptr ? (1u << 30) : 0u;
        const u32 parsed = bine_env != nullptr ? u32(std::max(0, std::atoi(bine_env))) : 0u;
        cur = (static_cast<u64>(ep) << 32) | (1ull << 31) | explicit_flag | (parsed & 0x3FFFFFFFu);
        cached_env.store(cur, std::memory_order_relaxed);
    }
    if ((cur & (1ull << 30)) != 0ull) {
        return static_cast<u32>(cur & 0x3FFFFFFFu);
    }
    if (PacingOverlapEnabled() && !LowLatency::Get().Available()) {
        return 2u;
    }
    return 1u;
}

void WaitFence(vk::Device bine_device, vk::Fence bine_fence) {
    while (true) {
        const vk::Result bine_result = bine_device.waitForFences(bine_fence, true, std::numeric_limits<u64>::max());
        if (bine_result == vk::Result::eSuccess) {
            return;
        }
        if (bine_result != vk::Result::eTimeout) {
            Check<"wait for a frame">(bine_result);
        }
    }
}

} // namespace

Presenter::Presenter(Frontend::WindowSDL& bine_window, BbCp::CommandProcessor* bine_cp)
    : window{bine_window},
      instance{window, EmulatorSettings.GetGpuId(), EmulatorSettings.IsVkValidationEnabled()},
      cp{bine_cp}, draw_scheduler{instance, true}, present_scheduler{instance},
      swapchain(instance, window), runtime(instance, draw_scheduler),
      rasterizer(std::make_unique<Rasterizer>(instance, draw_scheduler, runtime, cp)),
      texture_cache{rasterizer->GetTextureCache()},
      encode_pass{instance.GetDevice(), swapchain.GetSurfaceFormat().format},
      mod_passes{instance.GetDevice()} {
    const vk::Device bine_device = instance.GetDevice();
    const u32 bine_count = swapchain.GetImageCount();
    frames.resize(bine_count);
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        frames[bine_i].id = u8(bine_i);
        frames[bine_i].present_done = Check<"create a frame fence">(
            bine_device.createFence({.flags = vk::FenceCreateFlagBits::eSignaled}));
        free_frames.push_back(&frames[bine_i]);
    }
    BbOverlay::Init(instance, swapchain.GetSurfaceFormat().format, bine_count);
    // Low latency (NVIDIA Reflex): the draw scheduler's submissions are the game's frames.
    LowLatency::Get().Initialize(instance);
    draw_scheduler.SetRendersFrames(true);

    // Run startup shader precompilation after BbOverlay::Init so a visible ImGui progress bar
    // renders at ~30 Hz during cold/warm precompile before gameplay begins.
    const bool sync_precompile = !bb_env_off("BB_SHADER_PRECOMPILE_SYNC");
    const bool ui_precompile = !bb_env_off("BB_SHADER_PRECOMPILE_UI");
    const bool can_present_ui =
        window.GetWindowInfo().type != Frontend::WindowSystemType::Headless &&
        swapchain.IsPresentable();
    if (sync_precompile && ui_precompile && can_present_ui) {
        std::atomic<bool> precompile_done{false};
        std::thread precompile_thread([this, &precompile_done] {
            rasterizer->GetPipelineCache().RunStartupGplPrecompile(true);
            precompile_done.store(true, std::memory_order_release);
        });
        while (!precompile_done.load(std::memory_order_acquire)) {
            if (!window.IsOpen()) {
                rasterizer->GetPipelineCache().StopGplBackgroundTasks();
                break;
            }
            Present(PrepareBlankFrame(true), true, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
        if (precompile_thread.joinable()) {
            precompile_thread.join();
        }
    } else {
        rasterizer->GetPipelineCache().RunStartupGplPrecompile(false);
    }
}

Presenter::~Presenter() {
    draw_scheduler.Finish();
    present_scheduler.Finish();
    const vk::Device bine_device = instance.GetDevice();
    for (auto& bine_frame : frames) {
        bine_device.destroyImageView(bine_frame.image_view);
        if (bine_frame.image) {
            vmaDestroyImage(instance.GetAllocator(), bine_frame.image, bine_frame.allocation);
        }
        DestroyInterpolated(bine_frame);
        DestroyPostImages(bine_frame);
        bine_device.destroyFence(bine_frame.present_done);
    }
}

void Presenter::DestroyInterpolated(Frame& bine_frame) {
    const vk::Device bine_device = instance.GetDevice();
    for (u32 bine_i = 0; bine_i < Frame::MaxInterp; ++bine_i) {
        bine_device.destroyImageView(bine_frame.interp_view[bine_i]);
        if (bine_frame.interp_image[bine_i]) {
            vmaDestroyImage(instance.GetAllocator(), bine_frame.interp_image[bine_i], bine_frame.interp_allocation[bine_i]);
        }
        bine_frame.interp_image[bine_i] = vk::Image{};
        bine_frame.interp_view[bine_i] = vk::ImageView{};
        bine_frame.interp_allocation[bine_i] = {};
    }
    bine_frame.interp_count = 0;
}

void Presenter::DestroyPostImages(Frame& bine_frame) {
    const vk::Device bine_device = instance.GetDevice();
    for (u32 bine_i = 0; bine_i < Frame::MaxPostImages; ++bine_i) {
        bine_device.destroyImageView(bine_frame.post_view[bine_i]);
        if (bine_frame.post_image[bine_i]) {
            vmaDestroyImage(instance.GetAllocator(), bine_frame.post_image[bine_i],
                            bine_frame.post_allocation[bine_i]);
        }
        bine_frame.post_image[bine_i] = vk::Image{};
        bine_frame.post_view[bine_i] = vk::ImageView{};
        bine_frame.post_allocation[bine_i] = {};
    }
}

void Presenter::SetHDR(bool bine_enable) {
    if (!IsHDRSupported()) {
        return;
    }
    if (swapchain.GetHDR() != bine_enable) {
        // Changing HDR recreates the swapchain and waits for the device: exclude queue submits.
        SubmitLock bine_lock{Scheduler::submit_mutex, "presenter.SetHDR"};
        swapchain.SetHDR(bine_enable);
        image_present_ticks_.clear();
    }
    hdr.store(bine_enable, std::memory_order_relaxed);
}

VideoCore::Image& Presenter::RegisterVideoOutSurface(
    const BbVideoOut::BufferAttributeGroup& bine_attribute, VAddr bine_cpuAddress) {
    auto bine_desc = VideoCore::TextureCache::ImageDesc{bine_attribute, bine_cpuAddress};
    const auto bine_imageId = texture_cache.FindImage(bine_desc);
    auto& bine_image = texture_cache.GetImage(bine_imageId);
    bine_image.Content().usage.vo_surface = 1u;
    return bine_image;
}

void Presenter::RecreateFrame(Frame& bine_frame, u32 bine_width, u32 bine_height) {
    const vk::Device bine_device = instance.GetDevice();
    bine_device.destroyImageView(bine_frame.image_view);
    if (bine_frame.image) {
        vmaDestroyImage(instance.GetAllocator(), bine_frame.image, bine_frame.allocation);
    }
    DestroyPostImages(bine_frame);
    const vk::Format bine_format = swapchain.GetSurfaceFormat().format;
    const VkImageCreateInfo bine_imageInfo = vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = bine_format,
        .extent = {bine_width, bine_height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
    };
    const VmaAllocationCreateInfo bine_allocInfo{
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    VkImage bine_image{};
    const VkResult bine_result = vmaCreateImage(instance.GetAllocator(), &bine_imageInfo, &bine_allocInfo,
                                           &bine_image, &bine_frame.allocation, nullptr);
    Check<"allocate a frame image">(vk::Result(bine_result));
    bine_frame.image = bine_image;
    bine_frame.image_view = Check<"create a frame view">(bine_device.createImageView({
        .image = bine_frame.image,
        .viewType = vk::ImageViewType::e2D,
        .format = bine_format,
        .subresourceRange = ColorRange,
    }));
    SetObjectName(bine_device, bine_frame.image, "frame {}", bine_frame.id);
    // Frame generation's frames (made with the first ones generated: most sessions never need
    // them).
    DestroyInterpolated(bine_frame);
    bine_frame.width = bine_width;
    bine_frame.height = bine_height;
    bine_frame.is_hdr = swapchain.GetHDR();
    if (!PresentDirectPathEnabled()) {
        EnsurePostImages(bine_frame);
    }
}

void Presenter::EnsurePostImages(Frame& bine_frame) {
    if (bine_frame.post_image[0] && bine_frame.post_image[1]) {
        return;
    }
    const vk::Device bine_device = instance.GetDevice();
    const vk::Format bine_format = swapchain.GetSurfaceFormat().format;
    const VmaAllocationCreateInfo bine_allocInfo{
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    for (u32 bine_i = 0; bine_i < Frame::MaxPostImages; ++bine_i) {
        if (bine_frame.post_image[bine_i]) {
            continue;
        }
        const VkImageCreateInfo bine_postInfo = vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = bine_format,
            .extent = {bine_frame.width, bine_frame.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .usage = vk::ImageUsageFlagBits::eColorAttachment |
                     vk::ImageUsageFlagBits::eSampled,
        };
        VkImage bine_postImage{};
        const VkResult bine_postResult =
            vmaCreateImage(instance.GetAllocator(), &bine_postInfo, &bine_allocInfo, &bine_postImage,
                           &bine_frame.post_allocation[bine_i], nullptr);
        Check<"allocate a mod pass image">(vk::Result(bine_postResult));
        bine_frame.post_image[bine_i] = bine_postImage;
        bine_frame.post_view[bine_i] = Check<"create a mod pass view">(bine_device.createImageView({
            .image = bine_frame.post_image[bine_i],
            .viewType = vk::ImageViewType::e2D,
            .format = bine_format,
            .subresourceRange = ColorRange,
        }));
        SetObjectName(bine_device, bine_frame.post_image[bine_i], "frame {} mod pass {}", bine_frame.id, bine_i);
    }
}

Frame* Presenter::GetRenderFrame() {
    Frame* bine_frame;
    const bool bine_traceLat = SubmitLatencyTraceEnabled();
    const u64 bine_poolWaitT0 = bine_traceLat ? SubmitLatencyTrace::NowNs() : 0ull;
    BbStats::WaitTimer bine_timer{BbStats::frame_pool_wait_ns};
    {
        std::unique_lock bine_lock{free_mutex};
        free_cv.wait(bine_lock, [this] { return !free_frames.empty(); });
        bine_frame = free_frames.front();
        free_frames.pop_front();
    }
    // Its last present has finished: the image, its FSR slot and the fence are free.
    WaitFence(instance.GetDevice(), bine_frame->present_done);
    if (bine_traceLat) [[unlikely]] {
        const u64 bine_poolWaitT1 = SubmitLatencyTrace::NowNs();
        if (bine_poolWaitT1 >= bine_poolWaitT0) {
            SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WaitFramePool,
                                         bine_poolWaitT1 - bine_poolWaitT0);
        }
    }
    const u32 bine_width = expected_width.load(std::memory_order_relaxed);
    const u32 bine_height = expected_height.load(std::memory_order_relaxed);
    if (bine_frame->width != bine_width || bine_frame->height != bine_height ||
        bine_frame->is_hdr != swapchain.GetHDR()) {
        RecreateFrame(*bine_frame, bine_width, bine_height);
    }
    return bine_frame;
}

void Presenter::ReleaseFrame(Frame* bine_frame) {
    if (bine_frame == &blank_frame) {
        return;
    }
    {
        std::scoped_lock bine_lock{free_mutex};
        free_frames.push_back(bine_frame);
    }
    free_cv.notify_one();
}

Frame* Presenter::PrepareFrame(const BbVideoOut::BufferAttributeGroup& bine_attribute,
                               VAddr bine_cpuAddress) {
    BbTimeline::Note(BbTimeline::PipeTask, 4, draw_scheduler.CurrentTick());
    if (PacingOverlapEnabled()) {
        if (const u32 bine_ahead = FramesAhead()) {
            while (recent_frame_ticks.size() >= bine_ahead) {
                const u64 bine_tick = recent_frame_ticks.front();
                recent_frame_ticks.pop_front();
                BbStats::WaitTimer bine_timer{BbStats::present_wait_ns};
                draw_scheduler.Wait(bine_tick);
            }
        } else {
            recent_frame_ticks.clear();
        }
    }
    // Scaled upscaler presets: the output-size display buffer drawn by the port.
    TemporalUpscaler::Display bine_display{};
    auto& bine_upscaler = rasterizer->GetUpscaler();
    const bool bine_upscaled = bine_upscaler.DisplayOverride(bine_cpuAddress, bine_display);
    VideoCore::ImageId bine_imageId{};
    if (!bine_upscaled) {
        auto bine_desc = VideoCore::TextureCache::ImageDesc{bine_attribute, bine_cpuAddress};
        bine_imageId = texture_cache.FindImage(bine_desc);
        texture_cache.UpdateImage(bine_imageId);
    }

    Frame* bine_frame = GetRenderFrame();

    // Recorded like draws, on the recording threads: CommandBuffer() would first wait for them
    // to record everything handed over before and then submit from this thread.
    draw_scheduler.EndRendering();

    VideoCore::ImageViewInfo bine_viewInfo{};
    bine_viewInfo.format = FrameViewFormat(bine_attribute.attrib.pixel_format);
    // The frame is opaque: alpha would blend it with the overlay.
    bine_viewInfo.mapping.a = vk::ComponentSwizzle::eOne;
    vk::ImageView bine_source{};
    vk::Extent2D bine_sourceSize{};
    if (bine_upscaled) {
        const vk::Device bine_device = instance.GetDevice();
        // Only sampled here: an image the upscaler wrote through a storage view may have an
        // SRGB view format without storage support (image usage alone would make this invalid).
        const vk::ImageViewUsageCreateInfo bine_sampled{.usage = vk::ImageUsageFlagBits::eSampled};
        bine_source = Check(bine_device.createImageView({
            .pNext = &bine_sampled,
            .image = bine_display.image,
            .viewType = vk::ImageViewType::e2D,
            .format = bine_viewInfo.format,
            .components = bine_viewInfo.mapping,
            .subresourceRange = ColorRange,
        }));
        draw_scheduler.DeferOperation([bine_device, bine_source] { bine_device.destroyImageView(bine_source); });
        bine_sourceSize = vk::Extent2D{bine_display.width, bine_display.height};
        draw_scheduler.Record([bine_image = bine_display.image](vk::CommandBuffer bine_cmdbuf) {
            const vk::ImageMemoryBarrier2 bine_toRead{
                .srcStageMask = (vk::PipelineStageFlagBits2::eColorAttachmentOutput),
                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eNone,
                .dstStageMask = (vk::PipelineStageFlagBits2::eAllCommands),
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eNone,
                .oldLayout = (vk::ImageLayout::eGeneral),
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .image = bine_image,
                .subresourceRange = ColorRange,
            };
            bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_toRead});
        });
    } else {
        auto& bine_image = texture_cache.GetImage(bine_imageId);
        bine_source = *bine_image.FindView(bine_viewInfo).image_view;
        bine_sourceSize = vk::Extent2D{bine_image.info.size.width, bine_image.info.size.height};
        // BB_PRESENT_DUMP_TRIGGER for the game's own display buffer too.
        if (bine_upscaler.PresentDumpDue()) {
            runtime.Transit(&bine_image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eTransfer,
                            vk::AccessFlagBits2::eTransferRead);
            runtime.FlushBarriers();
            bine_upscaler.DumpPresented(bine_image.GetImage(), bine_sourceSize.width, bine_sourceSize.height,
                                   bine_viewInfo.format);
        }
        runtime.Transit(&bine_image, vk::ImageLayout::eShaderReadOnlyOptimal,
                        vk::PipelineStageFlagBits2::eFragmentShader |
                            vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        runtime.FlushBarriers();
    }
    expected_ratio.store(float(bine_sourceSize.width) / float(bine_sourceSize.height),
                         std::memory_order_relaxed);
    shown_aspect.store(float(bine_sourceSize.width) / float(bine_sourceSize.height),
                       std::memory_order_relaxed);

    const EncodePass::Settings bine_encode{
        .gamma = gamma.load(std::memory_order_relaxed),
        .hdr = hdr.load(std::memory_order_relaxed),
        .srgb_input = bine_attribute.attrib.pixel_format == BbVideoOut::PixelFormat::A2R10G10B10Srgb,
        // Sharpening without an upscaler (the upscalers sharpen their own output).
        .sharpen = BbSettings::Get().upscaler == BbSettings::UpscalerOff && BbSettings::Get().sharpen
                       ? std::clamp(BbSettings::Get().sharpness.load(), 0.0f, 2.0f)
                       : 0.0f,
    };
    // A mod's full-screen pass on the finished frame (docs/MODDING.md): empty without mods, so
    // the plain encode path below is unchanged.
    ModPasses::PassList bine_modFrame =
        mod_passes.BeginFrame(swapchain.GetSurfaceFormat().format);
    if (!bine_modFrame.empty()) {
        EnsurePostImages(*bine_frame);
    }
    // Numbered here, in command order; marked where the commands are recorded.
    const u32 bine_stream = draw_scheduler.CrumbStream();
    const u32 bine_crumb = Breadcrumbs::Enabled()
                          ? Breadcrumbs::Note(bine_stream, {.name = "presenter encode"})
                          : 0;
    // The encode pass holds no state: frames of different submissions may be recorded on two
    // threads at once.
    draw_scheduler.Record([this, bine_frame, bine_source, bine_encode, bine_passes = std::move(bine_modFrame), bine_stream,
                           bine_crumb](vk::CommandBuffer bine_cmdbuf) {
        if (bine_crumb) {
            Breadcrumbs::Mark(bine_cmdbuf, bine_stream, bine_crumb, false);
        }
        const vk::Extent2D bine_size{bine_frame->width, bine_frame->height};
        // The frame's last reader (the present blit) is done: the fence was waited for.
        const vk::ImageMemoryBarrier2 bine_toAttachment{
            .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            .dstStageMask = (vk::PipelineStageFlagBits2::eColorAttachmentOutput),
            .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eNone,
            .oldLayout = (vk::ImageLayout::eUndefined),
            .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .image = bine_frame->image,
            .subresourceRange = ColorRange,
        };
        bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_toAttachment});
        if (bine_passes.empty()) {
            encode_pass.Render(bine_cmdbuf, bine_source, bine_frame->image_view, bine_size, bine_encode);
        } else {
            const vk::ImageMemoryBarrier2 bine_scratchToAttachment{
                .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                .dstStageMask = (vk::PipelineStageFlagBits2::eColorAttachmentOutput),
                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eNone,
                .oldLayout = (vk::ImageLayout::eUndefined),
                .newLayout = (vk::ImageLayout::eColorAttachmentOptimal),
                .image = bine_frame->post_image[0],
                .subresourceRange = ColorRange,
            };
            bine_cmdbuf.pipelineBarrier2(
                {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_scratchToAttachment});
            encode_pass.Render(bine_cmdbuf, bine_source, bine_frame->post_view[0], bine_size, bine_encode);
            std::array<vk::ImageLayout, Frame::MaxPostImages> bine_layouts{
                vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eUndefined};
            vk::Image bine_inputImage = bine_frame->post_image[0];
            vk::ImageView bine_inputView = bine_frame->post_view[0];
            vk::ImageLayout bine_inputLayout = bine_layouts[0];
            for (size_t bine_i = 0; bine_i < bine_passes.size(); ++bine_i) {
                const bool bine_last = bine_i + 1 == bine_passes.size();
                vk::Image bine_outputImage{};
                vk::ImageView bine_outputView{};
                vk::ImageLayout bine_outputLayout = vk::ImageLayout::eColorAttachmentOptimal;
                u32 bine_outputIndex = 0;
                if (bine_last) {
                    bine_outputImage = bine_frame->image;
                    bine_outputView = bine_frame->image_view;
                } else {
                    bine_outputIndex = bine_i % 2 == 0 ? 1 : 0;
                    bine_outputImage = bine_frame->post_image[bine_outputIndex];
                    bine_outputView = bine_frame->post_view[bine_outputIndex];
                    bine_outputLayout = bine_layouts[bine_outputIndex];
                }
                mod_passes.Render(bine_cmdbuf, *bine_passes[bine_i], bine_inputImage, bine_inputView, bine_inputLayout,
                                  bine_outputImage, bine_outputView, bine_outputLayout, bine_size);
                const u32 bine_inputIndex = bine_i == 0 ? 0 : (bine_i % 2 == 0 ? 0 : 1);
                bine_layouts[bine_inputIndex] = vk::ImageLayout::eShaderReadOnlyOptimal;
                if (!bine_last) {
                    bine_layouts[bine_outputIndex] = vk::ImageLayout::eColorAttachmentOptimal;
                    bine_inputImage = bine_outputImage;
                    bine_inputView = bine_outputView;
                    bine_inputLayout = vk::ImageLayout::eColorAttachmentOptimal;
                }
            }
        }
        // Read by the present blit in eTransferSrcOptimal when preserving DCC, or eGeneral for dumps/UAV.
        const vk::ImageMemoryBarrier2 bine_toPresentRead =
            GameVkDirect::MakePresentFrameReadBarrier(
                bine_frame->image, ColorRange, GameVkDirect::VkPreserveDccEnabled(),
                GameVkDirect::PresentFrameDumpOrUavActive());
        bine_cmdbuf.pipelineBarrier2(
            {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_toPresentRead});
        if (bine_crumb) {
            Breadcrumbs::Mark(bine_cmdbuf, bine_stream, bine_crumb, true);
        }
    });

    // Frame generation: the frames generated before this one, encoded the same way.
    bine_frame->interp_count = 0;
    bine_frame->interp_async = {};
    if (bine_upscaled && bine_upscaler.GetFrameGeneration()) {
        std::array<FrameGeneration::Output, FrameGeneration::MaxGenerated> bine_interp{};
        const u32 bine_generated = bine_upscaler.GetFrameGeneration()->TakeOutputs(bine_cpuAddress, bine_interp);
        static_assert(FrameGeneration::MaxGenerated <= Frame::MaxInterp);
        for (u32 bine_i = 0; bine_i < bine_generated; ++bine_i) {
            if (bine_interp[bine_i].wait_semaphore) {
                // Asynchronous: encoded when shown, once the compute queue made it; one of
                // another size is given back unshown.
                if (bine_interp[bine_i].width == bine_display.width && bine_interp[bine_i].height == bine_display.height) {
                    bine_frame->interp_async[bine_frame->interp_count++] = bine_interp[bine_i];
                    bine_frame->interp_encode = bine_encode;
                    bine_frame->interp_view_format = bine_viewInfo.format;
                } else {
                    bine_upscaler.GetFrameGeneration()->ReleaseOutput(bine_interp[bine_i].target, bine_interp[bine_i].frame,
                                                                 {}, 0);
                }
                continue;
            }
            if (bine_interp[bine_i].width == bine_display.width && bine_interp[bine_i].height == bine_display.height) {
                bine_upscaler.GetFrameGeneration()->ApplyDisplayLut(bine_interp[bine_i]);
                // BB_FG_DUMP_TRIGGER=<file> (diagnostics): the real frame's display image and
                // the generated one of three frames, raw, to compare them byte for byte.
                static const char* bine_fgDump = bb_env("BB_FG_DUMP_TRIGGER");
                static int bine_fgDumpLeft = 0;
                if (bine_fgDump && bine_fgDumpLeft == 0 && std::remove(bine_fgDump) == 0) {
                    bine_fgDumpLeft = 3;
                }
                if (bine_fgDumpLeft > 0) {
                    --bine_fgDumpLeft;
                    bine_upscaler.DumpPresented(bine_display.image, bine_display.width, bine_display.height, bine_display.format);
                    bine_upscaler.DumpPresented(bine_interp[bine_i].image, bine_interp[bine_i].width, bine_interp[bine_i].height, bine_interp[bine_i].format);
                }
                EncodeInterpolated(bine_frame, bine_frame->interp_count, bine_interp[bine_i].image, bine_interp[bine_i].format,
                                   bine_interp[bine_i].width, bine_interp[bine_i].height, bine_viewInfo.format, bine_encode);
            }
        }
    }

    BbStats::frame_number.fetch_add(1, std::memory_order_relaxed);
    bine_frame->ready_semaphore = draw_scheduler.GetWorkSemaphore()->Handle();
    SubmitInfo bine_info{};
    draw_scheduler.NoteFrameEndSubmission();
    // The tick the submission actually signals: the frame's present waits for it, and another
    // producer may have taken CurrentTick() between reading it and the Flush.
    bine_frame->ready_tick = draw_scheduler.Flush(bine_info);
    bine_frame->present_id = LowLatency::Get().RenderSubmitEnd(); // the frame's last submission
    BbTimeline::Note(BbTimeline::PipeTask, 5, bine_frame->ready_tick);

    // The command processor thread runs at most FramesAhead() guest frames ahead of the GPU: it
    // waits here for the frame that many flips back. When the GPU is the bottleneck it finishes
    // frames at an even rate; unbounded, the thread ran ahead and then blocked wherever a
    // resource ran out, so flips (and the guest's frame timing) came in bursts.
    if (const u32 bine_ahead = FramesAhead()) {
        recent_frame_ticks.push_back(bine_frame->ready_tick);
        if (!PacingOverlapEnabled()) {
            while (recent_frame_ticks.size() > bine_ahead) {
                const u64 bine_tick = recent_frame_ticks.front();
                recent_frame_ticks.pop_front();
                BbStats::WaitTimer bine_timer{BbStats::present_wait_ns};
                draw_scheduler.Wait(bine_tick);
            }
        }
    } else {
        recent_frame_ticks.clear();
    }
    return bine_frame;
}

Frame* Presenter::PrepareBlankFrame(bool bine_presentThread) {
    // Presented as the black bars alone: nothing to render. A blank flip of the guest still
    // ends its submission, as any flip does: the guest may wait for work recorded before it.
    if (!bine_presentThread) {
        draw_scheduler.EndRendering();
        SubmitInfo bine_info{};
        draw_scheduler.Flush(bine_info);
    }
    return &blank_frame;
}

void Presenter::WaitRendered(const Frame* bine_frame) {
    if (!bine_frame || !bine_frame->ready_semaphore) {
        return;
    }
    const vk::SemaphoreWaitInfo bine_info{
        .semaphoreCount = 1,
        .pSemaphores = &bine_frame->ready_semaphore,
        .pValues = &bine_frame->ready_tick,
    };
    // A lost device ends the wait (the presenter reports it); a timeout waits again.
    while (instance.GetDevice().waitSemaphores(&bine_info, 1'000'000'000) == vk::Result::eTimeout) {
    }
}

void Presenter::SetExpectedSize(u32 bine_width, u32 bine_height) {
    if (bine_width == 0 || bine_height == 0) {
        return; // minimised: keep the last size (a 0x0 frame image cannot be made, issue #31)
    }
    const float bine_ratio = expected_ratio.load(std::memory_order_relaxed);
    if (float(bine_width) / float(bine_height) > bine_ratio) {
        bine_width = u32(float(bine_height) * bine_ratio);
    } else {
        bine_height = u32(float(bine_width) / bine_ratio);
    }
    expected_width.store(bine_width, std::memory_order_relaxed);
    expected_height.store(bine_height, std::memory_order_relaxed);
}

void Presenter::EncodeInterpolated(Frame* bine_frame, u32 bine_index, vk::Image bine_image, vk::Format bine_format,
                                   u32 bine_width, u32 bine_height, vk::Format bine_displayViewFormat,
                                   const EncodePass::Settings& bine_encode,
                                   vk::CommandBuffer bine_presentCmdbuf) {
    const vk::Device bine_device = instance.GetDevice();
    if (bine_index >= Frame::MaxInterp) {
        return;
    }
    vk::Image& bine_interpImage = bine_frame->interp_image[bine_index];
    vk::ImageView& bine_interpView = bine_frame->interp_view[bine_index];
    if (!bine_interpImage) {
        const VkImageCreateInfo bine_imageInfo = vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = swapchain.GetSurfaceFormat().format,
            .extent = {bine_frame->width, bine_frame->height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
        };
        const VmaAllocationCreateInfo bine_allocInfo{
            .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        };
        VkImage bine_created{};
        if (vmaCreateImage(instance.GetAllocator(), &bine_imageInfo, &bine_allocInfo, &bine_created,
                           &bine_frame->interp_allocation[bine_index], nullptr) != VK_SUCCESS) {
            return;
        }
        bine_interpImage = bine_created;
        bine_interpView = Check<"create a frame view">(bine_device.createImageView({
            .image = bine_interpImage,
            .viewType = vk::ImageViewType::e2D,
            .format = swapchain.GetSurfaceFormat().format,
            .subresourceRange = ColorRange,
        }));
    }
    // Read as the display buffer is, with its view format: the game's display pass copies the
    // scene image's bytes as they are into a BGRA buffer, so the scene image (R8G8B8A8 by its
    // format) holds them in that order too; its own format swapped red and blue. 8-bit images are
    // made mutable (vk_frame_generation), 32-bit formats view each other.
    const bool bine_rgba8 = bine_format == vk::Format::eR8G8B8A8Unorm || bine_format == vk::Format::eB8G8R8A8Unorm;
    const bool bine_display8 = bine_displayViewFormat == vk::Format::eB8G8R8A8Srgb ||
                          bine_displayViewFormat == vk::Format::eR8G8B8A8Srgb;
    const vk::Format bine_viewFormat = bine_rgba8 && bine_display8 ? bine_displayViewFormat : bine_format;
    vk::ComponentMapping bine_mapping{};
    bine_mapping.a = vk::ComponentSwizzle::eOne;
    const vk::ImageView bine_source = Check(bine_device.createImageView({
        .image = bine_image,
        .viewType = vk::ImageViewType::e2D,
        .format = bine_viewFormat,
        .components = bine_mapping,
        .subresourceRange = ColorRange,
    }));
    // Asynchronous frame generation: into the present thread's command buffer.
    Scheduler& bine_scheduler = bine_presentCmdbuf ? present_scheduler : draw_scheduler;
    bine_scheduler.DeferOperation([bine_device, bine_source] { bine_device.destroyImageView(bine_source); });
    const auto bine_record = [this, bine_frame, bine_image, bine_source, bine_encode, bine_interpImage,
                         bine_interpView](vk::CommandBuffer bine_cmdbuf) {
        const std::array<vk::ImageMemoryBarrier2, 2> bine_before{{
            {
                .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
                .dstStageMask = (vk::PipelineStageFlagBits2::eFragmentShader),
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eNone,
                .oldLayout = (vk::ImageLayout::eGeneral),
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .image = bine_image,
                .subresourceRange = ColorRange,
            },
            {
                .srcStageMask = (vk::PipelineStageFlagBits2::eColorAttachmentOutput),
                .dstStageMask = (vk::PipelineStageFlagBits2::eColorAttachmentOutput),
                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eNone,
                .oldLayout = (vk::ImageLayout::eUndefined),
                .newLayout = (vk::ImageLayout::eColorAttachmentOptimal),
                .image = bine_interpImage,
                .subresourceRange = ColorRange,
            },
        }};
        bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 2, .pImageMemoryBarriers = bine_before.data()});
        encode_pass.Render(bine_cmdbuf, bine_source, bine_interpView, {bine_frame->width, bine_frame->height}, bine_encode);
        const std::array<vk::ImageMemoryBarrier2, 2> bine_after{{
            {
                .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderRead,
                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .oldLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .image = bine_image,
                .subresourceRange = ColorRange,
            },
            GameVkDirect::MakePresentFrameReadBarrier(
                bine_interpImage, ColorRange, GameVkDirect::VkPreserveDccEnabled(),
                GameVkDirect::PresentFrameDumpOrUavActive()),
        }};
        bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 2, .pImageMemoryBarriers = bine_after.data()});
    };
    if (bine_presentCmdbuf) {
        bine_record(bine_presentCmdbuf);
    } else {
        draw_scheduler.Record(bine_record);
    }
    bine_frame->interp_count = std::max(bine_frame->interp_count, bine_index + 1);
}

void Presenter::RecordPresent(vk::CommandBuffer bine_cmdbuf, const Frame* bine_frame, vk::Image bine_target,
                              vk::Extent2D bine_extent, vk::Image bine_source) {
    const vk::Rect2D bine_rect =
        bine_frame ? Letterbox({bine_frame->width, bine_frame->height}, bine_extent) : vk::Rect2D{{0, 0}, {0, 0}};
    const bool bine_bars = bine_rect.extent != bine_extent;
    const vk::ImageMemoryBarrier2 bine_toTransfer{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .dstAccessMask = (vk::AccessFlagBits2::eTransferWrite),
        .oldLayout = (vk::ImageLayout::eUndefined),
        .newLayout = (vk::ImageLayout::eTransferDstOptimal),
        .image = bine_target,
        .subresourceRange = ColorRange,
    };
    bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_toTransfer});
    if (bine_bars) {
        const vk::ClearColorValue bine_black{std::array{0.0f, 0.0f, 0.0f, 1.0f}};
        bine_cmdbuf.clearColorImage(bine_target, vk::ImageLayout::eTransferDstOptimal, bine_black, ColorRange);
    }
    if (bine_frame) {
        if (bine_bars) {
            const vk::MemoryBarrier2 bine_cleared{
                .srcStageMask = vk::PipelineStageFlagBits2::eClear,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eBlit,
                .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
            };
            bine_cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &bine_cleared});
        }
        const vk::ImageSubresourceLayers bine_layers{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
        const vk::ImageBlit bine_region{
            .srcSubresource = bine_layers,
            .srcOffsets = std::array{vk::Offset3D{0, 0, 0},
                                     vk::Offset3D{s32(bine_frame->width), s32(bine_frame->height), 1}},
            .dstSubresource = bine_layers,
            .dstOffsets = std::array{vk::Offset3D{bine_rect.offset.x, bine_rect.offset.y, 0},
                                     vk::Offset3D{bine_rect.offset.x + s32(bine_rect.extent.width),
                                                  bine_rect.offset.y + s32(bine_rect.extent.height), 1}},
        };
        const vk::ImageLayout bine_srcLayout = GameVkDirect::SelectPresentFrameLayout(
            GameVkDirect::VkPreserveDccEnabled(), GameVkDirect::PresentFrameDumpOrUavActive());
        bine_cmdbuf.blitImage(bine_source ? bine_source : bine_frame->image, bine_srcLayout, bine_target,
                         vk::ImageLayout::eTransferDstOptimal, bine_region, vk::Filter::eLinear);
    }

    // The port's menu and FPS counter over the frame, at display resolution.
    BbGameMenu::Poll();
    const bool bine_overlay = BbOverlay::Visible();
    const vk::ImageMemoryBarrier2 bine_afterTransfer{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = bine_overlay ? vk::PipelineStageFlagBits2::eColorAttachmentOutput
                                : vk::PipelineStageFlagBits2::eNone,
        .dstAccessMask = bine_overlay ? vk::AccessFlagBits2::eColorAttachmentRead |
                                       vk::AccessFlagBits2::eColorAttachmentWrite
                                 : vk::AccessFlagBits2::eNone,
        .oldLayout = vk::ImageLayout::eTransferDstOptimal,
        .newLayout = bine_overlay ? vk::ImageLayout::eColorAttachmentOptimal
                             : vk::ImageLayout::ePresentSrcKHR,
        .image = bine_target,
        .subresourceRange = ColorRange,
    };
    bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_afterTransfer});
    if (bine_overlay) {
        BbOverlay::Render(bine_cmdbuf, swapchain.ImageView(), bine_extent);
        const vk::ImageMemoryBarrier2 bine_toPresent{
            .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
            .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .newLayout = vk::ImageLayout::ePresentSrcKHR,
            .image = bine_target,
            .subresourceRange = ColorRange,
        };
        bine_cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bine_toPresent});
    }
}

void Presenter::Present(Frame* bine_frame, bool bine_isReusingFrame, bool) {
    BbTimeline::Note(BbTimeline::PresentBegin);
    // BB_V2_BINDLESS: the GPU passed frames' set-1 slots are reusable (the read is the
    // timeline semaphore's throttled one).
    Bindless::PollGpu(draw_scheduler);
    const auto bine_release = [&] {
        if (!bine_isReusingFrame) {
            ReleaseFrame(bine_frame);
        }
    };
    const bool bine_blank = bine_frame == &blank_frame;
    const u32 bine_generated = bine_blank ? 0 : std::min(bine_frame->interp_count, Frame::MaxInterp);
    if (!bine_blank) {
        LowLatency::Get().SetGeneratedPresents(bine_generated != 0);
    }
    LowLatency::Get().ApplySettings(); // the menu's mode to the driver (cheap when unchanged)
    // Frame generation: the generated frames first, evenly spaced over the interval between
    // real frames (smoothed), the real one last.
    using Clock = std::chrono::steady_clock;
    static Clock::time_point bine_lastReal{};
    static double bine_intervalMs = 16.667;
    const auto bine_now = Clock::now();
    if (bine_lastReal.time_since_epoch().count() != 0) {
        const double bine_ms = std::chrono::duration<double, std::milli>(bine_now - bine_lastReal).count();
        if (bine_ms > 2.0 && bine_ms < 100.0) {
            bine_intervalMs = bine_intervalMs * 0.9 + bine_ms * 0.1;
        }
    }
    bine_lastReal = bine_now;
    // BB_FRAME_GEN_ONLY=1 (diagnostics): only the generated frames are shown.
    static const bool bine_onlyInterp = bb_env("BB_FRAME_GEN_ONLY") != nullptr;
    if (!bine_blank) {
        bine_frame->interp_count = 0;
        // The FPS counter: the game's own rate and the frames generated for each of its frames.
        auto& bine_settings = BbSettings::Get();
        bine_settings.game_fps.store(float(1000.0 / bine_intervalMs), std::memory_order_relaxed);
        bine_settings.frame_gen_now.store(int(bine_generated), std::memory_order_relaxed);
    }
    if (bine_onlyInterp && bine_generated && bine_frame->interp_image[0] && !bine_frame->interp_async[0].wait_semaphore) {
        PresentImage(bine_frame, bine_frame->interp_image[0], true);
        bine_release();
        return;
    }
    for (u32 bine_i = 0; bine_i < bine_generated; ++bine_i) {
        // Asynchronous: made on the compute queue. Waited for here, on the CPU, so the graphics
        // queue never waits for the compute one (the next frame's work runs beside it).
        const FrameGeneration::Output* bine_made =
            bine_frame->interp_async[bine_i].wait_semaphore ? &bine_frame->interp_async[bine_i] : nullptr;
        if (bine_made) {
            const vk::Semaphore bine_semaphore = bine_made->wait_semaphore;
            const u64 bine_value = bine_made->wait_value;
            BbStats::WaitTimer bine_timer{BbStats::present_wait_ns};
            if (instance.GetDevice().waitSemaphores(
                    {.semaphoreCount = 1, .pSemaphores = &bine_semaphore, .pValues = &bine_value},
                    250'000'000) != vk::Result::eSuccess) {
                rasterizer->GetUpscaler().GetFrameGeneration()->ReleaseOutput(bine_made->target, bine_made->frame, {}, 0);
                continue; // not made in time: the real frame only
            }
        } else if (!bine_frame->interp_image[bine_i]) {
            break;
        }
        static std::atomic<u64> bine_shown{0};
        if (const u64 bine_n = ++bine_shown; bine_n == 1 || bine_n % 1000 == 0) {
            std::printf("Frame generation: %llu generated frames shown\n", (unsigned long long)bine_n);
        }
        LowLatency::Get().PresentStart(bine_frame->present_id, true);
        const bool bine_presented = PresentImage(bine_frame, bine_made ? vk::Image{} : bine_frame->interp_image[bine_i], false, bine_made, bine_i);
        LowLatency::Get().PresentEnd(bine_frame->present_id, true);
        if (bine_presented) {
            const double bine_atMs = bine_intervalMs * double(bine_i + 1) / double(bine_generated + 1);
            std::this_thread::sleep_until(bine_now + std::chrono::duration_cast<Clock::duration>(
                                                    std::chrono::duration<double, std::milli>(
                                                        std::clamp(bine_atMs, 1.0, 50.0))));
        }
    }
    LowLatency::Get().PresentStart(bine_blank ? 0 : bine_frame->present_id, false);
    PresentImage(bine_frame, {}, true);
    LowLatency::Get().PresentEnd(bine_blank ? 0 : bine_frame->present_id, false);
    if (SubmitLatencyTraceEnabled()) [[unlikely]] {
        SubmitLatencyTrace::OnFlipMaybePrint(bine_now);
    }
    bine_release();
}

bool Presenter::PresentImage(Frame* bine_frame, vk::Image bine_source, bool bine_last,
                             const FrameGeneration::Output* bine_generated, u32 bine_index) {
    // An asynchronous generated frame goes back to the frame generation however this ends: with
    // the submission that read it, or unread.
    u64 bine_generatedTick = 0;
    struct GiveBack {
        Presenter& self;
        const FrameGeneration::Output* output;
        const u64& tick;
        ~GiveBack() {
            if (output) {
                self.rasterizer->GetUpscaler().GetFrameGeneration()->ReleaseOutput(
                    output->target, output->frame,
                    tick ? self.present_scheduler.GetWorkSemaphore()->Handle() : vk::Semaphore{}, tick);
            }
        }
    } bine_giveBack{*this, bine_generated, bine_generatedTick};
    const u32 bine_width = u32(window.GetWidth());
    const u32 bine_height = u32(window.GetHeight());
    // Nothing to present to while the window is minimised (a 0x0 surface, issue #31).
    if (bine_width == 0 || bine_height == 0) {
        return false;
    }
    // Recreate waits for the device. Recording threads must not submit to its queues meanwhile
    // (#211); the recreation after a failed present below already uses this same mutex.
    const auto bine_recreate = [&] {
        SubmitLock bine_lock{Scheduler::submit_mutex, "presenter.recreate"};
        swapchain.Recreate(bine_width, bine_height);
        image_present_ticks_.clear();
    };
    // A resized window (or one minimised at the last try) needs a new swapchain.
    if (bine_width != swapchain.GetWidth() || bine_height != swapchain.GetHeight() ||
        !swapchain.IsPresentable()) {
        bine_recreate();
        if (!swapchain.IsPresentable()) {
            return false;
        }
    }
    const auto acquire = [&] {
        BbTimeline::Note(BbTimeline::AcquireBegin);
        BbStats::WaitTimer timer{BbStats::present_wait_ns};
        const bool ok = swapchain.AcquireNextImage();
        BbTimeline::Note(BbTimeline::AcquireEnd);
        return ok;
    };
    if (!acquire()) {
        bine_recreate();
        if (!acquire()) {
            // Resized faster than the swapchain can follow: this frame is skipped.
            LOG_WARNING(Render_Vulkan, "Skipping a frame: no swapchain image");
            return false;
        }
    }

    const vk::Image bine_swapImage = swapchain.Image();
    for (const auto& bine_slot : image_present_ticks_) {
        if (bine_slot.image == bine_swapImage && bine_slot.tick != 0) {
            if (!present_scheduler.IsFree(bine_slot.tick)) {
                BbStats::WaitTimer bine_imgTimer{BbStats::present_wait_ns};
                present_scheduler.Wait(bine_slot.tick);
            }
            break;
        }
    }

    const bool bine_blank = bine_frame == &blank_frame;
    const vk::Extent2D bine_extent = swapchain.GetExtent();
    SetExpectedSize(bine_extent.width, bine_extent.height);
    // Reset here, not when the frame is taken: a frame skipped above keeps its fence signaled.
    if (!bine_blank && bine_last) {
        Check<"reset a frame fence">(instance.GetDevice().resetFences(bine_frame->present_done));
    }

    const auto bine_cmdbuf = present_scheduler.CommandBuffer();
    if (bine_generated) {
        // Its LUT and encoding (PrepareFrame does both for the real frame and, synchronous, for
        // the generated ones in the draw stream).
        rasterizer->GetUpscaler().GetFrameGeneration()->RecordDisplayLut(bine_cmdbuf, *bine_generated);
        EncodeInterpolated(bine_frame, bine_index, bine_generated->image, bine_generated->format, bine_generated->width,
                           bine_generated->height, bine_frame->interp_view_format, bine_frame->interp_encode,
                           bine_cmdbuf);
        bine_source = bine_frame->interp_image[bine_index];
    }
    if (!bine_blank && bine_last) {
        DumpFinalFrameIfDue(instance, present_scheduler, bine_cmdbuf, bine_frame->image, bine_frame->width,
                            bine_frame->height, swapchain.GetSurfaceFormat().format);
    }
    // BB_SEQUENCE_DUMP_TRIGGER=<file> (frame generation checks): the next 16 images shown, the
    // interpolated ones ("interp") and the game's ("real") in the order they are presented.
    {
        static const char* bine_trigger = bb_env("BB_SEQUENCE_DUMP_TRIGGER");
        static int bine_left = 0, bine_index = 0;
        // BB_SEQUENCE_DUMP_COUNT: more images per trigger (rare artifacts).
        static const int bine_count = [] {
            const char* bine_env = bb_env("BB_SEQUENCE_DUMP_COUNT");
            return bine_env ? std::max(1, std::atoi(bine_env)) : 16;
        }();
        if (bine_trigger && bine_left == 0 && std::remove(bine_trigger) == 0) {
            bine_left = bine_count;
            if (!bb_env("BB_SEQUENCE_DUMP_COUNT")) bine_index = 0; // batches: numbered on
        }
        if (bine_left > 0 && !bine_blank) {
            --bine_left;
            DumpPresented(instance, present_scheduler, bine_cmdbuf, bine_source ? bine_source : bine_frame->image,
                          bine_frame->width, bine_frame->height, swapchain.GetSurfaceFormat().format, bine_index++,
                          bine_source ? "interp" : "real");
        }
    }
    RecordPresent(bine_cmdbuf, bine_blank ? nullptr : bine_frame, bine_swapImage, bine_extent, bine_source);

    // The frame's submission goes out from a recording thread (BB_ASYNC_SUBMIT); the present
    // one, waiting for it on the same queue, must not get there first.
    const bool bine_directPresent = PresentDirectPathEnabled();
    const bool bine_isDrawSemaphore =
        !bine_blank && bine_frame->ready_semaphore == draw_scheduler.GetWorkSemaphore()->Handle();
    const bool bine_readyDone =
        bine_directPresent && bine_isDrawSemaphore && draw_scheduler.IsFree(bine_frame->ready_tick);
    const bool bine_traceLat = SubmitLatencyTraceEnabled();
    if (bine_isDrawSemaphore && !bine_readyDone) {
        const u64 bine_waitSubT0 = bine_traceLat ? SubmitLatencyTrace::NowNs() : 0ull;
        BbTimeline::Note(BbTimeline::WaitSubmitBegin);
        draw_scheduler.WaitSubmitted(bine_frame->ready_tick);
        BbTimeline::Note(BbTimeline::WaitSubmitEnd);
        if (bine_traceLat) [[unlikely]] {
            const u64 bine_waitSubT1 = SubmitLatencyTrace::NowNs();
            if (bine_waitSubT1 >= bine_waitSubT0) {
                SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WaitSubmitted,
                                             bine_waitSubT1 - bine_waitSubT0);
            }
        }
    } else if (bine_traceLat && !bine_blank) [[unlikely]] {
        SubmitLatencyTrace::RecordUs(SubmitLatencyTrace::Metric::WaitSubmitted, 0u);
    }
    SubmitInfo bine_info{};
    bine_info.submit_kind = SubmitKind::Present;
    bine_info.AddWait(swapchain.GetImageAcquiredSemaphore());
    if (!bine_blank) {
        if (!bine_readyDone) {
            bine_info.AddWait(bine_frame->ready_semaphore, bine_frame->ready_tick);
        }
        if (bine_last) {
            bine_info.AddSignal(bine_frame->present_done);
        }
    }
    if (bine_generated) {
        // Reached already (Present waited on the CPU): the compute queue's writes made visible.
        bine_info.AddWait(bine_generated->wait_semaphore, bine_generated->wait_value);
    }
    bine_info.AddSignal(swapchain.GetPresentReadySemaphore());
    const u64 bine_presentId = !bine_blank && bine_last && !bine_source ? bine_frame->present_id : 0;
    bine_info.present_id = bine_presentId; // low latency: the frame's own present
    const auto bine_noteImageTick = [&](u64 bine_tick) {
        for (auto& bine_slot : image_present_ticks_) {
            if (bine_slot.image == bine_swapImage) {
                bine_slot.tick = bine_tick;
                return;
            }
        }
        image_present_ticks_.push_back({bine_swapImage, bine_tick});
    };
    const bool bine_paceGpu = !bine_blank && PresentPaceGpuEnabled(swapchain.GetPresentMode());
    if (PresentDirectPathEnabled() && !bine_paceGpu) {
        bool bine_ok = true;
        {
            SubmitLock bine_lock{Scheduler::submit_mutex, "presenter.submit-and-present"};
            const u64 bine_presentTick = present_scheduler.FlushLocked(bine_info);
            bine_noteImageTick(bine_presentTick);
            if (bine_generated) {
                bine_generatedTick = bine_presentTick;
            }
            BbStats::WaitTimer bine_timer{BbStats::present_call_ns};
            if (!swapchain.Present(bine_presentId)) {
                swapchain.Recreate(bine_width, bine_height);
                image_present_ticks_.clear();
                bine_ok = false;
            }
        }
        present_scheduler.PopPendingOperations();
        return bine_ok;
    }
    u64 bine_presentTick = 0;
    if (PresentDirectPathEnabled()) {
        {
            SubmitLock bine_lock{Scheduler::submit_mutex, "presenter.submit"};
            bine_presentTick = present_scheduler.FlushLocked(bine_info);
        }
        present_scheduler.PopPendingOperations();
    } else {
        bine_presentTick = present_scheduler.Flush(bine_info);
    }
    bine_noteImageTick(bine_presentTick);
    if (bine_generated) {
        bine_generatedTick = bine_presentTick;
    }
    if (bine_paceGpu && bine_presentTick != 0 && !present_scheduler.IsFree(bine_presentTick)) {
        BbStats::WaitTimer bine_paceTimer{BbStats::present_wait_ns};
        present_scheduler.Wait(bine_presentTick);
    }
    {
        SubmitLock bine_lock{Scheduler::submit_mutex, "presenter.present"};
        BbStats::WaitTimer bine_timer{BbStats::present_call_ns};
        if (!swapchain.Present(bine_presentId)) {
            swapchain.Recreate(bine_width, bine_height);
            image_present_ticks_.clear();
            return false;
        }
    }
    return true;
}

} // namespace Vulkan

extern "C" float bbgpu_frame_aspect(void) {
    return Vulkan::shown_aspect.load(std::memory_order_relaxed);
}
