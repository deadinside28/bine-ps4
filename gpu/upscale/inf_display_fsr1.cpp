// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: FSR 1 (EASU + RCAS) for inFAMOUS Second Son's display pass (variant S: the game draws
// its scene and UI into one small target; the display pass that stretched it to the output is
// replaced by a compute upscale into a host image the presenter shows).
//
// The game profile says the path belongs to this game; BB_INF_FSR1=1 turns it on (default off,
// and a build without the profile never runs it). The display pass is recognised where the
// rasterizer already recognises it: the draw whose colour target is a flip's display buffer. The
// previous draw's colour target is the finished frame the display pass would sample.

#include "upscale/inf_display_fsr1.h"
#include "shim/bb_env.h"
#include "render/vk_gpu_profiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <vk_mem_alloc.h>

#include "bbport_settings.h"
#include "bbport_toggles.h"
#include "game_profile.h"
#include "bbgpu/shaders/fsr1_easu_comp.h"
#include "bbgpu/shaders/inf_fsr1_rcas_comp.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/texture_cache.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

InfDisplayFsr1::InfDisplayFsr1(const Instance& instance_, Scheduler& scheduler_,
                               VideoCore::TextureCache& texture_cache_, Runtime& runtime_)
    : instance{instance_}, scheduler{scheduler_}, texture_cache{texture_cache_},
      runtime{runtime_} {
    const Game::Profile* profile = Game::Active();
    wanted = profile && profile->display_fsr1 && bb_env_on("BB_INF_FSR1");
    bgra_output = profile && profile->display_bgra;
    if (wanted) {
        std::printf("Inf display FSR1: on (%s, %s output)\n", profile->name,
                    bgra_output ? "BGRA" : "RGBA");
    }
}

InfDisplayFsr1::~InfDisplayFsr1() {
    if (resources_ready) {
        scheduler.Finish();
    }
}

bool InfDisplayFsr1::OutputSize(u32& out_width, u32& out_height) const {
    auto size = BbSettings::CurrentOutput();
    // The game's camera keeps 16:9 (the profile's camera_aspect is off): the picture is shown in
    // the middle of another shape, as the temporal upscaler's output is.
    if (size.width * 9 != size.height * 16) {
        if (size.width * 9 > size.height * 16) {
            size.width = int(std::lround(size.height * 16 / 9.0 / 2)) * 2;
        } else {
            size.height = int(std::lround(size.width * 9 / 16.0 / 2)) * 2;
        }
    }
    if (size.width < 16 || size.height < 16) {
        return false;
    }
    out_width = u32(size.width);
    out_height = u32(size.height);
    return true;
}

bool InfDisplayFsr1::EnsureResources(u32 w, u32 h, u32 ow, u32 oh, vk::Format format) {
    {
        std::scoped_lock lock{mutex};
        if (resources_ready && w == width && h == height && ow == out_width &&
            oh == out_height && format == out_format) {
            return true;
        }
    }
    // Sizes or pipelines changed: earlier work may still read the old images.
    scheduler.Finish();
    // The presenter may have taken the old images for the flip it records after this: their
    // destruction is handed to the scheduler rather than done here (as the upscaler's own
    // display buffers and other resources do).
    std::vector<Target> retired_targets;
    VideoCore::HostImage retired_intermediate;
    vk::UniqueImageView retired_intermediate_view;
    std::unique_lock lock{mutex};
    if (resources_ready && w == width && h == height && ow == out_width && oh == out_height &&
        format == out_format) {
        return true;
    }
    resources_ready = false;
    width = w;
    height = h;
    out_width = ow;
    out_height = oh;
    out_format = format;
    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    if (!easu_pipeline) {
        const auto compute = [&](const auto& code, vk::PipelineLayout layout) {
            const auto module = CompileSPV(code, device);
            auto pipeline = Check(device.createComputePipelineUnique(
                {}, vk::ComputePipelineCreateInfo{
                        .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                                  .module = module,
                                  .pName = "main"},
                        .layout = layout,
                    }));
            device.destroyShaderModule(module);
            return pipeline;
        };
        {
            const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
                {.binding = 0, .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                 .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
                {.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage,
                 .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
            }};
            easu_layout = Check(device.createDescriptorSetLayoutUnique({
                .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
                .bindingCount = u32(bindings.size()), .pBindings = bindings.data()}));
            const vk::PushConstantRange push{vk::ShaderStageFlagBits::eCompute, 0, 6 * sizeof(u32)};
            easu_pipeline_layout = Check(device.createPipelineLayoutUnique({
                .setLayoutCount = 1, .pSetLayouts = &*easu_layout,
                .pushConstantRangeCount = 1, .pPushConstantRanges = &push}));
            easu_pipeline = compute(FSR1_EASU_COMP, *easu_pipeline_layout);
        }
        {
            const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
                {.binding = 0, .descriptorType = vk::DescriptorType::eStorageImage,
                 .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
                {.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage,
                 .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
            }};
            rcas_layout = Check(device.createDescriptorSetLayoutUnique({
                .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
                .bindingCount = u32(bindings.size()), .pBindings = bindings.data()}));
            const vk::PushConstantRange push{vk::ShaderStageFlagBits::eCompute, 0, sizeof(float)};
            rcas_pipeline_layout = Check(device.createPipelineLayoutUnique({
                .setLayoutCount = 1, .pSetLayouts = &*rcas_layout,
                .pushConstantRangeCount = 1, .pPushConstantRanges = &push}));
            rcas_pipeline = compute(INF_FSR1_RCAS_COMP, *rcas_pipeline_layout);
        }
        sampler = Check(device.createSamplerUnique({
            .magFilter = vk::Filter::eLinear, .minFilter = vk::Filter::eLinear,
            .mipmapMode = vk::SamplerMipmapMode::eNearest,
            .addressModeU = vk::SamplerAddressMode::eClampToEdge,
            .addressModeV = vk::SamplerAddressMode::eClampToEdge,
            .addressModeW = vk::SamplerAddressMode::eClampToEdge}));
    }

    retired_intermediate = std::move(intermediate);
    retired_intermediate_view = std::move(intermediate_view);
    intermediate = VideoCore::HostImage(device, allocator);
    intermediate.Create(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .extent = {ow, oh, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    intermediate_view = Check(device.createImageViewUnique({
        .image = vk::Image(intermediate), .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}}));

    // One output image per display buffer address, made as its guest target with room for the
    // presenter's view (it samples the game's own format).
    for (auto& [address, target] : displays) {
        retired_targets.push_back(std::move(target));
        target = Target{};
        CreateTarget(target, format, ow, oh);
    }
    resources_ready = true;
    std::printf("Inf display FSR1: %ux%u -> %ux%u (%s, EASU + RCAS)\n", w, h, ow, oh,
                vk::to_string(format).c_str());
    lock.unlock();
    scheduler.DeferOperation(
        [targets = std::move(retired_targets),
         intermediate = std::move(retired_intermediate),
         view = std::move(retired_intermediate_view)]() mutable {
            view.reset();
            intermediate.Destroy();
            targets.clear();
        });
    return true;
}

bool InfDisplayFsr1::CreateTarget(Target& target, vk::Format format, u32 w, u32 h) {
    const auto device = instance.GetDevice();
    // The presented image is in the video-out memory order (the presenter's view of it for the
    // display attribute): BGRA when the profile says the game's buffers are B8G8R8A8, RGBA
    // otherwise. RCAS writes it through an RGBA8 view: the view keeps the components' names, so
    // a B8G8R8A8 image gets its B,G,R bytes right (the previous blit from an RGBA image did not
    // convert the order on RADV).
    target.store_view.reset();
    target.image = VideoCore::HostImage(device, instance.GetAllocator());
    target.image.Create(vk::ImageCreateInfo{
        .flags = vk::ImageCreateFlagBits::eMutableFormat |
                 vk::ImageCreateFlagBits::eExtendedUsage,
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
                 vk::ImageUsageFlagBits::eTransferSrc,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    // The shader's image qualifier is rgba8: the view is RGBA8 even for a BGRA image.
    target.store_view = Check(device.createImageViewUnique({
        .image = vk::Image(target.image), .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}}));
    target.format = format;
    target.width = w;
    target.height = h;
    target.flip = ~0ull; // filled by a display draw first
    target.valid = true;
    return true;
}

bool InfDisplayFsr1::EnsureSource(VideoCore::Image& image) {
    const vk::Image handle = image.GetImage();
    if (source_view.view && source_view.image == handle && source_view.uid == image.image_uid) {
        return true;
    }
    if (source_view.view) {
        // Draws recorded before this may still read it: freed once the GPU is past them.
        scheduler.DeferOperation(
            [view = std::move(source_view.view)]() mutable { view.reset(); });
    }
    source_view.image = handle;
    source_view.uid = image.image_uid;
    // The finished frame's bytes as they are: FSR 1 works on the encoded SDR frame (the same
    // values the game's own display stretch would copy).
    const vk::Format format =
        image.info.pixel_format == vk::Format::eR8G8B8A8Srgb
            ? vk::Format::eR8G8B8A8Unorm
            : image.info.pixel_format == vk::Format::eB8G8R8A8Srgb
                  ? vk::Format::eB8G8R8A8Unorm
                  : image.info.pixel_format;
    if (format != vk::Format::eR8G8B8A8Unorm && format != vk::Format::eB8G8R8A8Unorm) {
        return false;
    }
    source_view.view = Check(instance.GetDevice().createImageViewUnique({
        .image = handle, .viewType = vk::ImageViewType::e2D, .format = format,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}}));
    return true;
}

void InfDisplayFsr1::Record(VAddr display, VideoCore::Image& source, Target& target, u32 w, u32 h,
                            u32 ow, u32 oh) {
    const vk::ImageView source_view_handle = *source_view.view;
    const vk::Image intermediate_image = vk::Image(intermediate);
    const vk::ImageView intermediate_view_handle = *intermediate_view;
    const vk::ImageView present_view_handle = *target.store_view;
    const vk::Image present_image = vk::Image(target.image);
    const vk::Sampler sampler_handle = *sampler;
    const vk::Pipeline easu = *easu_pipeline;
    const vk::PipelineLayout easu_layout_handle = *easu_pipeline_layout;
    const vk::Pipeline rcas = *rcas_pipeline;
    const vk::PipelineLayout rcas_layout_handle = *rcas_pipeline_layout;
    const float sharpness = BbSettings::Get().sharpen
                                ? std::clamp(BbSettings::Get().sharpness.load(), 0.0f, 2.0f)
                                : 0.0f;

    // The profiler's segment starts here: the dispatch and the commands after it are charged to
    // it (a timestamp written after the recording would measure only what follows). RCAS gets
    // its own segment: the two passes differ in cost and want separate numbers.
    auto* const profiler = GpuProfiler::Get();
    if (profiler) {
        profiler->Mark(0x1F5A'0001ull,
                       [] { return std::string{"upscaler EASU (FSR 1, display)"}; });
    }
    // The frame's last draw is still open; the dispatch goes after it.
    scheduler.EndRendering();
    // The game's own layout tracking brings the frame to a shader read (as the FSR 3 path does).
    runtime.Transit(&source, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.FlushBarriers();

    scheduler.RecordCrumb(
        {.name = "infamous display FSR1"},
        [=](vk::CommandBuffer cmd) {
            const auto image_barrier = [&](vk::Image image, vk::ImageLayout old_layout,
                                           vk::PipelineStageFlags2 src, vk::AccessFlags2 src_access,
                                           vk::PipelineStageFlags2 dst,
                                           vk::AccessFlags2 dst_access) {
                const vk::ImageMemoryBarrier2 barrier{
                    .srcStageMask = src, .srcAccessMask = src_access,
                    .dstStageMask = dst, .dstAccessMask = dst_access,
                    .oldLayout = old_layout, .newLayout = vk::ImageLayout::eGeneral,
                    .image = image,
                    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
                cmd.pipelineBarrier2(
                    {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
            };
            constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
            constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
            constexpr auto rw = vk::AccessFlagBits2::eMemoryRead |
                                vk::AccessFlagBits2::eMemoryWrite;

            image_barrier(intermediate_image, vk::ImageLayout::eUndefined, all, rw, compute,
                          vk::AccessFlagBits2::eShaderStorageWrite);
            const vk::DescriptorImageInfo src{.sampler = sampler_handle,
                                              .imageView = source_view_handle,
                                              .imageLayout = vk::ImageLayout::eGeneral};
            const vk::DescriptorImageInfo easu_out{.imageView = intermediate_view_handle,
                                                   .imageLayout = vk::ImageLayout::eGeneral};
            const std::array<vk::WriteDescriptorSet, 2> easu_writes{{
                {.dstBinding = 0, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eCombinedImageSampler, .pImageInfo = &src},
                {.dstBinding = 1, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &easu_out},
            }};
            const std::array<u32, 6> params{w, h, w, h, ow, oh};
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, easu);
            cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, easu_layout_handle, 0,
                                     easu_writes);
            cmd.pushConstants(easu_layout_handle, vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(params), params.data());
            cmd.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
        });

    if (profiler) {
        profiler->Mark(0x1F5A'0002ull,
                       [] { return std::string{"upscaler RCAS (FSR 1, display)"}; });
    }

    // RCAS reads the EASU result and writes the presented image directly, through its RGBA8
    // view (BGR stores when the video-out order is BGRA).
    scheduler.Record([=](vk::CommandBuffer cmd) {
            const auto image_barrier = [&](vk::Image image, vk::ImageLayout old_layout,
                                           vk::PipelineStageFlags2 src, vk::AccessFlags2 src_access,
                                           vk::PipelineStageFlags2 dst,
                                           vk::AccessFlags2 dst_access) {
                const vk::ImageMemoryBarrier2 barrier{
                    .srcStageMask = src, .srcAccessMask = src_access,
                    .dstStageMask = dst, .dstAccessMask = dst_access,
                    .oldLayout = old_layout, .newLayout = vk::ImageLayout::eGeneral,
                    .image = image,
                    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
                cmd.pipelineBarrier2(
                    {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
            };
            constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
            constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
            constexpr auto rw = vk::AccessFlagBits2::eMemoryRead |
                                vk::AccessFlagBits2::eMemoryWrite;

            const vk::MemoryBarrier2 upscaled{
                .srcStageMask = compute, .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = compute,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                 vk::AccessFlagBits2::eShaderStorageWrite,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &upscaled});
            image_barrier(present_image, vk::ImageLayout::eUndefined, all, rw, compute,
                          vk::AccessFlagBits2::eShaderStorageWrite);
            const vk::DescriptorImageInfo in{.imageView = intermediate_view_handle,
                                             .imageLayout = vk::ImageLayout::eGeneral};
            const vk::DescriptorImageInfo out{.imageView = present_view_handle,
                                              .imageLayout = vk::ImageLayout::eGeneral};
            const std::array<vk::WriteDescriptorSet, 2> rcas_writes{{
                {.dstBinding = 0, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &in},
                {.dstBinding = 1, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &out},
            }};
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, rcas);
            cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, rcas_layout_handle, 0,
                                     rcas_writes);
            cmd.pushConstants(rcas_layout_handle, vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(sharpness), &sharpness);
            cmd.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
            // The presenter reads the image it shows: its own barrier then changes the layout.
            image_barrier(present_image, vk::ImageLayout::eGeneral, compute,
                          vk::AccessFlagBits2::eShaderStorageWrite, all, rw);
        });

    // Closes the RCAS segment: without it its label would run to the frame's next timestamp.
    if (profiler) {
        profiler->Mark(0x1F5A'0003ull,
                       [] { return std::string{"upscaler FSR 1 display tail"}; });
    }

    if (++printed <= 3 || (printed & (printed - 1)) == 0) {
        std::printf("Inf display FSR1: frame %llu %ux%u -> %ux%u display %#llx\n",
                    static_cast<unsigned long long>(
                        BbStats::frame_number.load(std::memory_order_relaxed)),
                    w, h, ow, oh, static_cast<unsigned long long>(display));
    }
}

bool InfDisplayFsr1::OnDisplayDraw(VAddr display, VideoCore::ImageId source,
                                   vk::Format display_format) {
    if (!wanted) {
        return false;
    }
    if (!source) {
        Invalidate(display); // the draw is left to the game: its flip shows the guest buffer
        return false;
    }
    const u64 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    // The draw is left to the game: a host image from an earlier frame at this address must
    // not stand in for it at the flip (which may come after this draw).
    const auto fallback = [&] {
        Invalidate(display);
        return false;
    };
    if (frame == handled_frame) {
        return fallback();
    }
    auto& image = texture_cache.GetImage(source);
    const u32 w = image.info.size.width, h = image.info.size.height;
    if (w < 16 || h < 16) {
        return fallback();
    }
    u32 ow = 0, oh = 0;
    if (!OutputSize(ow, oh) || w >= ow || h >= oh) {
        return fallback(); // not a reduced frame: nothing to upscale
    }
    const vk::Format format = image.info.pixel_format;
    if (format != vk::Format::eR8G8B8A8Unorm && format != vk::Format::eR8G8B8A8Srgb &&
        format != vk::Format::eB8G8R8A8Unorm && format != vk::Format::eB8G8R8A8Srgb) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("Inf display FSR1: the finished frame is %s %ux%u, not RGBA8: left to the game\n",
                        vk::to_string(format).c_str(), w, h);
        }
        return fallback();
    }
    // The presenter samples the host image through the display target's view format: the image's
    // memory must use its channel order (the guest target and the game's render target may
    // differ: RGBA frame, BGRA video-out).
    vk::Format out_format = vk::Format::eUndefined;
    if (bgra_output) {
        out_format = vk::Format::eB8G8R8A8Unorm;
    } else {
        switch (display_format) {
        case vk::Format::eR8G8B8A8Unorm:
        case vk::Format::eR8G8B8A8Srgb:
            out_format = vk::Format::eR8G8B8A8Unorm;
            break;
        case vk::Format::eB8G8R8A8Unorm:
        case vk::Format::eB8G8R8A8Srgb:
            out_format = vk::Format::eB8G8R8A8Unorm;
            break;
        default:
            break;
        }
    }
    if (out_format == vk::Format::eUndefined) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("Inf display FSR1: the display target is %s, not 8-bit RGBA: left to the game\n",
                        vk::to_string(display_format).c_str());
        }
        return fallback();
    }
    const auto physical_device = instance.GetPhysicalDevice();
    const auto storage_ok = [&](vk::Format format) {
        return (physical_device.getFormatProperties(format).optimalTilingFeatures &
                vk::FormatFeatureFlagBits::eStorageImage) != vk::FormatFeatureFlags{};
    };
    if (!storage_ok(vk::Format::eR8G8B8A8Unorm) || !storage_ok(out_format)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("Inf display FSR1: 8-bit RGBA storage images unsupported: left to the game\n");
        }
        return fallback();
    }
    if (!EnsureResources(w, h, ow, oh, out_format) || !EnsureSource(image)) {
        return fallback();
    }
    Target* target = nullptr;
    Target retired;
    bool recreate = false;
    {
        std::scoped_lock lock{mutex};
        Target& slot = displays[display];
        if (!slot.valid || slot.format != out_format || slot.width != ow ||
            slot.height != oh) {
            retired = std::move(slot);
            slot = Target{};
            CreateTarget(slot, out_format, ow, oh);
            recreate = true;
        }
        target = &slot;
    }
    // The recording and the deferred destruction do not need the map lock: only this thread
    // changes it, and a flip waits for the recording thread to drain before it asks (the
    // presenter's Override takes it).
    if (recreate) {
        scheduler.DeferOperation([old = std::move(retired)]() mutable {});
    }
    Record(display, image, *target, w, h, ow, oh);
    {
        std::scoped_lock lock{mutex};
        // This image is the frame the next flip at this address presents; a later one is not
        // shown from it.
        target->flip = flips + 1;
        handled_frame = frame;
    }
    return true;
}

void InfDisplayFsr1::Invalidate(VAddr address) {
    std::scoped_lock lock{mutex};
    const auto it = displays.find(address);
    if (it != displays.end()) {
        it->second.flip = ~0ull;
    }
}

bool InfDisplayFsr1::Override(VAddr address, Display& display) {
    if (!wanted) {
        return false;
    }
    // A display draw recorded since the last flip belongs to this one (the command processor
    // drains the recording thread before a flip asks). An image whose draw was left to the
    // game, or one made for a flip that has already gone, is not shown for it.
    std::scoped_lock lock{mutex};
    const u64 flip = ++flips;
    const auto it = displays.find(address);
    if (it == displays.end() || !it->second.valid || it->second.flip != flip) {
        return false;
    }
    display = {vk::Image(it->second.image), it->second.format, it->second.width,
               it->second.height};
    return true;
}

} // namespace Vulkan
