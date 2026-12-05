// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "upscale/vk_vbao.h"
#include "shim/bb_env.h"

#include <array>
#include <cstdio>
#include <span>
#include <algorithm>
#include <cstdlib>
#include <utility>

#include "bbport_settings.h"

#include "upscale/upscale_vk_helpers.h"
#include "textures/texture_cache.h"
#include "upscale/vk_camera_motion.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "bbgpu/shaders/vbao_comp.h"
#include "bbgpu/shaders/vbao_blur_comp.h"
#include "bbgpu/shaders/vbao_blur_rgba_comp.h"
#include "bbgpu/shaders/vbao_view_comp.h"

namespace Vulkan {

namespace {

struct PushConstants {
    std::array<std::array<float, 4>, 3> view_rows; // world to view rotation
    std::array<float, 4> proj;         // x scale, y scale, z scale, z offset (ndc +y down)
    std::array<float, 2> size;         // output pixels
    std::array<float, 2> normal_scale; // normal texels per output pixel
    float depth_scale;                 // depth pixels per output pixel
    float radius;                      // view units (metres)
    float thickness;                   // assumed thickness of the depth layer, view units
    float intensity;                   // exponent on the visibility
    float max_radius_px;
    u32 frame;       // sample pattern rotation; 0 when nothing accumulates frames
    u32 normal_mode; // 1: G-buffer normals through view_rows
};

struct BlurConstants {
    std::array<float, 2> size;
    s32 radius;
    float tolerance;
    float normal_power;
};

[[nodiscard]] std::array<vk::DescriptorSetLayoutBinding, 3> MakeVbaoLayoutBindings() {
    return {
        UpscaleVk::ComputeBinding(0u, vk::DescriptorType::eSampledImage),
        UpscaleVk::ComputeBinding(1u, vk::DescriptorType::eStorageImage),
        UpscaleVk::ComputeBinding(2u, vk::DescriptorType::eSampledImage),
    };
}

} // namespace

Vbao::Vbao(const Instance& instance_, Scheduler& scheduler_,
           VideoCore::TextureCache& texture_cache_, Runtime& runtime_, const CameraMotion& camera_)
    : instance{instance_}, scheduler{scheduler_}, texture_cache{texture_cache_}, runtime{runtime_},
      camera{camera_} {
    const auto device = instance.GetDevice();
    const auto layout_bindings = MakeVbaoLayoutBindings();
    desc_layout = UpscaleVk::CreatePushComputeSetLayout(device, layout_bindings);
    pipeline_layout =
        UpscaleVk::CreateComputePushLayout(device, *desc_layout, sizeof(PushConstants));
    const std::array<std::pair<vk::UniquePipeline*, std::span<const u32>>, 4> stages{{
        {&pipeline, VBAO_COMP},
        {&blur_pipeline, VBAO_BLUR_COMP},
        {&blur_rgba_pipeline, VBAO_BLUR_RGBA_COMP},
        {&view_pipeline, VBAO_VIEW_COMP},
    }};
    for (const auto& [dst, words] : stages) {
        *dst = UpscaleVk::CreateComputePipelineFromWords(device, *pipeline_layout, words);
    }
}

Vbao::~Vbao() = default;

bool Vbao::Enabled() const {
    return BbSettings::Get().vbao && camera.Enabled();
}

void Vbao::OnAoPass(VideoCore::ImageId target, VideoCore::ImageId normals_id, bool temporal) {
    const auto proj = camera.SceneProjection();
    const VideoCore::ImageId depth_id = camera.Depth();
    if (!target || !depth_id || proj[0] == 0.0f || proj[1] == 0.0f) {
        return;
    }
    auto& depth = texture_cache.GetImage(depth_id);
    auto& ao = texture_cache.GetImage(target);
    const auto depth_format = depth.info.pixel_format;
    const auto ao_format = ao.info.pixel_format;
    // The half-size path: an RGBA8 target of half the depth's size (rounded up).
    const bool half = ao_format == vk::Format::eR8G8B8A8Unorm;
    const u32 scale = half ? 2 : 1;
    if (!(ao.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&ao, vk::ImageUsageFlagBits::eStorage);
    }
    if ((depth_format != vk::Format::eD32Sfloat && depth_format != vk::Format::eD32SfloatS8Uint) ||
        (ao_format != vk::Format::eR8Unorm && !half) ||
        !(ao.usage_flags & vk::ImageUsageFlagBits::eStorage) ||
        ao.info.size.width != (depth.info.size.width + scale - 1) / scale ||
        ao.info.size.height != (depth.info.size.height + scale - 1) / scale) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("VBAO: skipped (depth %s %ux%u, AO target %s %ux%u)\n",
                        vk::to_string(depth_format).c_str(), depth.info.size.width,
                        depth.info.size.height, vk::to_string(ao.info.pixel_format).c_str(),
                        ao.info.size.width, ao.info.size.height);
        }
        return;
    }
    // The scene's viewport; the targets may be allocated larger (aligned height).
    auto [width, height] = camera.RenderSize();
    width = width ? std::min((width + scale - 1) / scale, ao.info.size.width) : ao.info.size.width;
    height =
        height ? std::min((height + scale - 1) / scale, ao.info.size.height) : ao.info.size.height;
    frame_ao = target;
    frame_ao_width = width;
    frame_ao_height = height;
    if (!Enabled()) {
        return;
    }
    {
        static bool logged[2] = {};
        if (!logged[half]) {
            logged[half] = true;
            std::printf("VBAO: on, %ux%u into the game's %s AO (%s %ux%u)\n", width, height,
                        half ? "half-size" : "upsampled", vk::to_string(ao_format).c_str(),
                        ao.info.size.width, ao.info.size.height);
        }
    }

    // BB_VBAO_RADIUS / BB_VBAO_THICKNESS (metres), BB_VBAO_POWER: tuning without a rebuild.
    static const float radius = bb_env_float("BB_VBAO_RADIUS", 1.5f);
    static const float thickness = bb_env_float("BB_VBAO_THICKNESS", 0.4f);
    static const float power = bb_env_float("BB_VBAO_POWER", 1.5f);
    // The G-buffer normals: a colour image covering the depth (BB_VBAO_NORMALS=0: from depth
    // only, A/B).
    static const bool use_normals = bb_env_float("BB_VBAO_NORMALS", 1.0f) != 0.0f;
    VideoCore::Image* normals = nullptr;
    if (use_normals && normals_id) {
        auto& image = texture_cache.GetImage(normals_id);
        const bool fits = !image.info.props.is_depth && image.backing &&
                          image.info.size.width >= depth.info.size.width / 2 &&
                          image.info.size.height >= depth.info.size.height / 2;
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::printf("VBAO: G-buffer normals %s %ux%u%s\n",
                        vk::to_string(image.info.pixel_format).c_str(), image.info.size.width,
                        image.info.size.height, fits ? "" : ": not used");
        }
        if (fits) {
            normals = &image;
        }
    }
    const auto view = camera.SceneView();
    const PushConstants push{
        .view_rows = {{{view[0], view[1], view[2], 0.0f},
                       {view[4], view[5], view[6], 0.0f},
                       {view[8], view[9], view[10], 0.0f}}},
        .proj = proj,
        .size = {float(width), float(height)},
        .normal_scale = {normals ? float(normals->info.size.width) / float(ao.info.size.width) : 1.0f,
                         normals ? float(normals->info.size.height) / float(ao.info.size.height)
                                 : 1.0f},
        .depth_scale = float(scale),
        .radius = radius,
        .thickness = thickness,
        .intensity = power,
        .max_radius_px = 0.1f * float(height),
        .frame = temporal ? ++frame : 0u,
        .normal_mode = normals ? 1u : 0u,
    };

    const auto device = instance.GetDevice();
    // The raw AO and view depth, denoised into the game's target.
    if (!raw_image || raw_width != ao.info.size.width || raw_height != ao.info.size.height) {
        scheduler.Finish();
        raw_view.reset();
        raw_width = ao.info.size.width;
        raw_height = ao.info.size.height;
        raw_image = UpscaleVk::MakeHostImage2D<VideoCore::HostImage>(
            device, instance.GetAllocator(), vk::Format::eR16G16B16A16Sfloat, raw_width,
            raw_height, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
        raw_view = UpscaleVk::CreateUniqueView2D(device, vk::Image(raw_image),
                                                 vk::Format::eR16G16B16A16Sfloat);
    }
    // BB_VBAO_BLUR: denoise taps per side (2: 5x5; 0: the raw AO). BB_VBAO_BLUR_DEPTH: relative
    // depth difference that stops the blur.
    static const s32 blur = s32(bb_env_float("BB_VBAO_BLUR", 2.0f));
    static const float blur_depth = bb_env_float("BB_VBAO_BLUR_DEPTH", 0.05f);
    // BB_VBAO_BLUR_NORMAL: how sharply the blur stops at normal changes (0: ignores normals).
    static const float blur_normal = bb_env_float("BB_VBAO_BLUR_NORMAL", 8.0f);
    const BlurConstants blur_push{
        .size = push.size,
        .radius = std::clamp(blur, 0, 4),
        .tolerance = blur_depth,
        .normal_power = blur_normal,
    };

    const auto depth_view = UpscaleVk::CreateRawView2D(
        device, vk::Image(depth.backing->image), depth_format, vk::ImageAspectFlagBits::eDepth);
    const auto ao_view =
        UpscaleVk::CreateRawView2D(device, vk::Image(ao.backing->image), ao_format);

    // Without the G-buffer normals the depth stands in for binding 2 (not read).
    const auto normal_view = UpscaleVk::CreateRawView2D(
        device, vk::Image(normals ? normals->backing->image : depth.backing->image),
        normals ? normals->info.pixel_format : depth_format,
        normals ? vk::ImageAspectFlagBits::eColor : vk::ImageAspectFlagBits::eDepth);

    scheduler.EndRendering();
    if (normals) {
        runtime.Transit(normals, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
    }
    runtime.Transit(&depth, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&ao, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    half ? vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite
                         : vk::AccessFlagBits2::eShaderWrite);
    runtime.FlushBarriers();

    scheduler.RecordCrumb({.name = "vbao"}, [push, blur_push, depth_view, ao_view, normal_view,
                                              raw = vk::Image(raw_image), raw_view = *raw_view,
                                              pipeline = *pipeline,
                                              blur_pipeline = half ? *blur_rgba_pipeline
                                                                   : *blur_pipeline,
                                              layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
        const auto push_images = [&](vk::ImageView sampled, vk::ImageView storage,
                                     vk::ImageView extra = {}) {
            const std::array<vk::DescriptorImageInfo, 3> infos = {
                UpscaleVk::DescriptorView(sampled, vk::ImageLayout::eGeneral),
                UpscaleVk::DescriptorView(storage, vk::ImageLayout::eGeneral),
                UpscaleVk::DescriptorView(extra, vk::ImageLayout::eGeneral),
            };
            const std::array<vk::WriteDescriptorSet, 3> writes = {
                UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &infos[0]),
                UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
                UpscaleVk::ImageWrite(2, vk::DescriptorType::eSampledImage, &infos[2]),
            };
            cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0,
                                        std::span(writes.data(), extra ? 3 : 2));
        };
        const u32 groups_x = (u32(push.size[0]) + 7) / 8, groups_y = (u32(push.size[1]) + 7) / 8;
        // The raw image is rewritten whole each frame: its old contents are not kept.
        constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
        UpscaleVk::BarrierImage2(cmdbuf, raw, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined, cs, vk::AccessFlagBits2::eShaderRead,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderWrite);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        push_images(depth_view, raw_view, normal_view);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch(groups_x, groups_y, 1);

        UpscaleVk::BarrierImage2(cmdbuf, raw, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderWrite,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderRead);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, blur_pipeline);
        push_images(raw_view, ao_view);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(blur_push),
                             &blur_push);
        cmdbuf.dispatch(groups_x, groups_y, 1);
    });

    scheduler.DeferOperation([device, depth_view, ao_view, normal_view] {
        device.destroyImageView(depth_view);
        device.destroyImageView(ao_view);
        device.destroyImageView(normal_view);
    });
}

void Vbao::OnUpscaled(vk::Image output, u32 width, u32 height) {
    if (BbSettings::Get().debug_view != BbSettings::DebugAo || !frame_ao) {
        return;
    }
    // The upscaler's own output image (RGBA8 storage, General layout): the UI and the display
    // read this one, not the game's frame.
    DrawView(frame_ao, output, width, height, nullptr);
    view_drawn = true;
}

void Vbao::OnDisplayPass(VideoCore::ImageId frame) {
    const VideoCore::ImageId ao_id = frame_ao;
    const bool drawn = std::exchange(view_drawn, false);
    frame_ao = {};
    if (BbSettings::Get().debug_view != BbSettings::DebugAo || drawn) {
        return;
    }
    if (!frame || !ao_id) {
        return;
    }
    auto& color = texture_cache.GetImage(frame);
    if (color.info.pixel_format == vk::Format::eR8G8B8A8Unorm &&
        !(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage);
    }
    if (color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        return;
    }
    if (V2Ready::DccBarrierFixEnabled() &&
        !(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage);
        if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
            return;
        }
    }
    DrawView(ao_id, vk::Image(color.backing->image), color.info.size.width,
             color.info.size.height, &color);
}

void Vbao::DrawView(VideoCore::ImageId ao_id, vk::Image output, u32 width, u32 height,
                    VideoCore::Image* guest) {
    auto& ao = texture_cache.GetImage(ao_id);
    const auto ao_format = ao.info.pixel_format;
    if (ao_format != vk::Format::eR8Unorm && ao_format != vk::Format::eR8G8B8A8Unorm) {
        return;
    }
    const struct {
        std::array<float, 2> frame_size;
        std::array<float, 2> ao_size;
    } push{
        .frame_size = {float(width), float(height)},
        .ao_size = {float(frame_ao_width), float(frame_ao_height)},
    };

    const auto device = instance.GetDevice();
    const auto ao_view =
        UpscaleVk::CreateRawView2D(device, vk::Image(ao.backing->image), ao_format);
    const auto color_view =
        UpscaleVk::CreateRawView2D(device, output, vk::Format::eR8G8B8A8Unorm);

    scheduler.EndRendering();
    runtime.Transit(&ao, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    if (guest) {
        runtime.Transit(guest, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderWrite);
    }
    runtime.FlushBarriers();

    const auto barrier_stage = [](vk::CommandBuffer cmdbuf, vk::Image img, vk::ImageLayout from_l,
                                vk::PipelineStageFlags2 from_s, vk::AccessFlags2 from_a,
                                vk::ImageLayout to_l, vk::PipelineStageFlags2 to_s,
                                vk::AccessFlags2 to_a) {
        UpscaleVk::BarrierImage2(cmdbuf, img, vk::ImageAspectFlagBits::eColor, from_l, from_s,
                                 from_a, to_l, to_s, to_a);
    };
    scheduler.RecordCrumb({.name = "vbao view"}, [push, ao_view, color_view, output,
                                                   barrier_stage, own_barriers = guest == nullptr,
                                                   pipeline = *view_pipeline,
                                                   layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
        // An image outside the texture cache: its barriers are recorded here.
        constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
        constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
        constexpr auto rw = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
        if (own_barriers) {
            barrier_stage(cmdbuf, output, vk::ImageLayout::eGeneral, all,
                          vk::AccessFlagBits2::eMemoryWrite, vk::ImageLayout::eGeneral, cs,
                          vk::AccessFlagBits2::eShaderWrite);
        }
        const std::array<vk::DescriptorImageInfo, 2> desc_imgs = {
            UpscaleVk::DescriptorView(ao_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(color_view, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 2> desc_writes = {
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &desc_imgs[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &desc_imgs[1]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, desc_writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch((u32(push.frame_size[0]) + 7) / 8, (u32(push.frame_size[1]) + 7) / 8, 1);
        if (own_barriers) {
            barrier_stage(cmdbuf, output, vk::ImageLayout::eGeneral, cs,
                          vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral, all, rw);
        }
    });

    scheduler.DeferOperation([device, ao_view, color_view] {
        device.destroyImageView(ao_view);
        device.destroyImageView(color_view);
    });
}

} // namespace Vulkan
