// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport: the upscaler's own passes: TAA, FSR 1 EASU, the extra sharpening, the reactive mask,
// SMAA, and what it notes of the scene's blended draws and composite. Split out of
// vk_temporal_upscaler.cpp (2026-10-26).

#include "upscale/vk_temporal_upscaler.h"
#include "shim/bb_env.h"
#include "render/v2_ready.h"
#include "render/vk_gpu_profiler.h"
#include "upscale/motion_history.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/ui_composition.h"

#include <array>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <vk_mem_alloc.h>

#include "bbport_guest_hooks.h"
#include "bbport_settings.h"
#include "bbport_toggles.h"
#include "ffx_vk_portable.h"
#include "bbgpu/shaders/upscale_merge_comp.h"
#include "bbgpu/shaders/upscale_reactive_comp.h"
#include "bbgpu/shaders/taa_comp.h"
#include "bbgpu/shaders/taa_sharpen_comp.h"
#include "bbgpu/shaders/taa_sharpen_ldr_comp.h"
#include "bbgpu/shaders/fsr1_easu_comp.h"
#include "bbgpu/shaders/fsr4_decode_comp.h"
#include "bbgpu/shaders/fsr4_encode_comp.h"
#include "bbgpu/shaders/fsr4_reactive_comp.h"
#include "vulkan/shader_module.h"
#include "upscale/vk_camera_motion.h"
#include "upscale/vk_frame_generation.h"
#include "upscale/vk_smaa.h"
#include "render/vk_frame_capture.h"
#include "vulkan/instance.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/texture_cache.h"
#include "upscale/upscale_vk_helpers.h"
#include "upscale/upscaler_internal.h"

namespace Vulkan {

void TemporalUpscaler::RecordTaa(vk::CommandBuffer cmdbuf, vk::ImageView color,
                                vk::ImageView depth) {
    // Make scene writes and the last storage-image history writes visible to sampled reads.
    UpscaleVk::BarrierMemory2(
        cmdbuf, vk::PipelineStageFlagBits2::eAllCommands,
        vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderStorageWrite,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite);
    // Histories alternate between reads and writes. Queue ordering plus this dependency
    // protects both the previous write and a reused destination's previous read.
    const auto old_layout = reset ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;
    const auto hist_src_access = vk::AccessFlagBits2::eMemoryRead |
                                 vk::AccessFlagBits2::eMemoryWrite |
                                 vk::AccessFlagBits2::eShaderStorageWrite;
    const auto hist_dst_access =
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite;
    const std::array<vk::ImageMemoryBarrier2, 3> barriers{
        UpscaleVk::MakeImageBarrier2(vk::Image(taa_history[0]), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
        UpscaleVk::MakeImageBarrier2(vk::Image(taa_history[1]), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
        UpscaleVk::MakeImageBarrier2(vk::Image(opaque_image), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = u32(barriers.size()),
                                               .pImageMemoryBarriers = barriers.data()});
    const std::array<vk::ImageView, 7> views{
        color, depth, *motion_view, *taa_history_views[1 - taa_next],
        *output_view, *taa_history_views[taa_next], *opaque_view};
    std::array<vk::DescriptorImageInfo, 7> infos{};
    std::array<vk::WriteDescriptorSet, 7> writes{};
    for (u32 i = 0; i < infos.size(); ++i) {
        infos[i] = UpscaleVk::DescriptorView(views[i], vk::ImageLayout::eGeneral,
                                             i < 4 ? *taa_sampler : vk::Sampler{});
        writes[i] = UpscaleVk::ImageWrite(
            i,
            i < 4 ? vk::DescriptorType::eCombinedImageSampler : vk::DescriptorType::eStorageImage,
            &infos[i]);
    }
    struct Params {
        std::array<float, 2> jitter;
        u32 reset, pad;
        std::array<std::array<float, 4>, 3> depth;
    } params{jitter, reset ? 1u : 0u, bb_env("BB_TAA_DIAGNOSTICS") ?
                 u32(std::clamp(std::atoi(bb_env("BB_TAA_DIAGNOSTICS")),1,3)) : 0u,
             camera_motion.TaaDepthParameters()};
    // Optional techniques for A/B in one run (BB_TOGGLE_FILE bits 51-54): tonemapped blending,
    // YCoCg clipping, variance clipping, 3x3 reconstruction. Measured in game on 2026-10-02
    // (static and panning camera, interleaved captures): none improved stability beyond run
    // noise; YCoCg clipping and the reconstruction made it worse. Default: all off.
    params.pad |= (BbToggle::Disabled(BbToggle::TaaTonemapBlend) ? 1u << 8 : 0u) |
                  (BbToggle::Disabled(BbToggle::TaaClip) ? 2u << 8 : 0u) |
                  (BbToggle::Disabled(BbToggle::TaaVariance) ? 4u << 8 : 0u) |
                  (BbToggle::Disabled(BbToggle::TaaFilter) ? 8u << 8 : 0u) |
                  (BbToggle::Disabled(BbToggle::TaaKeepNearerHistory) ? 16u << 8 : 0u);
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *taa_pipeline);
    if (params.pad & 0xffu) {
        static u32 diagnostic_frames = 0;
        if (diagnostic_frames++ < 16)
            std::printf("TAA diagnostic: reset=%u jitter=%.6f,%.6f mode=%u\n",
                        params.reset, jitter[0], jitter[1], params.pad);
    }
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *taa_pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*taa_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(params), &params);
    cmdbuf.dispatch((out_width + 7) / 8, (out_height + 7) / 8, 1);
    const auto& settings = BbSettings::Get();
    const float strength = std::clamp(settings.sharpness.load(), 0.0f, 2.0f);
    if (settings.sharpen && strength > 0.0f && !(params.pad & 0xffu)) {
        UpscaleVk::BarrierMemory2(
            cmdbuf, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderStorageWrite, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
        const std::array<vk::DescriptorImageInfo, 2> sharpen_infos{
            UpscaleVk::DescriptorView(*taa_history_views[taa_next], vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(*output_view, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 2> sharpen_writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &sharpen_infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &sharpen_infos[1]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *taa_sharpen_pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
                                    *taa_sharpen_pipeline_layout, 0, sharpen_writes);
        cmdbuf.pushConstants(*taa_sharpen_pipeline_layout, vk::ShaderStageFlagBits::eCompute,
                             0, sizeof(strength), &strength);
        cmdbuf.dispatch((out_width + 7) / 8, (out_height + 7) / 8, 1);
    }
    taa_next = 1 - taa_next;
}

void TemporalUpscaler::RecordEasu(vk::CommandBuffer cmdbuf, vk::ImageView color, u32 w, u32 h,
                                  u32 iw, u32 ih, u32 ow, u32 oh) {
    UpscaleVk::BarrierMemory2(
        cmdbuf, vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryWrite,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite);
    const auto src = UpscaleVk::DescriptorView(color, vk::ImageLayout::eGeneral, *easu_sampler);
    const auto dst = UpscaleVk::DescriptorView(*output_view, vk::ImageLayout::eGeneral);
    const std::array<vk::WriteDescriptorSet, 2> writes{
        UpscaleVk::ImageWrite(0, vk::DescriptorType::eCombinedImageSampler, &src),
        UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &dst),
    };
    const std::array<u32, 6> params{w, h, iw, ih, ow, oh};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *easu_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *easu_pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*easu_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(params), params.data());
    cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
    UpscaleVk::BarrierMemory2(cmdbuf, vk::PipelineStageFlagBits2::eComputeShader,
                              vk::AccessFlagBits2::eShaderStorageWrite,
                              vk::PipelineStageFlagBits2::eAllCommands,
                              vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
}
void TemporalUpscaler::ExtraSharpen(vk::Image target, bool ldr, u32 w, u32 h) {
    const auto& settings = BbSettings::Get();
    const float extra = std::clamp(settings.sharpness.load(), 0.0f, 2.0f) - 1.0f;
    if (!settings.sharpen || extra <= 0.0f) {
        return;
    }
    const auto device = instance.GetDevice();
    if (extra_sharpen_width != w || extra_sharpen_height != h) {
        // Submitted work may still read the old copy: destroyed once the GPU is past it. (A
        // Finish() here submitted the command buffer Run() goes on recording into.)
        scheduler.DeferOperation([image = std::move(extra_sharpen_image),
                                  view = std::move(extra_sharpen_view)]() mutable {
            view.reset();
            image.Destroy();
        });
        extra_sharpen_image = UpscaleVk::MakeHostImage2D<VideoCore::HostImage>(
            device, instance.GetAllocator(), vk::Format::eR32G32B32A32Sfloat, w, h,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst);
        extra_sharpen_view = UpscaleVk::CreateUniqueView2D(device, vk::Image(extra_sharpen_image),
                                                           vk::Format::eR32G32B32A32Sfloat);
        extra_sharpen_width = w;
        extra_sharpen_height = h;
    }
    vk::ImageView target_view = *output_view;
    if (ldr) {
        if (!ui_storage_view) {
            // The UI image's own format may be sRGB; FSR 3 writes it through a UNORM view too.
            ui_storage_view =
                UpscaleVk::CreateUniqueView2D(device, target, vk::Format::eR8G8B8A8Unorm);
        }
        target_view = *ui_storage_view;
    }
    // bbport: the commands are recorded through the scheduler (a recording thread for FSR 3).
    scheduler.RecordCrumb({.name = "TAA extra sharpen"}, [target, copy = vk::Image(extra_sharpen_image),
                      copy_view = *extra_sharpen_view, target_view, extra, w, h,
                      pipeline = ldr ? *taa_sharpen_ldr_pipeline : *taa_sharpen_pipeline,
                      layout = *taa_sharpen_pipeline_layout](vk::CommandBuffer cmdbuf) {
        constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
        constexpr auto rw = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
        constexpr auto color_aspect = vk::ImageAspectFlagBits::eColor;
        constexpr auto gen = vk::ImageLayout::eGeneral;
        UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen, all, rw, gen,
                                 vk::PipelineStageFlagBits2::eBlit,
                                 vk::AccessFlagBits2::eTransferRead);
        UpscaleVk::BarrierImage2(cmdbuf, copy, color_aspect, vk::ImageLayout::eUndefined, all, rw,
                                 gen, vk::PipelineStageFlagBits2::eBlit,
                                 vk::AccessFlagBits2::eTransferWrite);
        const auto region = UpscaleVk::MakeBlit2D(color_aspect, 0, 0, s32(w), s32(h), 0, 0, s32(w),
                                                  s32(h));
        cmdbuf.blitImage(target, gen, copy, gen, region, vk::Filter::eNearest);
        UpscaleVk::BarrierImage2(cmdbuf, copy, color_aspect, gen, vk::PipelineStageFlagBits2::eBlit,
                                 vk::AccessFlagBits2::eTransferWrite, gen,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderStorageRead);
        UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen,
                                 vk::PipelineStageFlagBits2::eBlit,
                                 vk::AccessFlagBits2::eTransferRead, gen,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderStorageWrite);
        const std::array<vk::DescriptorImageInfo, 2> infos{
            UpscaleVk::DescriptorView(copy_view, gen),
            UpscaleVk::DescriptorView(target_view, gen),
        };
        const std::array<vk::WriteDescriptorSet, 2> writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(extra), &extra);
        cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
        UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderStorageWrite, gen, all, rw);
    });
}

void TemporalUpscaler::OnBlendedSceneDraw() {
    // The mask is opt-in (menu, BB_REACTIVE=1): on Bloodborne's thin mist it trades trails for
    // jitter shimmer, which looked worse. Toggle 1 << 27 switches it off.
    if (snapshot_taken || !scene_color || !Active() || !ReactiveOn()) {
        return;
    }
    snapshot_taken = true;
    auto& color = texture_cache.GetImage(scene_color);
    // With a live preset the scene is in the reduced proxy: the mask and the FSR context
    // must use that size, or each frame would recreate the context (native <-> reduced).
    const bool reduced = ReducedScene(color);
    const u32 ow = color.info.size.width, oh = color.info.size.height;
    // Scaled presets: the scene fills the top-left of its aligned targets (see RunScaled).
    const auto scene = Scaled() ? SceneSize(ow, oh) : std::array<u32, 2>{ow, oh};
    const u32 w = reduced ? scene_targets.Size().width : scene[0];
    const u32 h = reduced ? scene_targets.Size().height : scene[1];
    if (color.info.pixel_format != vk::Format::eR16G16B16A16Sfloat ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eTransferSrc)) {
        return;
    }
    // Scaled presets: the upscale pass (RunScaled) sizes the resources from the game's frame; a
    // mask of another size skips the frame instead of recreating them. In the sewers (scene in
    // the reduced proxy, mist) the two sizes differed: resources made twice a frame, each after
    // waiting for the GPU, and FSR's history reset every frame (no anti-aliasing, -25 % FPS).
    if (Scaled() && resources_ready && (w != width || h != height)) {
        static std::atomic<u32> reported{0};
        if (reported.fetch_add(1) < 3) {
            std::printf("Upscaler: reactive mask %ux%u (reduced %d) differs from the upscale pass's "
                        "%ux%u: mask skipped\n", w, h, int(reduced), width, height);
        }
        return;
    }
    if (!EnsureResources(w, h, Scaled() ? target_width : ow,
                         Scaled() ? target_height : oh, !Scaled())) {
        MarkEnsureResourcesFailed();
        return;
    }
    scheduler.EndRendering();
    vk::Image source = color.GetImage();
    vk::ImageLayout source_layout = vk::ImageLayout::eTransferSrcOptimal;
    if (reduced) {
        VideoCore::ImageViewInfo ci;
        ci.format = color.info.pixel_format;
        source = scene_targets.Read(scene_color, ci, vk::PipelineStageFlagBits2::eTransfer,
                                    vk::AccessFlagBits2::eTransferRead).image;
        source_layout = vk::ImageLayout::eGeneral;
    } else {
        runtime.Transit(&color, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
    }
    const vk::Image opaque = vk::Image(opaque_image);
    const auto region = UpscaleVk::MakeCopy2D(w, h);
    // On the recording thread: direct recording here would move the rest of the scene there.
    scheduler.Record([opaque, source, source_layout, region](vk::CommandBuffer cmdbuf) {
        // The previous frame's mask pass read it: wait for that before overwriting.
        UpscaleVk::BarrierImage2(cmdbuf, opaque, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eTransfer,
                                 vk::AccessFlagBits2::eTransferWrite);
        cmdbuf.copyImage(source, source_layout, opaque, vk::ImageLayout::eGeneral, region);
        UpscaleVk::BarrierImage2(cmdbuf, opaque, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eTransfer,
                                 vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderRead);
    });
    opaque_valid = true;
}

void TemporalUpscaler::OnSceneComposite() {
    if (!opaque_valid || mask_ready || failed || !ReactiveOn()) {
        return;
    }
    auto& color = texture_cache.GetImage(scene_color);
    const bool reduced = ReducedScene(color);
    const auto scene = Scaled() ? SceneSize(color.info.size.width, color.info.size.height)
                                : std::array<u32, 2>{color.info.size.width, color.info.size.height};
    const u32 w = reduced ? scene_targets.Size().width : scene[0];
    const u32 h = reduced ? scene_targets.Size().height : scene[1];
    if (w != width || h != height) {
        return;
    }
    const bool need_reactive_mutable =
        V2Ready::DccBarrierFixEnabled() &&
        color.info.pixel_format != vk::Format::eR16G16B16A16Sfloat;
    if (!reduced &&
        (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage) || need_reactive_mutable)) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage, need_reactive_mutable);
        if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
            return;
        }
    }
    scheduler.EndRendering();
    if (reduced) {
        VideoCore::ImageViewInfo ci;
        ci.format = color.info.pixel_format;
        const auto proxy = scene_targets.Read(scene_color, ci);
        mask_ready = RecordReactive(proxy.view);
        return;
    }
    const auto device = instance.GetDevice();
    const auto color_view = UpscaleVk::CreateRawView2D(device, vk::Image(color.backing->image),
                                                       vk::Format::eR16G16B16A16Sfloat);
    runtime.Transit(&color, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.FlushBarriers();
    mask_ready = RecordReactive(color_view);
    scheduler.DeferOperation([device, color_view] { device.destroyImageView(color_view); });
}

bool TemporalUpscaler::RecordReactive(vk::ImageView color_view) {
    if (!opaque_valid || !ReactiveOn()) {
        return false;
    }
    const vk::Image reactive = vk::Image(reactive_image);
    const vk::ImageView opaque = *opaque_view, mask = *reactive_view;
    const vk::Pipeline pipeline = *reactive_pipeline;
    const vk::PipelineLayout layout = *reactive_pipeline_layout;
    const u32 w = width, h = height;
    // Relative color change times the scale (default 1), zero below the threshold (0.2), at
    // most the maximum (0.9, never fully reactive) — the defaults of AMD's mask generator.
    const auto& settings = BbSettings::Get();
    const std::array<float, 3> params{settings.reactive_scale, settings.reactive_max,
                                      settings.reactive_threshold};
    scheduler.RecordCrumb({.name = "TAA reactive mask"}, [=](vk::CommandBuffer cmdbuf) {
        UpscaleVk::BarrierImage2(cmdbuf, reactive, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined,
                                 vk::PipelineStageFlagBits2::eAllCommands,
                                 vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderWrite);
        const std::array<vk::DescriptorImageInfo, 3> infos{
            UpscaleVk::DescriptorView(opaque, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(color_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(mask, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 3> writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
            UpscaleVk::ImageWrite(2, vk::DescriptorType::eStorageImage, &infos[2]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0,
                                    writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(params), params.data());
        cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
        UpscaleVk::BarrierImage2(cmdbuf, reactive, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eAllCommands,
                                 vk::AccessFlagBits2::eShaderRead);
    });
    return true;
}

bool TemporalUpscaler::SmaaWanted() const {
    return BbSettings::Get().anti_aliasing.load(std::memory_order_relaxed) == BbSettings::AaSmaa &&
           !Active() && camera_motion.Ready();
}

vk::Image TemporalUpscaler::RunSmaa(VideoCore::ImageId color_id, bool proxy) {
    auto& color = texture_cache.GetImage(color_id);
    // Gamma-space RGBA8 (luma edges want it so), sampled through its own UNORM format.
    if (color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eSampled)) {
        return {};
    }
    if (!smaa) {
        smaa = std::make_unique<Smaa>(instance, scheduler);
    }
    scheduler.EndRendering();
    vk::ImageView view;
    vk::ImageLayout layout = vk::ImageLayout::eGeneral;
    u32 width = color.info.size.width, height = color.info.size.height;
    if (proxy) {
        // The scene drawn into its proxy (live resolution): SMAA at the proxy's size.
        VideoCore::ImageViewInfo info;
        info.format = color.info.pixel_format;
        const auto target = scene_targets.Read(color_id, info);
        view = target.view;
        layout = target.layout;
        width = render_width;
        height = render_height;
    } else {
        view = CachedView(color, vk::Format::eR8G8B8A8Unorm, vk::ImageAspectFlagBits::eColor);
        runtime.Transit(&color, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        runtime.FlushBarriers();
    }
    return smaa->Record(view, layout, width, height) ? smaa->Output() : vk::Image{};
}

} // namespace Vulkan
