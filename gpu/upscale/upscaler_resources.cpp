// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport: the temporal upscaler's images, buffers and compute pipelines (created as the output
// and scene sizes need them). Split out of vk_temporal_upscaler.cpp (2026-10-26).

#include "upscale/vk_temporal_upscaler.h"
#include "shim/bb_env.h"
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
#include "bbgpu/shaders/fsr4_encode_to_ui_comp.h"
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

void TemporalUpscaler::MarkEnsureResourcesFailed() {
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    if (!taa_resize_fix || applied_upscaler == BbSettings::Get().upscaler) {
        failed = true;
    }
}

bool TemporalUpscaler::EnsureResources(u32 w, u32 h, u32 ow, u32 oh, bool hdr) {
    fsr4_waiting = BbSettings::IsFsr4(BbSettings::Get().upscaler) && !fsr4_failed &&
                   !fsr4->Prepare(applied_preset, ow, oh);
    // DLSS, like FSR 4, has its own context: no portable FSR 3 context is made.
    const bool use_fsr4 = UseFsr4() || UseDlss();
    const bool use_taa = BbSettings::Get().upscaler == BbSettings::UpscalerTaa;
    const bool use_spatial = BbSettings::IsSpatial(BbSettings::Get().upscaler);
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    if (use_taa && (w != ow || h != oh)) {
        if (!taa_resize_fix || applied_upscaler == BbSettings::Get().upscaler) {
            std::printf("TAA: remove BB_RENDER_RES to use native-resolution TAA\n");
        }
        return false;
    }
    if (resources_ready && w == width && h == height && ow == out_width && oh == out_height &&
        hdr == context_hdr && use_fsr4 == resources_fsr4 && use_taa == resources_taa &&
        use_spatial == resources_spatial) {
        return true;
    }
    const auto device = instance.GetDevice();
    // FSR 4 owns no portable FSR 3 context, but its images can still be in flight.
    scheduler.Finish();
    resources_ready = false;
    if (context) {
        ffxVkPortableUpscaleContextDestroy(context);
        context = nullptr;
    }
    width = w;
    height = h;
    out_width = ow;
    out_height = oh;
    context_hdr = hdr;

    FfxVkPortableDeviceInfo device_info{};
    device_info.structSize = sizeof(device_info);
    device_info.instance = instance.GetInstance();
    device_info.physicalDevice = instance.GetPhysicalDevice();
    device_info.device = device;
    device_info.getDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    device_info.queue = instance.GetGraphicsQueue();
    device_info.queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex();
    // BB_FSR3_FP32=1 / BB_FSR3_WAVE32=1: FSR 3.1 without its FP16 / wave64 shader variants.
    // On a ROG Ally (gfx1103, SteamOS Mesa) about 15 % of its output was NaN or ±65504 while
    // FSR 4 from the same inputs was fine (#85): these pick the variants to compare.
    device_info.shaderFloat16Enabled =
        instance.IsShaderFloat16Enabled() && !bb_env_on("BB_FSR3_FP32");
    device_info.subgroupSizeControlEnabled =
        instance.IsSubgroupSizeControlEnabled() && !bb_env_on("BB_FSR3_WAVE32");
    device_info.synchronization2Enabled = VK_TRUE;
    device_info.shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE;

    FfxVkPortableUpscaleCreateInfo create_info{};
    create_info.structSize = sizeof(create_info);
    // Native AA runs on the HDR scene color; scaled presets on the game's tonemapped frame.
    create_info.flags = hdr ? FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT |
                                  FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE
                            : 0;
    create_info.maxRenderSize = {w, h};
    create_info.maxOutputSize = {ow, oh};
    // FSR 4 has its own model context (vk_fsr4); the images below are shared.
    if (!use_fsr4 && !use_taa && !use_spatial) {
        if (const u64 issues = ffxVkPortableValidateUpscaleCreateInfo(&create_info)) {
            PrintIssues("create info", issues);
            return false;
        }
        if (ffxVkPortableUpscaleContextCreate(&device_info, &create_info, &context) !=
            FFX_VK_PORTABLE_OK) {
            std::printf("Upscaler: FSR 3 context creation failed\n");
            context = nullptr;
            return false;
        }
    }

    const auto allocator = instance.GetAllocator();
    motion_view.reset();
    output_view.reset();
    const auto make_image = [&](VideoCore::HostImage& image, vk::UniqueImageView& view,
                                vk::Format format, vk::ImageUsageFlags usage, u32 iw = 0,
                                u32 ih = 0,
                                vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor,
                                vk::ImageCreateFlags flags = {}) {
        view.reset();
        image = UpscaleVk::MakeHostImage2D<VideoCore::HostImage>(
            device, allocator, format, iw ? iw : w, ih ? ih : h, usage, flags);
        view = UpscaleVk::CreateUniqueView2D(device, vk::Image(image), format, aspect);
    };
    make_image(motion_image, motion_view, vk::Format::eR16G16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    make_image(output_image, output_view, vk::Format::eR16G16B16A16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                   vk::ImageUsageFlagBits::eTransferSrc,
               ow, oh);
    make_image(opaque_image, opaque_view, vk::Format::eR16G16B16A16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst |
                   vk::ImageUsageFlagBits::eTransferSrc);
    make_image(reactive_image, reactive_view, vk::Format::eR8Unorm,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    fsr4_linear_view.reset();
    fsr4_linear_image = VideoCore::HostImage{};
    if (use_fsr4) {
        make_image(fsr4_linear_image, fsr4_linear_view, vk::Format::eR16G16B16A16Sfloat,
                   vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    }
    for (u32 i = 0; i < taa_history.size(); ++i) {
        taa_history_views[i].reset();
        taa_history[i] = VideoCore::HostImage{};
        if (use_taa) {
            make_image(taa_history[i], taa_history_views[i], vk::Format::eR32G32B32A32Sfloat,
                       vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                           vk::ImageUsageFlagBits::eTransferSrc,
                       ow, oh);
        }
    }
    taa_next = 0;
    CreatePipelines();
    opaque_valid = false;
    NoteReset(5);
    resources_ready = true;
    resources_fsr4 = use_fsr4;
    resources_spatial = use_spatial;
    resources_taa = use_taa;
    if (use_taa) {
        std::printf("TAA: context %ux%u -> %ux%u (%s), no FSR model\n", w, h, ow, oh,
                    hdr ? "HDR scene color" : "tonemapped frame");
        return true;
    }
    if (use_fsr4) {
        std::printf("Upscaler: FSR 4 inputs %ux%u -> %ux%u\n", w, h, ow, oh);
        return true;
    }
    if (use_spatial) {
        std::printf("Upscaler: FSR 1 %ux%u -> %ux%u (spatial, the finished frame)\n", w, h, ow, oh);
        return true;
    }
    FfxVkPortableMemoryUsage usage{};
    usage.structSize = sizeof(usage);
    ffxVkPortableUpscaleContextGetMemoryUsage(context, &usage);
    std::printf("Upscaler: FSR 3 context %ux%u -> %ux%u (%s), %.1f MB\n", w, h, ow, oh,
                hdr ? "HDR scene color" : "tonemapped frame", usage.totalUsageInBytes / 1e6);
    return true;
}

void TemporalUpscaler::CreatePipelines() {
    if (merge_pipeline) {
        return;
    }
    const auto device = instance.GetDevice();
    const auto init_stage = [&](std::span<const vk::DescriptorSetLayoutBinding> bindings,
                                u32 push_size, vk::UniqueDescriptorSetLayout& desc,
                                vk::UniquePipelineLayout& pipe_layout) {
        desc = UpscaleVk::CreatePushComputeSetLayout(device, bindings);
        pipe_layout = UpscaleVk::CreateComputePushLayout(device, *desc, push_size);
    };
    const auto storage_layout = [&](u32 count, vk::UniqueDescriptorSetLayout& layout,
                                    vk::UniquePipelineLayout& pipeline_layout, u32 push_size) {
        std::array<vk::DescriptorSetLayoutBinding, 3> bindings{};
        for (u32 i = 0; i < count; ++i) {
            bindings[i] = UpscaleVk::ComputeBinding(i, vk::DescriptorType::eStorageImage);
        }
        init_stage(std::span(bindings.data(), count), push_size, layout, pipeline_layout);
    };
    const auto compute = [&](std::span<const u32> code, vk::PipelineLayout layout) {
        return UpscaleVk::CreateComputePipelineFromWords(device, layout, code);
    };
    {
        // Merge: three storage images, then the motion and object motion images (debug).
        std::array<vk::DescriptorSetLayoutBinding, 5> bindings{};
        for (u32 i = 0; i < bindings.size(); ++i) {
            const auto kind = i < 3 ? vk::DescriptorType::eStorageImage
                                    : vk::DescriptorType::eSampledImage;
            bindings[i] = UpscaleVk::ComputeBinding(i, kind);
        }
        init_stage(bindings, sizeof(u32), merge_desc_layout, merge_pipeline_layout);
    }
    merge_pipeline = compute(UPSCALE_MERGE_COMP, *merge_pipeline_layout);
    storage_layout(3, reactive_desc_layout, reactive_pipeline_layout, 3 * sizeof(float));
    reactive_pipeline = compute(UPSCALE_REACTIVE_COMP, *reactive_pipeline_layout);
    storage_layout(2, taa_sharpen_desc_layout, taa_sharpen_pipeline_layout, sizeof(float));
    taa_sharpen_pipeline = compute(TAA_SHARPEN_COMP, *taa_sharpen_pipeline_layout);
    taa_sharpen_ldr_pipeline = compute(TAA_SHARPEN_LDR_COMP, *taa_sharpen_pipeline_layout);
    fsr4_encode_to_ui_pipeline = compute(FSR4_ENCODE_TO_UI_COMP, *taa_sharpen_pipeline_layout);
    storage_layout(1, fsr4_encode_desc_layout, fsr4_encode_pipeline_layout, sizeof(u32));
    fsr4_encode_pipeline = compute(FSR4_ENCODE_COMP, *fsr4_encode_pipeline_layout);
    {
        const std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eSampledImage),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, sizeof(u32), fsr4_decode_desc_layout, fsr4_decode_pipeline_layout);
        fsr4_decode_pipeline = compute(FSR4_DECODE_COMP, *fsr4_decode_pipeline_layout);
    }
    {
        const std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(2, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, 5 * sizeof(float), fsr4_reactive_desc_layout,
                   fsr4_reactive_pipeline_layout);
        fsr4_linear_sampler =
            UpscaleVk::CreateClampSampler(device, vk::Filter::eLinear,
                                          vk::SamplerAddressMode::eClampToEdge, 0.0f);
        fsr4_reactive_pipeline = compute(FSR4_REACTIVE_COMP, *fsr4_reactive_pipeline_layout);
    }
    {
        std::array<vk::DescriptorSetLayoutBinding, 7> bindings{};
        for (u32 i = 0; i < bindings.size(); ++i) {
            const auto kind = i < 4 ? vk::DescriptorType::eCombinedImageSampler
                                    : vk::DescriptorType::eStorageImage;
            bindings[i] = UpscaleVk::ComputeBinding(i, kind);
        }
        init_stage(bindings, 64, taa_desc_layout, taa_pipeline_layout);
        taa_sampler = UpscaleVk::CreateClampSampler(device, vk::Filter::eNearest,
                                                    vk::SamplerAddressMode::eClampToEdge, 0.0f);
        taa_pipeline = compute(TAA_COMP, *taa_pipeline_layout);
    }
    if (!easu_pipeline) {
        const std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, 6 * sizeof(u32), easu_desc_layout, easu_pipeline_layout);
        easu_sampler = UpscaleVk::CreateClampSampler(device, vk::Filter::eLinear,
                                                     vk::SamplerAddressMode::eClampToEdge, 0.0f);
        easu_pipeline = compute(FSR1_EASU_COMP, *easu_pipeline_layout);
    }
}

} // namespace Vulkan
