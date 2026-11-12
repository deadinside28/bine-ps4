// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport: FSR 3.1 in place of inFAMOUS Second Son's own TAA resolve (BB_INF_TAA_FSR=1). The
// game's resolve (pixel shader a6d23116) reads:
//   T0 RG16F  velocity, UV, current - previous (its resolve samples the history at uv - v)
//   T1 R16F   |velocity| (the motion weight the game's prefilter makes)
//   T2 RGBA8  the tonemapped LDR current colour
//   T3 R16F   the previous frame's T1
//   T4 RGBA8  the previous frame's T2
// and writes the LDR colour (the UI draws over it, the display pass scales it to the output).
// The module replaces that draw with FSR 3 (colour + the G-buffer depth + the velocity), writing
// an output-size host image. The game's UI passes are then redirected to it with scaled
// viewports; the display pass samples it at 1:1. Velocity is resolution independent: measured
// the same UV motion at 1280x720 and 960x540 (means 0.0232 and 0.0235 UV), so FSR gets
// motionVectorScale {-render width, -render height} for its previous - current pixels.

#include "upscale/inf_taa_fsr.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>

#include <vk_mem_alloc.h>

#include "bbgpu/shaders/fsr4_decode_comp.h"
#include "bbgpu/shaders/inf_taa_fsr_store_comp.h"
#include "common/assert.h"
#include "ffx_vk_portable.h"
#include "render/bindless.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "textures/texture_cache.h"
#include "upscale/fsr411/fsr411.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

namespace {

constexpr u64 kInfTaaResolveShader = 0xa6d23116ull;

float Halton(u32 index, u32 base) {
    float f = 1.0f, result = 0.0f;
    for (u32 i = index; i > 0; i /= base) {
        f /= float(base);
        result += f * float(i % base);
    }
    return result;
}

/// The screen-space translation from camera matrix `b` to `a`, when `a - b` is one vector times
/// the w-row (the game applies its projection jitter as clip.xy += j * clip.w, so every column of
/// rows 0/1 changes by the same j, times that column's w coefficient). `ok` is false when the
/// columns do not agree on one translation (the camera moved between the two, not just jitter).
std::array<float, 2> ProjectionShift(const std::array<float, 16>& a,
                                     const std::array<float, 16>& b, float width, float height,
                                     bool& ok) {
    const std::array<u32, 4> cx{0, 4, 8, 12};
    const std::array<u32, 4> cy{1, 5, 9, 13};
    const std::array<float, 4> w{b[3], b[7], b[11], b[15]};
    float ww = 0.0f;
    for (float v : w) {
        ww += v * v;
    }
    ok = false;
    if (ww <= 1e-12f) {
        return {};
    }
    const float wnorm = std::sqrt(ww);
    std::array<float, 4> ax{}, ay{};
    u32 count = 0;
    for (u32 c = 0; c < 4; ++c) {
        // Columns whose w coefficient is too small cannot tell the translation from noise.
        if (std::abs(w[c]) <= 1e-3f * wnorm) {
            continue;
        }
        ax[count] = (a[cx[c]] - b[cx[c]]) / w[c];
        ay[count] = (a[cy[c]] - b[cy[c]]) / w[c];
        ++count;
    }
    if (count < 2) {
        return {};
    }
    float ax_min = ax[0], ax_max = ax[0], ay_min = ay[0], ay_max = ay[0];
    for (u32 i = 1; i < count; ++i) {
        ax_min = std::min(ax_min, ax[i]);
        ax_max = std::max(ax_max, ax[i]);
        ay_min = std::min(ay_min, ay[i]);
        ay_max = std::max(ay_max, ay[i]);
    }
    const float x = 0.5f * (ax_min + ax_max);
    const float y = 0.5f * (ay_min + ay_max);
    const float span = std::max(ax_max - ax_min, ay_max - ay_min);
    const float mag = std::max({std::abs(x), std::abs(y), 1e-6f});
    ok = span <= 0.02f * mag + 1e-5f;
    // NDC to render pixels, x right; screen y is down while NDC y is up.
    return {x * width * 0.5f, -y * height * 0.5f};
}

FfxVkPortableImage Describe(const VideoCore::Image& image, vk::ImageUsageFlags usage,
                            vk::ImageAspectFlags aspect, FfxVkPortableResourceState state) {
    FfxVkPortableImage out{};
    out.structSize = sizeof(out);
    out.image = VkImage(image.GetImage());
    out.format = VkFormat(image.info.pixel_format);
    out.extent = {image.info.size.width, image.info.size.height};
    out.mipCount = 1;
    out.arrayLayers = 1;
    out.usage = VkImageUsageFlags(usage);
    out.aspect = VkImageAspectFlags(aspect);
    out.state = state;
    return out;
}

bool ParseSize(const char* text, u32& width, u32& height) {
    if (!text || !text[0]) {
        return false;
    }
    char* end = nullptr;
    const unsigned long w = std::strtoul(text, &end, 10);
    if (!end || (*end != 'x' && *end != 'X')) {
        return false;
    }
    const unsigned long h = std::strtoul(end + 1, &end, 10);
    if (w < 320 || h < 180 || w > 16384 || h > 16384) {
        return false;
    }
    width = u32(w);
    height = u32(h);
    return true;
}

} // namespace

InfTaaFsr::InfTaaFsr(const Instance& instance_, Scheduler& scheduler_,
                     VideoCore::TextureCache& texture_cache_, Runtime& runtime_)
    : instance{instance_}, scheduler{scheduler_}, texture_cache{texture_cache_},
      runtime{runtime_} {
    const char* fsr_env = bb_env("BB_INF_TAA_FSR");
    const std::string fsr_value = fsr_env && fsr_env[0] ? fsr_env : "";
    enabled = !fsr_value.empty() && fsr_value != "0";
    fsr4_requested = fsr_value.starts_with("4");
    const char* kind_env = bb_env("BB_INF_TAA_FSR_KIND");
    const std::string kind = kind_env && kind_env[0] ? kind_env : "";
    if (!kind.empty()) {
        // An explicit provider wins over BB_INF_TAA_FSR: "fsr3" is the FSR 3 baseline, not "off".
        enabled = kind != "0" && kind != "off";
        fsr4_requested = kind.starts_with("fsr4");
    }
    // BB_INF_FSR1 is the other inFAMOUS output path (FSR 1 over the finished frame): when it is
    // chosen, the TAA replacement must not also write the display pass.
    if (bb_env_on("BB_INF_FSR1")) {
        enabled = false;
    }
    // Parsed before the disabled early return: modes 3/4 are viewport-jitter tests that leave the
    // game's own TAA in place (no FSR context needed).
    if (const char* jitter_env = bb_env("BB_INF_TAA_JITTER"); jitter_env && jitter_env[0]) {
        if (std::strcmp(jitter_env, "game") == 0) {
            jitter_mode = 5;
        } else {
            jitter_mode = u32(std::strtoul(jitter_env, nullptr, 0));
            if (jitter_mode > 4 && jitter_mode != 5) {
                jitter_mode = 1;
            }
        }
        if (jitter_mode == 1) {
            std::printf("Inf TAA: camera jitter scene viewport + FSR, Halton(2,3) in render "
                        "pixels\n");
        } else if (jitter_mode == 2) {
            std::printf("Inf TAA: camera jitter FSR only (diagnostic, scene not shifted)\n");
        } else if (jitter_mode == 3 || jitter_mode == 4) {
            std::printf("Inf TAA: camera jitter constant +0.5 px %s (viewport, native TAA)\n",
                        jitter_mode == 3 ? "X" : "Y");
        } else if (jitter_mode == 5) {
            std::printf("Inf TAA: camera jitter from the game's own projection (no port shift, "
                        "FSR gets it)\n");
        }
    }
    if (!enabled) {
        return;
    }
    if (fsr4_requested) {
        // Same selection as BB_FSR411_VARIANT: the INT8 model by default, Lite on request.
        if (kind == "fsr4lite" || kind == "fsr4_lite" || kind == "lite") {
            fsr4_model = "lite";
        } else if (kind == "fsr4navi2" || kind == "fsr4_navi2" || kind == "navi2") {
            fsr4_model = "navi2";
        } else if (kind == "fsr4auto" || kind == "fsr4_auto" || kind == "auto") {
            fsr4_model = "auto";
        } else {
            fsr4_model = "int8";
        }
    }
    fsr4_linear = !bb_env_off("BB_INF_TAA_FSR4_LINEAR");
    fsr4_auto_exposure = bb_env_on("BB_INF_TAA_FSR4_AUTO_EXPOSURE");
    if (!ParseSize(bb_env("BB_INF_TAA_OUTPUT"), output_width, output_height)) {
        std::printf("Inf TAA FSR3: invalid BB_INF_TAA_OUTPUT, using %ux%u\n", output_width,
                    output_height);
    }
    // inFAMOUS's G-buffer depth is reversed-Z (0 = far, near-1): FSR needs the inverted flag.
    // BB_INF_TAA_DEPTH_INVERTED=0 forces the normal convention (only for a comparison run).
    const char* depth_env = bb_env("BB_INF_TAA_DEPTH_INVERTED");
    depth_inverted = depth_env && depth_env[0] ? bb_env_on("BB_INF_TAA_DEPTH_INVERTED") : true;
    no_ui = bb_env_on("BB_INF_TAA_NO_UI");
    trace = bb_env_on("BB_INF_TAA_TRACE");
    if (!CreateContext()) {
        failed = true;
        return;
    }
    if (fsr4_requested && !CreateFsr4()) {
        std::printf("Inf TAA FSR4: unavailable, using FSR 3\n");
        fsr4_requested = false;
    }
}

InfTaaFsr::~InfTaaFsr() {
    if (context || fsr4) {
        scheduler.Finish();
    }
    fsr4.reset();
    fsr4_color_view.reset();
    fsr4_output_view.reset();
    fsr4_color_in.view.reset();
    fsr4_depth_in.view.reset();
    fsr4_motion_in.view.reset();
    fsr4_decode_pipeline.reset();
    fsr4_decode_pipeline_layout.reset();
    fsr4_decode_set_layout.reset();
    fsr4_store_pipeline.reset();
    fsr4_store_pipeline_layout.reset();
    fsr4_store_set_layout.reset();
    if (context) {
        ffxVkPortableUpscaleContextDestroy(context);
        context = nullptr;
    }
}

bool InfTaaFsr::CreateContext() {
    // FSR 3's output writes are storage-image writes without a format; the generic upscaler
    // disables itself on a device without the feature, and so must this one.
    if (!instance.IsStorageImageWriteWithoutFormatEnabled()) {
        std::printf("Inf TAA FSR3: shaderStorageImageWriteWithoutFormat unsupported\n");
        return false;
    }
    FfxVkPortableDeviceInfo device_info{};
    device_info.structSize = sizeof(device_info);
    device_info.instance = instance.GetInstance();
    device_info.physicalDevice = instance.GetPhysicalDevice();
    device_info.device = instance.GetDevice();
    device_info.getDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    device_info.queue = instance.GetGraphicsQueue();
    device_info.queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex();
    device_info.shaderFloat16Enabled =
        instance.IsShaderFloat16Enabled() && !bb_env_on("BB_FSR3_FP32");
    device_info.subgroupSizeControlEnabled =
        instance.IsSubgroupSizeControlEnabled() && !bb_env_on("BB_FSR3_WAVE32");
    device_info.synchronization2Enabled = VK_TRUE;
    device_info.shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE;

    FfxVkPortableUpscaleCreateInfo create_info{};
    create_info.structSize = sizeof(create_info);
    create_info.flags = depth_inverted ? FFX_VK_PORTABLE_CONTEXT_DEPTH_INVERTED : 0;
    // FSR 3 validates maxRenderSize <= maxOutputSize; the render size never exceeds the output
    // size here, and the output can be below 1080p (the game's 1280x720 output patch).
    create_info.maxRenderSize = {output_width, output_height};
    create_info.maxOutputSize = {output_width, output_height};
    if (const u64 issues = ffxVkPortableValidateUpscaleCreateInfo(&create_info)) {
        std::printf("Inf TAA FSR3: invalid create info (issues %#llx)\n",
                    (unsigned long long)issues);
        return false;
    }
    if (ffxVkPortableUpscaleContextCreate(&device_info, &create_info, &context) !=
        FFX_VK_PORTABLE_OK) {
        std::printf("Inf TAA FSR3: context creation failed\n");
        context = nullptr;
        return false;
    }
    CreateOutputImage();
    std::printf("Inf TAA FSR3: on, output %ux%u, depth %s, velocity UV current-previous\n",
                output_width, output_height, depth_inverted ? "inverted" : "normal");
    return true;
}

void InfTaaFsr::CreateOutputImage() {
    const auto allocator = instance.GetAllocator();
    const auto device = instance.GetDevice();
    for (const auto& entry : ui_views) {
        Bindless::ReleaseExternalView(*entry.view);
    }
    ui_views.clear();
    ui_image = VideoCore::HostImage(device, allocator);
    ui_image.Create(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .extent = {output_width, output_height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                 vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    ui_layout = vk::ImageLayout::eUndefined;
}

bool InfTaaFsr::CreateFsr4() {
    if (!instance.IsFsr411Supported()) {
        std::printf("Inf TAA FSR4: the GPU lacks INT8 dot products / mixed float dot products\n");
        return false;
    }
    const char* dir_env = bb_env("BB_FSR411_DIR");
    const std::string dir = dir_env && dir_env[0] ? dir_env : "fsr4_411";
    Fsr411::Features features{
        .fp8_matrices = instance.IsFsr411Fp8Supported(),
        .fp16_matrices = instance.IsFsr411MatrixSupported(),
        .integrated = instance.IsIntegrated(),
        .model = fsr4_model,
    };
    const unsigned available = Fsr411::AvailableModels(dir, features);
    if (available == 0) {
        std::printf("Inf TAA FSR4: no asset sets in %s\n", dir.c_str());
        return false;
    }
    const unsigned wanted =
        fsr4_model == "lite" ? 1u << 4 : fsr4_model == "navi2" ? 1u << 3
        : fsr4_model == "int8" ? 1u << 2 : 0u;
    if (wanted && !(available & wanted)) {
        std::printf("Inf TAA FSR4: model %s is not built in %s (available bits %#x)\n",
                    fsr4_model.c_str(), dir.c_str(), available);
        return false;
    }
    auto model = std::make_unique<Fsr411::Upscaler>(instance.GetPhysicalDevice(),
                                                    instance.GetDevice(), dir, features);
    if (!model->Build(false, output_width, output_height)) {
        std::printf("Inf TAA FSR4: %s\n", model->Error().c_str());
        return false;
    }
    fsr4 = std::move(model);

    const auto device = instance.GetDevice();
    const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
        {.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage,
         .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage,
         .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
    }};
    fsr4_decode_set_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = u32(bindings.size()),
        .pBindings = bindings.data(),
    }));
    fsr4_decode_pipeline_layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*fsr4_decode_set_layout,
    }));
    fsr4_store_set_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = u32(bindings.size()),
        .pBindings = bindings.data(),
    }));
    const vk::PushConstantRange push{.stageFlags = vk::ShaderStageFlagBits::eCompute,
                                     .offset = 0,
                                     .size = sizeof(u32)};
    fsr4_store_pipeline_layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*fsr4_store_set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push,
    }));
    const auto make_pipeline = [&](const auto& code, vk::PipelineLayout layout) {
        const vk::ShaderModule module = CompileSPV(code, device);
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
    fsr4_decode_pipeline = make_pipeline(FSR4_DECODE_COMP, *fsr4_decode_pipeline_layout);
    fsr4_store_pipeline = make_pipeline(INF_TAA_FSR_STORE_COMP, *fsr4_store_pipeline_layout);
    std::printf("Inf TAA FSR4: on, %s, output %ux%u, colour %s, depth %s\n",
                fsr4->Describe().c_str(), output_width, output_height,
                fsr4_linear ? "decoded to linear light" : "as the game stores it",
                depth_inverted ? "reversed-Z as the game (the model has no inversion flag)"
                               : "normal");
    return true;
}

bool InfTaaFsr::CreateFsr4Outputs(u32 width, u32 height) {
    if (fsr4_color && fsr4_output && width == fsr4_width && height == fsr4_height) {
        return true;
    }
    scheduler.Finish();
    fsr4_color_view.reset();
    fsr4_output_view.reset();
    fsr4_color = VideoCore::HostImage{};
    fsr4_output = VideoCore::HostImage{};
    const auto allocator = instance.GetAllocator();
    const auto device = instance.GetDevice();
    fsr4_color = VideoCore::HostImage(device, allocator);
    fsr4_color.Create(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                 vk::ImageUsageFlagBits::eTransferSrc,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    fsr4_output = VideoCore::HostImage(device, allocator);
    fsr4_output.Create(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .extent = {output_width, output_height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                 vk::ImageUsageFlagBits::eTransferSrc,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    fsr4_color_view = Check(device.createImageViewUnique({
        .image = static_cast<vk::Image>(fsr4_color),
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));
    fsr4_output_view = Check(device.createImageViewUnique({
        .image = static_cast<vk::Image>(fsr4_output),
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));
    fsr4_color_layout = vk::ImageLayout::eUndefined;
    fsr4_output_layout = vk::ImageLayout::eUndefined;
    fsr4_width = width;
    fsr4_height = height;
    return true;
}

vk::ImageView InfTaaFsr::GuestView(GuestViewEntry& entry, VideoCore::ImageId id,
                                   const VideoCore::Image& image, vk::Format format,
                                   vk::ImageAspectFlags aspect) {
    if (entry.view && entry.id == id && entry.uid == image.image_uid &&
        entry.format == format && entry.aspect == aspect) {
        return *entry.view;
    }
    // A scene change replaces the game's images; commands of the old ones may still read them.
    scheduler.Finish();
    entry.view.reset();
    const auto device = instance.GetDevice();
    entry.view = Check(device.createImageViewUnique({
        .image = image.GetImage(),
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    }));
    entry.id = id;
    entry.uid = image.image_uid;
    entry.format = format;
    entry.aspect = aspect;
    return *entry.view;
}

bool InfTaaFsr::RecordFsr4(VideoCore::ImageId color_id, VideoCore::ImageId depth_id,
                           VideoCore::ImageId velocity_id, const VideoCore::Image& color,
                           const VideoCore::Image& depth, const VideoCore::Image& velocity,
                           u32 width, u32 height, bool reset, bool auto_exposure,
                           const std::array<float, 2>& jitter) {
    if (!fsr4 || !CreateFsr4Outputs(width, height)) {
        return false;
    }
    const vk::ImageView color_view = GuestView(fsr4_color_in, color_id, color,
                                               color.info.pixel_format,
                                               vk::ImageAspectFlagBits::eColor);
    const vk::ImageView depth_view = GuestView(fsr4_depth_in, depth_id, depth,
                                               depth.info.pixel_format,
                                               vk::ImageAspectFlagBits::eDepth);
    const vk::ImageView motion_view = GuestView(fsr4_motion_in, velocity_id, velocity,
                                                velocity.info.pixel_format,
                                                vk::ImageAspectFlagBits::eColor);
    const vk::ImageView ui_view = ViewFor(vk::Format::eR8G8B8A8Unorm, {});
    if (!color_view || !depth_view || !motion_view || !ui_view) {
        return false;
    }
    const u32 slot = fsr4_slot_next;
    if (fsr4_slot_used[slot]) {
        scheduler.Wait(fsr4_slot_tick[slot]);
    }
    fsr4_slot_next = (slot + 1) % Fsr411::kFramesInFlight;
    TransitionHost(static_cast<vk::Image>(fsr4_color), vk::ImageAspectFlagBits::eColor,
                   fsr4_color_layout, vk::ImageLayout::eGeneral,
                   vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                   vk::PipelineStageFlagBits2::eComputeShader,
                   vk::AccessFlagBits2::eShaderWrite);
    fsr4_color_layout = vk::ImageLayout::eGeneral;
    TransitionHost(static_cast<vk::Image>(fsr4_output), vk::ImageAspectFlagBits::eColor,
                   fsr4_output_layout, vk::ImageLayout::eGeneral,
                   vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                   vk::PipelineStageFlagBits2::eComputeShader,
                   vk::AccessFlagBits2::eShaderWrite);
    fsr4_output_layout = vk::ImageLayout::eGeneral;
    TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor, ui_layout,
                   vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                   vk::PipelineStageFlagBits2::eComputeShader,
                   vk::AccessFlagBits2::eShaderWrite);
    ui_layout = vk::ImageLayout::eGeneral;

    const bool linear = fsr4_linear;
    const auto color16_view = *fsr4_color_view;
    const auto output16_view = *fsr4_output_view;
    const vk::Image color_image = color.GetImage();
    const vk::Image depth_image = depth.GetImage();
    const vk::Image velocity_image = velocity.GetImage();
    const vk::Image output_image = static_cast<vk::Image>(fsr4_output);
    scheduler.Record([this, width, height, reset, auto_exposure, linear, slot, color_view,
                      depth_view, motion_view, ui_view, color16_view, output16_view, color_image,
                      depth_image, velocity_image, output_image, jitter](vk::CommandBuffer cmd) {
        const vk::MemoryBarrier2 between{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                             vk::AccessFlagBits2::eShaderWrite};
        if (linear) {
            const vk::DescriptorImageInfo source{.imageView = color_view,
                                                 .imageLayout = vk::ImageLayout::eGeneral};
            const vk::DescriptorImageInfo target{.imageView = color16_view,
                                                 .imageLayout = vk::ImageLayout::eGeneral};
            const std::array<vk::WriteDescriptorSet, 2> writes{{
                {.dstBinding = 0, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &source},
                {.dstBinding = 1, .descriptorCount = 1,
                 .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &target},
            }};
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_decode_pipeline);
            cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
                                     *fsr4_decode_pipeline_layout, 0, writes);
            cmd.dispatch((width + 7) / 8, (height + 7) / 8, 1);
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &between});
        }
        Fsr411::Frame frame{};
        frame.cmdbuf = cmd;
        frame.color = {color_image, linear ? color16_view : color_view, width, height};
        frame.depth = {depth_image, depth_view, width, height};
        frame.motion = {velocity_image, motion_view, width, height};
        frame.output = {output_image, output16_view, output_width, output_height};
        frame.render_width = width;
        frame.render_height = height;
        frame.jitter[0] = jitter[0];
        frame.jitter[1] = jitter[1];
        // The game's velocity is UV, current - previous; FSR 4 takes render pixels,
        // previous - current (the replay divides by the render size internally).
        frame.motion_scale[0] = -float(width);
        frame.motion_scale[1] = -float(height);
        frame.pre_exposure = 1.0f;
        frame.sharpen = false;
        frame.sharpness = 0.0f;
        frame.reset = reset;
        frame.auto_exposure = auto_exposure;
        frame.ring_slot = slot;
        bool recorded;
        std::string error;
        {
            // Segments of different frames are recorded on different threads by the scheduler:
            // Fsr411::Record writes its constant ring and one-time upload state, one frame at a time.
            const std::scoped_lock lock(fsr4_record_mutex);
            recorded = fsr4->Record(frame);
            if (!recorded) {
                error = fsr4->Error();
            }
        }
        if (!recorded) {
            std::printf("Inf TAA FSR4: %s\n", error.c_str());
            dispatch_failed.store(true, std::memory_order_relaxed);
            return;
        }
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &between});
        const vk::DescriptorImageInfo source{.imageView = output16_view,
                                             .imageLayout = vk::ImageLayout::eGeneral};
        const vk::DescriptorImageInfo target{.imageView = ui_view,
                                             .imageLayout = vk::ImageLayout::eGeneral};
        const std::array<vk::WriteDescriptorSet, 2> writes{{
            {.dstBinding = 0, .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &source},
            {.dstBinding = 1, .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &target},
        }};
        const u32 encode = linear ? 1u : 0u;
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_store_pipeline);
        cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *fsr4_store_pipeline_layout, 0,
                                 writes);
        cmd.pushConstants(*fsr4_store_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                          sizeof(encode), &encode);
        cmd.dispatch((output_width + 7) / 8, (output_height + 7) / 8, 1);
    });
    fsr4_slot_tick[slot] = scheduler.CurrentTick();
    fsr4_slot_used[slot] = true;
    return true;
}

vk::ImageView InfTaaFsr::ViewFor(vk::Format format, vk::ComponentMapping mapping) {
    for (auto& entry : ui_views) {
        if (entry.view && entry.format == format && entry.mapping == mapping) {
            return *entry.view;
        }
    }
    const auto device = instance.GetDevice();
    auto view = Check(device.createImageViewUnique({
        .image = static_cast<vk::Image>(ui_image),
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .components = mapping,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));
    ui_views.push_back({.format = format, .mapping = mapping, .view = std::move(view)});
    return *ui_views.back().view;
}

vk::ImageView InfTaaFsr::DepthView() {
    if (ui_depth_view) {
        return *ui_depth_view;
    }
    const auto device = instance.GetDevice();
    ui_depth_view = Check(device.createImageViewUnique({
        .image = static_cast<vk::Image>(ui_depth),
        .viewType = vk::ImageViewType::e2D,
        .format = ui_depth_format,
        .subresourceRange = {ui_depth_aspect, 0, 1, 0, 1},
    }));
    return *ui_depth_view;
}

void InfTaaFsr::TransitionHost(vk::Image image, vk::ImageAspectFlags aspect,
                               vk::ImageLayout old_layout, vk::ImageLayout new_layout,
                               vk::PipelineStageFlags2 src_stage, vk::AccessFlags2 src_access,
                               vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access) {
    if (old_layout == new_layout) {
        return;
    }
    scheduler.EndRendering();
    const vk::ImageMemoryBarrier2 barrier{
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .image = image,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    scheduler.Record([barrier](vk::CommandBuffer cmd) {
        cmd.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
    });
}

void InfTaaFsr::OnGBuffer(VideoCore::ImageId depth) {
    if (!Enabled()) {
        return;
    }
    if (trace) {
        static bool seen = false;
        if (!seen) {
            seen = true;
            const auto& d = texture_cache.GetImage(depth);
            std::printf("Inf TAA FSR3: G-buffer depth %u %#x %ux%u %s\n", u32(depth.index),
                        u32(d.info.guest_address), d.info.size.width, d.info.size.height,
                        vk::to_string(d.info.pixel_format).c_str());
        }
    }
    // The next frame's G-buffer reuses the TAA output's guest address as one of its MRTs: the
    // previous frame's UI redirect ends before its targets are bound.
    active = false;
    if (depth) {
        const auto& d = texture_cache.GetImage(depth);
        const u64 area = u64(d.info.size.width) * d.info.size.height;
        // The first G-buffer of a frame is the scene; a later, smaller 5-MRT pass is a side pass
        // (a reflection) and must not replace the depth the game's motion vectors were made with
        // (CameraMotion::OnGBufferPass has the same rule).
        if (first_gbuffer || !scene_depth || area >= scene_depth_area) {
            scene_depth = depth;
            scene_depth_address = d.info.guest_address;
            scene_depth_uid = d.image_uid;
            scene_depth_area = area;
        }
        first_gbuffer = false;
    }
}

std::array<float, 2> InfTaaFsr::JitterForPhase(u32 phase) const {
    // Modes 3/4 are constant test shifts for measuring the viewport jitter itself; they do not
    // depend on the frame's phase.
    if (jitter_mode == 3) {
        return {0.5f, 0.0f};
    }
    if (jitter_mode == 4) {
        return {0.0f, 0.5f};
    }
    if (jitter_mode == 5) {
        // The game's own projection jitter is read from its camera constants, not generated here.
        return {};
    }
    // Phase 0 is the first, unjittered frame (and also what a pipeline reset sees).
    if (phase == 0) {
        return {};
    }
    return {Halton(phase, 2) - 0.5f, Halton(phase, 3) - 0.5f};
}

std::array<float, 2> InfTaaFsr::AdvanceGameJitter(u32 frame) {
    if (jitter_mode != 5) {
        return {};
    }
    if (frame == game_advance_frame) {
        return game_jitter;
    }
    game_advance_frame = frame;
    // The game alternates its two phases every frame. Keep the sign in step even when this
    // frame's camera constant buffer is not seen (then the next observation re-learns it).
    if (game_have_phase[1]) {
        game_jitter = {-game_jitter[0], -game_jitter[1]};
    }
    return game_jitter;
}

bool InfTaaFsr::ObserveCameraMatrix(const void* matrix, u32 width, u32 height, u32 frame,
                                    std::array<float, 2>& out) {
    out = game_jitter;
    if (jitter_mode != 5 || !matrix || width == 0 || height == 0) {
        return false;
    }
    std::array<float, 16> m{};
    std::memcpy(m.data(), matrix, sizeof(m));
    // The scene binds the camera in two shapes: the depth prepass's projection-only matrix (the
    // unit forward vector in the w-row, the depth scale in m14, m15 = 0) and the G-buffer's
    // combined view-projection (the same w-row, the camera's world translation in the fourth
    // column). Both carry the jitter in rows 0/1. A per-object matrix of the same size has w-row
    // (0,0,0,1), so the unit forward vector identifies the camera; the translation must not be
    // required, or the projection-only binding is rejected. Accept either shape: m14 is the
    // depth term of the projection-only matrix, m15 the w-depth of the combined one.
    const float forward = std::sqrt(m[3] * m[3] + m[7] * m[7] + m[11] * m[11]);
    if (forward < 0.5f || (std::abs(m[14]) < 0.5f && std::abs(m[15]) < 1.0f)) {
        return false;
    }
    // The depth prepass and the G-buffer of one frame bind the same camera matrix: the first
    // scene draw of the frame fixes its offset, later ones only repeat it.
    if (frame == game_last_frame) {
        return true;
    }
    game_last_frame = frame;
    // Compare the projection part only: the translation column is huge (the camera's world
    // position) and the w-row is the unit forward vector, so they would drown the jitter.
    const auto same = [](const std::array<float, 16>& a, const std::array<float, 16>& b) {
        static constexpr std::array<u32, 9> indices{0, 1, 2, 4, 5, 6, 8, 9, 10};
        float diff = 0.0f, scale = 0.0f;
        for (u32 i : indices) {
            diff = std::max(diff, std::abs(a[i] - b[i]));
            scale = std::max(scale, std::abs(b[i]));
        }
        return diff <= 1e-5f * scale + 1e-6f;
    };
    // The first matrix of the pair: its absolute offset is unknown until the other one is seen.
    if (!game_have_phase[0]) {
        game_phase[0] = m;
        game_have_phase[0] = true;
        game_jitter = {};
        out = game_jitter;
        return true;
    }
    if (!game_have_phase[1]) {
        if (same(m, game_phase[0])) {
            out = game_jitter;
            return true;
        }
        bool ok = false;
        const auto delta = ProjectionShift(game_phase[0], m, float(width), float(height), ok);
        const float magnitude = std::hypot(delta[0], delta[1]);
        // The pair must be the game's two phases: one 0.2..1.0 px screen step, not a moved camera
        // (ProjectionShift rejects the latter when the rows disagree).
        if (ok && magnitude >= 0.2f && magnitude <= 1.2f) {
            game_phase[1] = m;
            game_have_phase[1] = true;
            game_delta = delta; // phase 0 - phase 1, render pixels
            game_jitter = {-0.5f * delta[0], -0.5f * delta[1]}; // this frame is phase 1
            std::printf("Inf TAA game jitter: phases differ by %.4f,%.4f px, current %.4f,%.4f\n",
                        delta[0], delta[1], game_jitter[0], game_jitter[1]);
        } else {
            // Not the two-phase pair yet (a moving camera, a cut): learn from this frame again.
            game_phase[0] = m;
            game_jitter = {};
        }
        out = game_jitter;
        return true;
    }
    if (same(m, game_phase[0])) {
        game_jitter = {0.5f * game_delta[0], 0.5f * game_delta[1]};
    } else if (same(m, game_phase[1])) {
        game_jitter = {-0.5f * game_delta[0], -0.5f * game_delta[1]};
    } else {
        // The camera moved (or the pair is not exact): keep the sign AdvanceGameJitter set for
        // this frame. The base motion is the game's velocity buffer's job, not the jitter's.
    }
    out = game_jitter;
    return true;
}

bool InfTaaFsr::IsTaaResolve(u64 ps_hash) const noexcept {
    return ps_hash == kInfTaaResolveShader;
}

bool InfTaaFsr::OnTaaDraw(
    u64 ps_hash, VideoCore::ImageId output, std::span<const VideoCore::ImageId> images,
    u32 jitter_phase, u32 scene_jitter_copies, const std::array<float, 2>& game_jitter) {
    // Modes 3/4 are measurement runs of the viewport shift with the game's own TAA left in place:
    // no FSR dispatch is recorded, so the dump shows the native resolve, not an upscaler.
    if (jitter_mode >= 3 && jitter_mode != 5) {
        return false;
    }
    if (trace && ps_hash == kInfTaaResolveShader) {
        static int shown = 0;
        if (shown++ < 5) {
            std::printf("Inf TAA FSR3: draw %08x output %u images %zu depth %u enabled %d\n",
                        u32(ps_hash), u32(output.index), images.size(), u32(scene_depth.index),
                        int(Enabled()));
        }
    }
    if (!Enabled() || ps_hash != kInfTaaResolveShader || !output || images.size() < 5 ||
        !scene_depth) {
        return false;
    }
    // A dispatch recorded on a recording thread failed last frame: stop replacing the game's TAA.
    if (dispatch_failed.exchange(false, std::memory_order_relaxed)) {
        failed = true;
        active = false;
        return false;
    }
    // The binding list is every sampled image of the draw in bind order; the TAA's five are the
    // last ones bound (an earlier draw's unreset list can leave the output address in front).
    // More than the five inputs plus that stale output means the list is not this draw's.
    if (images.size() > 6) {
        return false;
    }
    std::array<VideoCore::ImageId, 5> taa{};
    u32 found = 0;
    for (auto it = images.rbegin(); it != images.rend() && found < 5; ++it) {
        if (*it && *it != output) {
            taa[4 - found++] = *it;
        }
    }
    if (found != 5) {
        return false;
    }
    auto* output_image = &texture_cache.GetImage(output);
    const u32 width = output_image->info.size.width;
    const u32 height = output_image->info.size.height;
    if (width < 320 || height < 180 || output_image->info.pixel_format != vk::Format::eR8G8B8A8Unorm) {
        return false;
    }
    auto& velocity = texture_cache.GetImage(taa[0]);
    auto& mask = texture_cache.GetImage(taa[1]);
    auto& color = texture_cache.GetImage(taa[2]);
    auto& history_mask = texture_cache.GetImage(taa[3]);
    auto& history_color = texture_cache.GetImage(taa[4]);
    // The depth was captured at the G-buffer pass: it may have been freed since, and ImageId
    // slots are reused, so match both the allocation and the guest address.
    auto* depth_image = texture_cache.TryGetImage(scene_depth, scene_depth_uid);
    if (!depth_image || depth_image->info.guest_address != scene_depth_address) {
        return false;
    }
    auto& depth = *depth_image;
    if (velocity.info.pixel_format != vk::Format::eR16G16Sfloat ||
        mask.info.pixel_format != vk::Format::eR16Sfloat ||
        color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        history_mask.info.pixel_format != vk::Format::eR16Sfloat ||
        history_color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        color.info.size.width != width || color.info.size.height != height ||
        velocity.info.size.width != width || velocity.info.size.height != height ||
        mask.info.size.width != width || mask.info.size.height != height ||
        depth.info.size.width != width || depth.info.size.height != height) {
        return false;
    }
    if (!logged) {
        logged = true;
        std::printf("Inf TAA FSR3: resolve %08x %ux%u, colour %#x %ux%u, depth %#x %s, "
                    "velocity %#x %s\n",
                    u32(ps_hash), width, height, u32(color.info.guest_address),
                    color.info.size.width, color.info.size.height,
                    u32(depth.info.guest_address), vk::to_string(depth.info.pixel_format).c_str(),
                    u32(velocity.info.guest_address),
                    vk::to_string(velocity.info.pixel_format).c_str());
    }

    ui_color = output;
    ui_color_address = output_image->info.guest_address;
    active = true;
    render_width = width;
    render_height = height;
    // The draw packets of this frame carried this phase from stage A. In mode 1 FSR gets the
    // offset only when scene draws were actually viewport-shifted: with stage A unable to
    // identify the scene (no draw pipe, no matching extent) the scene is not shifted, and a
    // nonzero offset here would be the diagnostic mismatch of mode 2. Mode 2 asks for exactly
    // that mismatch.
    const bool scene_shifted = scene_jitter_copies != 0;
    if (trace && jitter_mode == 1 && !scene_shifted) {
        static std::atomic<u32> shown{0};
        if (shown.fetch_add(1, std::memory_order_relaxed) < 3) {
            std::printf("Inf TAA jitter: no scene draws shifted this frame, FSR offset 0\n");
        }
    }
    // Modes 1/2 are the port's own Halton sequence; mode 5 takes the game's projection offset
    // from its camera constant buffer (already applied by the game, so the scene is not shifted
    // again). Both are render pixels, x right, y down, as FSR's jitterOffset expects.
    const std::array<float, 2> jitter =
        jitter_mode == 5
            ? game_jitter
            : (JitterEnabled() && (jitter_mode == 2 || scene_shifted)
                   ? JitterForPhase(jitter_phase)
                   : std::array<float, 2>{});
    if (trace && jitter_mode == 5) {
        static std::atomic<u32> shown{0};
        const u32 n = shown.fetch_add(1, std::memory_order_relaxed);
        if (n < 4 || n % 60 == 0) {
            std::printf("Inf TAA game jitter: FSR offset %.4f,%.4f (phase %u)\n", jitter[0],
                        jitter[1], jitter_phase);
        }
    }

    const auto now = std::chrono::steady_clock::now();
    float frame_ms = std::chrono::duration<float, std::milli>(now - last_time).count();
    if (last_time.time_since_epoch().count() == 0 || frame_ms <= 0.0f || frame_ms > 200.0f) {
        frame_ms = 16.6f;
    }
    last_time = now;
    // The game's history images identify the scene: a cut or a load replaces them, and FSR must
    // not reproject across the old history.
    const VAddr mask_address = history_mask.info.guest_address;
    const VAddr color_address = history_color.info.guest_address;
    const bool history_changed =
        last_history_mask &&
        (last_history_mask != taa[3] || last_history_color != taa[4] ||
         last_history_mask_address != mask_address || last_history_color_address != color_address);
    const bool reset = !history_valid || width != last_width || height != last_height ||
                       history_changed;
    last_width = width;
    last_height = height;
    last_history_mask = taa[3];
    last_history_color = taa[4];
    last_history_mask_address = mask_address;
    last_history_color_address = color_address;
    history_valid = true;

    scheduler.EndRendering();
    runtime.Transit(&color, vk::ImageLayout::eGeneral,
                    vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&depth, vk::ImageLayout::eGeneral,
                    vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&velocity, vk::ImageLayout::eGeneral,
                    vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.FlushBarriers();
    if (fsr4_requested) {
        if (RecordFsr4(taa[2], scene_depth, taa[0], color, depth, velocity, width, height, reset,
                       fsr4_auto_exposure, jitter)) {
            TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor,
                           ui_layout, vk::ImageLayout::eColorAttachmentOptimal,
                           vk::PipelineStageFlagBits2::eComputeShader,
                           vk::AccessFlagBits2::eShaderWrite,
                           vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                           vk::AccessFlagBits2::eColorAttachmentWrite |
                               vk::AccessFlagBits2::eColorAttachmentRead);
            ui_layout = vk::ImageLayout::eColorAttachmentOptimal;
            if (dispatch_failed.exchange(false, std::memory_order_relaxed)) {
                failed = true;
                active = false;
                return false;
            }
            return true;
        }
        // Missing assets/pipelines: the game's own resolve is better than an empty target.
        std::printf("Inf TAA FSR4: could not record, falling back to FSR 3\n");
        fsr4_requested = false;
        // Earlier frames may still have its Record() closures queued on recording threads.
        scheduler.Finish();
        fsr4.reset();
    }
    TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor, ui_layout,
                   vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                   vk::PipelineStageFlagBits2::eComputeShader,
                   vk::AccessFlagBits2::eShaderWrite);
    ui_layout = vk::ImageLayout::eGeneral;

    FfxVkPortableUpscaleDispatchInfo info{};
    info.structSize = sizeof(info);
    info.color = Describe(color, color.usage_flags | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor,
                          FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.depth = Describe(depth, depth.usage_flags | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eDepth,
                          FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.motionVectors = Describe(velocity, velocity.usage_flags | vk::ImageUsageFlagBits::eSampled,
                                  vk::ImageAspectFlagBits::eColor,
                                  FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.output = FfxVkPortableImage{
        .structSize = sizeof(FfxVkPortableImage),
        .image = VkImage(static_cast<vk::Image>(ui_image)),
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {output_width, output_height},
        .mipCount = 1,
        .arrayLayers = 1,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .state = FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS,
    };
    info.exposure.structSize = sizeof(info.exposure);
    info.reactiveMask.structSize = sizeof(info.reactiveMask);
    info.transparencyAndCompositionMask.structSize = sizeof(info.transparencyAndCompositionMask);
    // Render pixels, x right, y down: the same offset the camera projection was shifted by.
    info.jitterOffset = {jitter[0], jitter[1]};
    // The game's velocity is UV, current - previous: FSR takes previous - current render pixels.
    info.motionVectorScale = {-float(width), -float(height)};
    info.renderSize = {width, height};
    info.outputSize = {output_width, output_height};
    info.frameTimeMilliseconds = frame_ms;
    info.preExposure = 1.0f;
    info.cameraNear = 0.1f;
    info.cameraFar = 3000.0f;
    info.cameraVerticalFovRadians = 1.0f;
    info.viewSpaceToMeters = 1.0f;
    info.sharpness = 0.0f;
    info.enableSharpening = VK_FALSE;
    info.reset = reset ? VK_TRUE : VK_FALSE;
    info.frameId = frame_id++;

    FfxVkPortableUpscaleCreateInfo create_info{};
    create_info.structSize = sizeof(create_info);
    create_info.flags = depth_inverted ? FFX_VK_PORTABLE_CONTEXT_DEPTH_INVERTED : 0;
    // The dispatch is validated against the same limits as the context: render <= output.
    create_info.maxRenderSize = {output_width, output_height};
    create_info.maxOutputSize = {output_width, output_height};
    auto checked = info;
    checked.commandBuffer = reinterpret_cast<VkCommandBuffer>(uintptr_t{1});
    if (const u64 issues =
            ffxVkPortableValidateUpscaleDispatchInfo(&create_info, &checked)) {
        std::printf("Inf TAA FSR3: invalid dispatch (issues %#llx)\n",
                    (unsigned long long)issues);
        failed = true;
        active = false;
        return false;
    }

    scheduler.Record([this, ctx = context, info](vk::CommandBuffer cmd) mutable {
        info.commandBuffer = cmd;
        if (ffxVkPortableUpscaleContextRecordDispatch(ctx, &info) != FFX_VK_PORTABLE_OK) {
            std::printf("Inf TAA FSR3: dispatch failed\n");
            dispatch_failed.store(true, std::memory_order_relaxed);
        }
    });
    TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor,
                   vk::ImageLayout::eGeneral, vk::ImageLayout::eColorAttachmentOptimal,
                   vk::PipelineStageFlagBits2::eComputeShader,
                   vk::AccessFlagBits2::eShaderWrite,
                   vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                   vk::AccessFlagBits2::eColorAttachmentWrite |
                       vk::AccessFlagBits2::eColorAttachmentRead);
    ui_layout = vk::ImageLayout::eColorAttachmentOptimal;
    if (dispatch_failed.exchange(false, std::memory_order_relaxed)) {
        failed = true;
        active = false;
        return false;
    }
    return true;
}

bool InfTaaFsr::RedirectColor(VideoCore::ImageId image, const VideoCore::ImageViewInfo& view,
                              TemporalUpscaler::Target& target) {
    if (!Enabled() || !active || no_ui || image != ui_color) {
        return false;
    }
    // A draw that also samples this colour would read and write the same host image: leave it on
    // the game's render-size target instead (the game has no such UI pass; a menu/blur might).
    if (texture_cache.GetImage(image).BindingState().is_bound) {
        return false;
    }
    // A pass may have sampled the FSR output (a UI blur or the display pass); bring it back to
    // the attachment layout for the next UI pass instead of silently drawing into the game's
    // render-size target.
    if (ui_layout != vk::ImageLayout::eColorAttachmentOptimal) {
        TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor, ui_layout,
                       vk::ImageLayout::eColorAttachmentOptimal,
                       vk::PipelineStageFlagBits2::eAllCommands,
                       vk::AccessFlagBits2::eMemoryRead,
                       vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                       vk::AccessFlagBits2::eColorAttachmentWrite |
                           vk::AccessFlagBits2::eColorAttachmentRead);
        ui_layout = vk::ImageLayout::eColorAttachmentOptimal;
    }
    // The FSR input is the game's prefilter colour, stored in the guest's channel order (its view
    // for the game's resolve has a BGR mapping); FSR writes that order through. The UI views are
    // identity, so without the swap the UI reads the scene's B/R exchanged and blends a yellow
    // frame. Compose the guest view's mapping with the R/B swap the FSR output needs.
    vk::ComponentMapping mapping = view.mapping;
    std::swap(mapping.r, mapping.b);
    if (trace) {
        static bool printed = false;
        if (!printed) {
            printed = true;
            std::printf("Inf TAA FSR3: UI colour view %s mapping %u,%u,%u,%u (guest %u,%u,%u,%u)\n",
                        vk::to_string(view.format).c_str(), u32(mapping.r), u32(mapping.g),
                        u32(mapping.b), u32(mapping.a), u32(view.mapping.r), u32(view.mapping.g),
                        u32(view.mapping.b), u32(view.mapping.a));
        }
    }
    const vk::ImageView view_handle = ViewFor(view.format, mapping);
    if (!view_handle) {
        return false;
    }
    target = {view_handle, ui_layout, output_width, output_height, true};
    return true;
}

bool InfTaaFsr::RedirectDepth(VideoCore::ImageId image, TemporalUpscaler::Target& target) {
    if (!Enabled() || !active || no_ui || !image) {
        return false;
    }
    auto& depth = texture_cache.GetImage(image);
    if (depth.info.size.width != render_width || depth.info.size.height != render_height ||
        depth.info.pixel_format != vk::Format::eD32SfloatS8Uint) {
        return false;
    }
    if (!ui_depth || ui_depth_format != depth.info.pixel_format) {
        // A format change replaces an image earlier recorded commands may read: it is released
        // once the GPU is past them (no submission here: this may run on a pass worker).
        if (ui_depth) {
            auto old = std::make_shared<std::pair<VideoCore::HostImage, vk::UniqueImageView>>(
                std::move(ui_depth), std::move(ui_depth_view));
            scheduler.DeferOperation([old = std::move(old)] {});
        }
        ui_depth_view.reset();
        const auto allocator = instance.GetAllocator();
        const auto device = instance.GetDevice();
        ui_depth = VideoCore::HostImage(device, allocator);
        ui_depth.Create(vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = depth.info.pixel_format,
            .extent = {output_width, output_height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment |
                     vk::ImageUsageFlagBits::eTransferDst,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
        ui_depth_layout = vk::ImageLayout::eUndefined;
        ui_depth_format = depth.info.pixel_format;
        ui_depth_aspect = depth.info.props.has_stencil
                              ? vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil
                              : vk::ImageAspectFlagBits::eDepth;
        ui_depth_cleared = false;
    }
    const vk::ImageView view_handle = DepthView();
    if (!view_handle) {
        return false;
    }
    const auto depth_image = static_cast<vk::Image>(ui_depth);
    if (!ui_depth_cleared) {
        // The game's UI depth pass usually clears; if it loads instead, defined far/stencil-0
        // beats reading the freshly allocated image.
        const vk::ClearDepthStencilValue clear{depth_inverted ? 0.0f : 1.0f, 0};
        const vk::ImageSubresourceRange range{ui_depth_aspect, 0, 1, 0, 1};
        TransitionHost(depth_image, ui_depth_aspect, ui_depth_layout,
                       vk::ImageLayout::eTransferDstOptimal,
                       vk::PipelineStageFlagBits2::eAllCommands,
                       vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                       vk::PipelineStageFlagBits2::eTransfer,
                       vk::AccessFlagBits2::eTransferWrite);
        ui_depth_layout = vk::ImageLayout::eTransferDstOptimal;
        scheduler.Record([depth_image, range, clear](vk::CommandBuffer cmd) {
            cmd.clearDepthStencilImage(depth_image, vk::ImageLayout::eTransferDstOptimal, clear,
                                       range);
        });
        ui_depth_cleared = true;
    }
    TransitionHost(depth_image, ui_depth_aspect, ui_depth_layout,
                   vk::ImageLayout::eDepthStencilAttachmentOptimal,
                   vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                   vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                       vk::PipelineStageFlagBits2::eLateFragmentTests,
                   vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                       vk::AccessFlagBits2::eDepthStencilAttachmentRead);
    ui_depth_layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    target = {view_handle, ui_depth_layout, output_width, output_height, true};
    return true;
}

bool InfTaaFsr::RedirectSampled(VideoCore::ImageId image, const VideoCore::ImageViewInfo& info,
                                vk::ImageView& view, vk::ImageLayout& layout) {
    if (!Enabled() || !active || image != ui_color) {
        return false;
    }
    if (trace) {
        static bool printed = false;
        if (!printed) {
            printed = true;
            std::printf("Inf TAA FSR3: display sample view %s mapping %u,%u,%u,%u\n",
                        vk::to_string(info.format).c_str(), u32(info.mapping.r),
                        u32(info.mapping.g), u32(info.mapping.b), u32(info.mapping.a));
        }
    }
    const vk::ImageView view_handle = ViewFor(info.format, info.mapping);
    if (!view_handle) {
        return false;
    }
    TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor, ui_layout,
                   vk::ImageLayout::eShaderReadOnlyOptimal,
                   vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                   vk::AccessFlagBits2::eColorAttachmentWrite |
                       vk::AccessFlagBits2::eColorAttachmentRead,
                   vk::PipelineStageFlagBits2::eAllCommands,
                   vk::AccessFlagBits2::eShaderRead);
    ui_layout = vk::ImageLayout::eShaderReadOnlyOptimal;
    view = view_handle;
    layout = ui_layout;
    return true;
}

bool InfTaaFsr::IsUiColorAddress(VAddr address) const {
    return Enabled() && active && ui_color_address == address;
}

void InfTaaFsr::OnDisplayPassDrawn() {
    first_gbuffer = true;
    if (!active) {
        return;
    }
    static const char* trigger = bb_env("BB_INF_TAA_DUMP");
    static int dump_index = 0;
    if (Enabled() && trigger && std::remove(trigger) == 0) {
        TransitionHost(static_cast<vk::Image>(ui_image), vk::ImageAspectFlagBits::eColor, ui_layout,
                       vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                       vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                       vk::PipelineStageFlagBits2::eTransfer,
                       vk::AccessFlagBits2::eTransferRead);
        ui_layout = vk::ImageLayout::eGeneral;
        scheduler.Record([this](vk::CommandBuffer cmd) {
            DumpPresented(instance, scheduler, cmd, static_cast<vk::Image>(ui_image), output_width,
                          output_height, vk::Format::eR8G8B8A8Unorm, dump_index++, "fsrout");
        });
    }
    active = false;
}

} // namespace Vulkan
