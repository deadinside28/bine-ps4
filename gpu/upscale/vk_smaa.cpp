// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "upscale/vk_smaa.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <span>

#include <vk_mem_alloc.h>

#include "bbgpu/shaders/smaa_blend_comp.h"
#include "bbgpu/shaders/smaa_edges_comp.h"
#include "bbgpu/shaders/smaa_weights_comp.h"
#include "render/scheduler.h"
#include "third_party/smaa/AreaTex.h"
#include "third_party/smaa/SearchTex.h"
#include "upscale/upscale_vk_helpers.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

Smaa::Smaa(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const auto device = instance.GetDevice();
    linear_sampler =
        UpscaleVk::CreateClampSampler(device, vk::Filter::eLinear,
                                      vk::SamplerAddressMode::eClampToEdge, 0.0f);
    point_sampler =
        UpscaleVk::CreateClampSampler(device, vk::Filter::eNearest,
                                      vk::SamplerAddressMode::eClampToEdge, 0.0f);
    // 0: the pass's input, 1: its output, 2: the area texture or the weights, 3: the search
    // texture (point sampled, as SMAA wants).
    const std::array<vk::DescriptorSetLayoutBinding, 4> bindings = {{
        UpscaleVk::ComputeBinding(0, vk::DescriptorType::eCombinedImageSampler, &*linear_sampler),
        UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        UpscaleVk::ComputeBinding(2, vk::DescriptorType::eCombinedImageSampler, &*linear_sampler),
        UpscaleVk::ComputeBinding(3, vk::DescriptorType::eCombinedImageSampler, &*point_sampler),
    }};
    desc_layout = UpscaleVk::CreatePushComputeSetLayout(device, bindings);
    pipeline_layout =
        UpscaleVk::CreateComputePushLayout(device, *desc_layout, sizeof(std::array<float, 4>));
    edges_pipeline =
        UpscaleVk::CreateComputePipelineFromWords(device, *pipeline_layout, SMAA_EDGES_COMP);
    weights_pipeline =
        UpscaleVk::CreateComputePipelineFromWords(device, *pipeline_layout, SMAA_WEIGHTS_COMP);
    blend_pipeline =
        UpscaleVk::CreateComputePipelineFromWords(device, *pipeline_layout, SMAA_BLEND_COMP);
}

Smaa::~Smaa() = default;

bool Smaa::EnsureImages(u32 width, u32 height) {
    if (output_image && width == image_width && height == image_height) {
        return true;
    }
    // Submitted passes may still use the old images: they go once the GPU is past them.
    scheduler.DeferOperation([edges = std::move(edges_image), weights = std::move(weights_image),
                              output = std::move(output_image), ev = std::move(edges_view),
                              wv = std::move(weights_view),
                              ov = std::move(output_view)]() mutable {});
    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    const auto make_target = [&](VideoCore::HostImage& image, vk::UniqueImageView& view,
                                 vk::ImageUsageFlags extra) {
        constexpr auto base =
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled;
        image = UpscaleVk::MakeHostImage2D<VideoCore::HostImage>(
            device, allocator, vk::Format::eR8G8B8A8Unorm, width, height, base | extra);
        view = UpscaleVk::CreateUniqueView2D(device, vk::Image(image),
                                             vk::Format::eR8G8B8A8Unorm);
    };
    make_target(edges_image, edges_view, {});
    make_target(weights_image, weights_view, {});
    make_target(output_image, output_view, vk::ImageUsageFlagBits::eTransferSrc);
    image_width = width;
    image_height = height;
    return bool(output_image);
}

void Smaa::UploadLookupTextures() {
    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    const auto make_lut = [&](VideoCore::HostImage& image, vk::UniqueImageView& view,
                              vk::Format format, u32 width, u32 height) {
        constexpr auto lut_usage =
            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
        image = UpscaleVk::MakeHostImage2D<VideoCore::HostImage>(device, allocator, format, width,
                                                                 height, lut_usage);
        view = UpscaleVk::CreateUniqueView2D(device, vk::Image(image), format);
    };
    make_lut(area_image, area_view, vk::Format::eR8G8Unorm, AREATEX_WIDTH, AREATEX_HEIGHT);
    make_lut(search_image, search_view, vk::Format::eR8Unorm, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT);

    // Both in one host buffer: the area texture, then the search texture.
    constexpr VkDeviceSize area_bytes = sizeof(areaTexBytes);
    constexpr VkDeviceSize total = area_bytes + sizeof(searchTexBytes);
    auto staging = UpscaleVk::AllocBuffer(
        allocator, total, vk::BufferUsageFlagBits::eTransferSrc,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (!staging) {
        return;
    }
    std::memcpy(staging.info.pMappedData, areaTexBytes, area_bytes);
    std::memcpy(static_cast<u8*>(staging.info.pMappedData) + area_bytes, searchTexBytes,
                sizeof(searchTexBytes));
    vmaFlushAllocation(allocator, staging.allocation, 0, VK_WHOLE_SIZE);
    scheduler.RecordCrumb({.name = "SMAA lookup textures"},
                          [buffer = staging.handle, area = vk::Image(area_image),
                           search = vk::Image(search_image)](vk::CommandBuffer cmdbuf) {
        constexpr auto none = vk::PipelineStageFlagBits2::eNone;
        constexpr auto copy_stage = vk::PipelineStageFlagBits2::eCopy;
        constexpr auto copy_write = vk::AccessFlagBits2::eTransferWrite;
        for (const vk::Image image : {area, search}) {
            UpscaleVk::BarrierImage2(cmdbuf, image, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eUndefined, none, {},
                                     vk::ImageLayout::eTransferDstOptimal, copy_stage, copy_write);
        }
        auto copy_desc = [](vk::DeviceSize offset, u32 w, u32 h) {
            vk::BufferImageCopy cp{};
            cp.bufferOffset = offset;
            cp.imageSubresource = vk::ImageSubresourceLayers{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
            cp.imageExtent = vk::Extent3D{w, h, 1};
            return cp;
        };
        cmdbuf.copyBufferToImage(buffer, area, vk::ImageLayout::eTransferDstOptimal,
                                 copy_desc(0, AREATEX_WIDTH, AREATEX_HEIGHT));
        cmdbuf.copyBufferToImage(buffer, search, vk::ImageLayout::eTransferDstOptimal,
                                 copy_desc(area_bytes, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT));
        for (const vk::Image image : {area, search}) {
            UpscaleVk::BarrierImage2(cmdbuf, image, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eTransferDstOptimal, copy_stage, copy_write,
                                     vk::ImageLayout::eShaderReadOnlyOptimal,
                                     vk::PipelineStageFlagBits2::eComputeShader,
                                     vk::AccessFlagBits2::eShaderRead);
        }
    });
    scheduler.DeferOperation([allocator, staging]() mutable { staging.Release(allocator); });
    uploaded = true;
}

bool Smaa::Record(vk::ImageView color_view, vk::ImageLayout color_layout, u32 width,
                  u32 height) {
    if (!color_view || width == 0 || height == 0 || !EnsureImages(width, height)) {
        return false;
    }
    if (!uploaded) {
        UploadLookupTextures();
        if (!uploaded) {
            return false;
        }
        std::printf("SMAA: on (1x, high preset), %ux%u\n", width, height);
    }
    const std::array<float, 4> metrics{1.0f / float(width), 1.0f / float(height), float(width),
                                       float(height)};
    scheduler.RecordCrumb(
        {.name = "SMAA"},
        [metrics, color_view, color_layout, edges = vk::Image(edges_image),
         edges_view = *edges_view, weights = vk::Image(weights_image), weights_view = *weights_view,
         output = vk::Image(output_image), output_view = *output_view, area_view = *area_view,
         search_view = *search_view, edges_pipeline = *edges_pipeline,
         weights_pipeline = *weights_pipeline, blend_pipeline = *blend_pipeline,
         layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
            const auto run_stage = [&](vk::Pipeline pipe, vk::ImageView input,
                                       vk::ImageLayout input_layout, vk::ImageView storage,
                                       vk::ImageView second, vk::ImageLayout second_layout,
                                       vk::ImageView third) {
                const std::array<vk::DescriptorImageInfo, 4> infos{
                    UpscaleVk::DescriptorView(input, input_layout),
                    UpscaleVk::DescriptorView(storage, vk::ImageLayout::eGeneral),
                    UpscaleVk::DescriptorView(second, second_layout),
                    UpscaleVk::DescriptorView(third, vk::ImageLayout::eShaderReadOnlyOptimal),
                };
                std::array<vk::WriteDescriptorSet, 4> writes{};
                u32 count = 0;
                for (u32 i = 0; i < 4; ++i) {
                    if (!infos[i].imageView) {
                        continue;
                    }
                    const auto kind = i == 1 ? vk::DescriptorType::eStorageImage
                                             : vk::DescriptorType::eCombinedImageSampler;
                    writes[count++] = UpscaleVk::ImageWrite(i, kind, &infos[i]);
                }
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0,
                                            std::span(writes.data(), count));
                cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0,
                                     sizeof(metrics), &metrics);
                cmdbuf.dispatch((u32(metrics[2]) + 7) / 8, (u32(metrics[3]) + 7) / 8, 1);
            };
            constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
            constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
            constexpr auto any =
                vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
            constexpr auto write = vk::AccessFlagBits2::eShaderStorageWrite;
            constexpr auto read = vk::AccessFlagBits2::eShaderSampledRead;
            // Every pass rewrites its whole image: the old contents go.
            for (const vk::Image image : {edges, weights, output}) {
                UpscaleVk::BarrierImage2(cmdbuf, image, vk::ImageAspectFlagBits::eColor,
                                         vk::ImageLayout::eUndefined, all, any,
                                         vk::ImageLayout::eGeneral, compute, write);
            }
            run_stage(edges_pipeline, color_view, color_layout, edges_view, {},
                      vk::ImageLayout::eGeneral, {});
            UpscaleVk::BarrierImage2(cmdbuf, edges, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral, compute, write,
                                     vk::ImageLayout::eGeneral, compute, read);
            run_stage(weights_pipeline, edges_view, vk::ImageLayout::eGeneral, weights_view,
                      area_view, vk::ImageLayout::eShaderReadOnlyOptimal, search_view);
            UpscaleVk::BarrierImage2(cmdbuf, weights, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral, compute, write,
                                     vk::ImageLayout::eGeneral, compute, read);
            run_stage(blend_pipeline, color_view, color_layout, output_view, weights_view,
                      vk::ImageLayout::eGeneral, {});
            UpscaleVk::BarrierImage2(cmdbuf, output, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral, compute, write,
                                     vk::ImageLayout::eGeneral, all, any);
        });
    return true;
}

} // namespace Vulkan
