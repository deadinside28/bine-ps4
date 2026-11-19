// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_button_prompts.h"

#include <algorithm>
#include <array>
#include <cstdio>

#include "bbgpu/shaders/atlas_decode_comp.h"
#include "bbport_button_prompts.h"
#include "buffers/buffer_cache.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/image_view.h"

namespace Vulkan {
namespace {

bool IsSrgb(vk::Format bine_format) {
    switch (bine_format) {
    case vk::Format::eBc1RgbaSrgbBlock:
    case vk::Format::eBc1RgbSrgbBlock:
    case vk::Format::eBc2SrgbBlock:
    case vk::Format::eBc3SrgbBlock:
    case vk::Format::eBc7SrgbBlock:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eA8B8G8R8SrgbPack32:
        return true;
    default:
        return false;
    }
}

} // namespace

ButtonPrompts::ButtonPrompts(const Instance& bine_instance, Scheduler& bine_scheduler,
                             VideoCore::BufferCache& bine_bufferCache)
    : instance{bine_instance}, scheduler{bine_scheduler}, buffer_cache{bine_bufferCache},
      image{bine_instance.GetDevice(), bine_instance.GetAllocator()} {
    BbPrompts::Start();
}

ButtonPrompts::~ButtonPrompts() = default;

void ButtonPrompts::Update() {
    BbPrompts::Set bine_set;
    // Called before every draw: the unchanged case is the common one and touches no scheduler
    // state, so the capture gate goes after it.
    if (!BbPrompts::Update(generation, bine_set)) {
        return;
    }
    if (scheduler.InSecondary()) {
        // The atlas upload ends the render pass and records copies and a decode dispatch, none
        // of which a RENDER_PASS_CONTINUE secondary can hold: replay the pass inline. The
        // generation is not consumed, so the inline replay uploads this same set.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassEnd);
        return;
    }
    generation = bine_set.generation;
    drawn = bine_set.drawn;
    active = std::find(drawn.begin(), drawn.end(), true) != drawn.end();
    if (!active) {
        return; // the game's icons: nothing to upload
    }
    if (!image) {
        layers = bine_set.count;
        image.Create(vk::ImageCreateInfo{
            .flags = vk::ImageCreateFlagBits::eMutableFormat,
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .extent = {BbPrompts::IconSize, BbPrompts::IconSize, 1},
            .mipLevels = 1,
            .arrayLayers = layers,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = (vk::ImageTiling::eOptimal),
            .usage = (vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst),
            .sharingMode = (vk::SharingMode::eExclusive),
            .initialLayout = (vk::ImageLayout::eUndefined),
        });
    }
    if (bine_set.count != layers) {
        active = false;
        return;
    }
    // The icons at the game's size for the atlases' cells: means of premultiplied texels.
    constexpr u32 bine_small = BbPrompts::GameIconSize, bine_factor = BbPrompts::IconSize / bine_small;
    small.assign(std::size_t(layers) * bine_small * bine_small, 0);
    for (u32 bine_layer = 0; bine_layer < layers; ++bine_layer) {
        const u32* bine_icon = bine_set.pixels.data() + std::size_t(bine_layer) * BbPrompts::IconSize * BbPrompts::IconSize;
        for (u32 bine_y = 0; bine_y < bine_small; ++bine_y) {
            for (u32 bine_x = 0; bine_x < bine_small; ++bine_x) {
                u32 bine_sum[4]{};
                for (u32 bine_dy = 0; bine_dy < bine_factor; ++bine_dy) {
                    for (u32 bine_dx = 0; bine_dx < bine_factor; ++bine_dx) {
                        const u32 bine_texel = bine_icon[(bine_y * bine_factor + bine_dy) * BbPrompts::IconSize + bine_x * bine_factor + bine_dx];
                        for (u32 bine_c = 0; bine_c < 4; ++bine_c) {
                            bine_sum[bine_c] += (bine_texel >> (8 * bine_c)) & 0xff;
                        }
                    }
                }
                u32 bine_out = 0;
                for (u32 bine_c = 0; bine_c < 4; ++bine_c) {
                    bine_out |= (bine_sum[bine_c] + bine_factor * bine_factor / 2) / (bine_factor * bine_factor) << (8 * bine_c);
                }
                small[(std::size_t(bine_layer) * bine_small + bine_y) * bine_small + bine_x] = bine_out;
            }
        }
    }
    const u64 bine_bytes = u64(bine_set.pixels.size()) * sizeof(u32);
    auto& bine_stream = buffer_cache.GetStreamBuffer();
    const u64 bine_offset = bine_stream.Copy(bine_set.pixels.data(), bine_bytes, 16);
    // In stream order, ahead of the draws that sample it; the draws before it are done reading it
    // (the barrier's source stages).
    scheduler.EndRendering();
    scheduler.Record([bine_image = vk::Image{image.image}, bine_buffer = bine_stream.Handle(), bine_offset,
                      bine_layers = layers](vk::CommandBuffer bine_cmdbuf) {
        const vk::ImageSubresourceRange bine_range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, bine_layers};
        const vk::ImageMemoryBarrier2 bine_toCopy{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eShaderRead,
            .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
            .dstAccessMask = (vk::AccessFlagBits2::eTransferWrite),
            .oldLayout = (vk::ImageLayout::eUndefined),
            .newLayout = (vk::ImageLayout::eTransferDstOptimal),
            .image = (bine_image),
            .subresourceRange = bine_range,
        };
        bine_cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                                                   .pImageMemoryBarriers = &bine_toCopy});
        const vk::BufferImageCopy bine_copy{
            .bufferOffset = bine_offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, bine_layers},
            .imageOffset = {0, 0, 0},
            .imageExtent = {BbPrompts::IconSize, BbPrompts::IconSize, 1},
        };
        bine_cmdbuf.copyBufferToImage(bine_buffer, bine_image, vk::ImageLayout::eTransferDstOptimal, bine_copy);
        const vk::ImageMemoryBarrier2 bine_toSample{
            .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = (vk::PipelineStageFlagBits2::eAllCommands),
            .dstAccessMask = (vk::AccessFlagBits2::eShaderRead),
            .oldLayout = (vk::ImageLayout::eTransferDstOptimal),
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .image = bine_image,
            .subresourceRange = bine_range,
        };
        bine_cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                                                   .pImageMemoryBarriers = &bine_toSample});
    });
}

vk::ImageView ButtonPrompts::View(u32 bine_icon, const VideoCore::ImageViewInfo& bine_info) {
    if (!active || bine_icon == 0 || bine_icon > drawn.size() || !drawn[bine_icon - 1]) {
        return {};
    }
    const bool bine_array = bine_info.type == Gcn::ImageType::Color2DArray;
    if (!bine_array && bine_info.type != Gcn::ImageType::Color2D) {
        return {};
    }
    const bool bine_srgb = IsSrgb(bine_info.format);
    const u32 bine_mapping = u32(bine_info.mapping.r) | u32(bine_info.mapping.g) << 8 | u32(bine_info.mapping.b) << 16 |
                        u32(bine_info.mapping.a) << 24;
    auto& bine_view = views[{bine_icon, bine_srgb, bine_array, bine_mapping}];
    if (!bine_view) {
        auto [result, created] = instance.GetDevice().createImageViewUnique(vk::ImageViewCreateInfo{
            .image = image.image,
            .viewType = bine_array ? vk::ImageViewType::e2DArray : vk::ImageViewType::e2D,
            .format = bine_srgb ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm,
            .components = bine_info.mapping,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, bine_icon - 1, 1},
        });
        if (result != vk::Result::eSuccess) {
            std::printf("Button prompts: no image view (%s)\n", vk::to_string(result).c_str());
            return {};
        }
        bine_view = std::move(created);
    }
    return *bine_view;
}

vk::ImageView ButtonPrompts::AtlasView(Runtime& bine_runtime, VideoCore::Image& bine_image,
                                       const VideoCore::ImageViewInfo& bine_info) {
    if (!active || bine_image.Content().prompt_atlas == 0 || bine_info.type != Gcn::ImageType::Color2D) {
        return {};
    }
    const auto bine_cells = BbPrompts::AtlasCells(bine_image.Content().prompt_atlas);
    const auto bine_isDrawn = [&](const BbPrompts::AtlasCell& bine_cell) {
        return bine_cell.icon <= drawn.size() && drawn[bine_cell.icon - 1] && bine_cell.icon <= layers;
    };
    if (std::none_of(bine_cells.begin(), bine_cells.end(), bine_isDrawn)) {
        return {};
    }
    // The game's atlas (BC7) is decoded by a compute pass sampling it through an UNORM view (its
    // stored values), the port's icons copied into the cells after. A blit from the BC7 image
    // decoded it on RADV but left the HUD's other icons (vials, bullets, frames) out on AMD's
    // Windows driver (2026-10-27); a blit from an sRGB format into a UNORM one also converts to
    // linear light, which the sRGB view then took again.
    const vk::Format bine_sourceFormat = bine_image.backing->image.image_ci.format;
    const u32 bine_width = bine_image.info.size.width, bine_height = bine_image.info.size.height;
    if ((bine_sourceFormat != vk::Format::eBc7UnormBlock && bine_sourceFormat != vk::Format::eBc7SrgbBlock) ||
        !DecodePipeline()) {
        return {};
    }
    Atlas& bine_atlas = atlases[bine_image.image_uid];
    if (!bine_atlas.image) {
        bine_atlas.image = VideoCore::HostImage{instance.GetDevice(), instance.GetAllocator()};
        bine_atlas.image.Create(vk::ImageCreateInfo{
            .flags = vk::ImageCreateFlagBits::eMutableFormat,
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .extent = {bine_width, bine_height, 1},
            .mipLevels = (1),
            .arrayLayers = (1),
            .samples = (vk::SampleCountFlagBits::e1),
            .tiling = (vk::ImageTiling::eOptimal),
            .usage = (vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
                     vk::ImageUsageFlagBits::eStorage),

            .sharingMode = vk::SharingMode::eExclusive,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
        auto [result, created] = instance.GetDevice().createImageViewUnique(vk::ImageViewCreateInfo{
            .image = bine_atlas.image.image,
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        });
        if (result != vk::Result::eSuccess) {
            std::printf("Button prompts: no atlas storage view (%s)\n", vk::to_string(result).c_str());
            atlases.erase(bine_image.image_uid);
            return {};
        }
        bine_atlas.storage_view = std::move(created);
    }
    if (bine_atlas.source != bine_image.GetImage()) {
        const vk::ImageViewUsageCreateInfo bine_sampled{.usage = vk::ImageUsageFlagBits::eSampled};
        auto [result, created] = instance.GetDevice().createImageViewUnique(vk::ImageViewCreateInfo{
            .pNext = &bine_sampled,
            .image = bine_image.GetImage(),
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eBc7UnormBlock,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        });
        if (result != vk::Result::eSuccess) {
            std::printf("Button prompts: no atlas source view (%s)\n", vk::to_string(result).c_str());
            return {};
        }
        bine_atlas.source = bine_image.GetImage();
        bine_atlas.source_view = std::move(created);
        bine_atlas.upload = ~0u; // decoded again from this image
    }
    if (bine_atlas.upload != bine_image.Content().prompt_upload || bine_atlas.generation != generation) {
        bine_atlas.upload = bine_image.Content().prompt_upload;
        bine_atlas.generation = generation;
        constexpr u32 bine_small = BbPrompts::GameIconSize;
        std::vector<vk::BufferImageCopy> bine_copies;
        std::vector<u32> bine_pixels;
        for (const auto& bine_cell : bine_cells) {
            if (!bine_isDrawn(bine_cell) || bine_cell.x + bine_small > bine_width || bine_cell.y + bine_small > bine_height) {
                continue;
            }
            bine_copies.push_back(vk::BufferImageCopy{
                .bufferOffset = bine_pixels.size() * sizeof(u32),
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                .imageOffset = {s32(bine_cell.x), s32(bine_cell.y), 0},
                .imageExtent = {bine_small, bine_small, 1},
            });
            const u32* bine_icon = small.data() + std::size_t(bine_cell.icon - 1) * bine_small * bine_small;
            bine_pixels.insert(bine_pixels.end(), bine_icon, bine_icon + bine_small * bine_small);
        }
        auto& bine_stream = buffer_cache.GetStreamBuffer();
        const u64 bine_offset = bine_stream.Copy(bine_pixels.data(), bine_pixels.size() * sizeof(u32), 16);
        for (auto& bine_copy : bine_copies) {
            bine_copy.bufferOffset += bine_offset;
        }
        scheduler.EndRendering();
        bine_runtime.Transit(&bine_image, vk::ImageLayout::eShaderReadOnlyOptimal,
                        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead);
        bine_runtime.FlushBarriers();
        scheduler.Record([bine_target = vk::Image{bine_atlas.image.image}, bine_targetView = *bine_atlas.storage_view,
                          bine_sourceView = *bine_atlas.source_view, bine_pipeline = *decode_pipeline,
                          bine_layout = *decode_layout, bine_buffer = bine_stream.Handle(), bine_copies = std::move(bine_copies), bine_width,
                          bine_height](vk::CommandBuffer bine_cmdbuf) {
            const vk::ImageSubresourceRange bine_range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
            const vk::ImageMemoryBarrier2 bine_toDecode{
                .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = vk::AccessFlagBits2::eShaderRead,
                .dstStageMask = (vk::PipelineStageFlagBits2::eComputeShader),
                .dstAccessMask = (vk::AccessFlagBits2::eShaderStorageWrite),
                .oldLayout = (vk::ImageLayout::eUndefined),
                .newLayout = (vk::ImageLayout::eGeneral),
                .image = (bine_target),
                .subresourceRange = bine_range,
            };
            bine_cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                                                       .pImageMemoryBarriers = &bine_toDecode});
            const vk::DescriptorImageInfo bine_sourceInfo{.imageView = bine_sourceView,
                                                      .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
            const vk::DescriptorImageInfo bine_targetInfo{.imageView = bine_targetView,
                                                      .imageLayout = vk::ImageLayout::eGeneral};
            const std::array<vk::WriteDescriptorSet, 2> bine_writes{{
                {.dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,
                 .pImageInfo = &bine_sourceInfo},
                {.dstBinding = (1), .descriptorCount = (1),
                 .descriptorType = (vk::DescriptorType::eStorageImage),
                 .pImageInfo = (&bine_targetInfo)},
            }};
            bine_cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, bine_pipeline);
            bine_cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, bine_layout, 0, bine_writes);
            bine_cmdbuf.dispatch((bine_width + 7) / 8, (bine_height + 7) / 8, 1);
            const vk::ImageMemoryBarrier2 bine_toCopy{
                .srcStageMask = (vk::PipelineStageFlagBits2::eComputeShader),
                .srcAccessMask = (vk::AccessFlagBits2::eShaderStorageWrite),
                .dstStageMask = (vk::PipelineStageFlagBits2::eCopy),
                .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .image = bine_target,
                .subresourceRange = bine_range,
            };
            bine_cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                                                       .pImageMemoryBarriers = &bine_toCopy});
            if (!bine_copies.empty()) {
                bine_cmdbuf.copyBufferToImage(bine_buffer, bine_target, vk::ImageLayout::eTransferDstOptimal, bine_copies);
            }
            const vk::ImageMemoryBarrier2 bine_toSample{
                .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = (vk::PipelineStageFlagBits2::eAllCommands),
                .dstAccessMask = (vk::AccessFlagBits2::eShaderRead),
                .oldLayout = (vk::ImageLayout::eTransferDstOptimal),
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .image = bine_target,
                .subresourceRange = bine_range,
            };
            bine_cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                                                       .pImageMemoryBarriers = &bine_toSample});
        });
    }
    const bool bine_srgb = IsSrgb(bine_info.format);
    const u32 bine_mapping = u32(bine_info.mapping.r) | u32(bine_info.mapping.g) << 8 | u32(bine_info.mapping.b) << 16 |
                        u32(bine_info.mapping.a) << 24;
    auto& bine_view = bine_atlas.views[{bine_srgb, false, bine_mapping}];
    if (!bine_view) {
        // Sampled only (the copy is a storage image for the decode; sRGB views cannot be).
        const vk::ImageViewUsageCreateInfo bine_sampled{.usage = vk::ImageUsageFlagBits::eSampled};
        auto [result, created] = instance.GetDevice().createImageViewUnique(vk::ImageViewCreateInfo{
            .pNext = &bine_sampled,
            .image = bine_atlas.image.image,
            .viewType = vk::ImageViewType::e2D,
            .format = bine_srgb ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm,
            .components = bine_info.mapping,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        });
        if (result != vk::Result::eSuccess) {
            std::printf("Button prompts: no atlas view (%s)\n", vk::to_string(result).c_str());
            return {};
        }
        bine_view = std::move(created);
    }
    return *bine_view;
}

bool ButtonPrompts::DecodePipeline() {
    if (decode_pipeline || decode_failed) {
        return bool(decode_pipeline);
    }
    decode_failed = true; // made once; a failure keeps the game's own atlas
    const auto bine_device = instance.GetDevice();
    const std::array<vk::DescriptorSetLayoutBinding, 2> bine_bindings{{
        {.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = (1), .descriptorType = (vk::DescriptorType::eStorageImage),
         .descriptorCount = (1), .stageFlags = (vk::ShaderStageFlagBits::eCompute)},
    }};
    decode_set_layout = Check(bine_device.createDescriptorSetLayoutUnique(
        {.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
         .bindingCount = u32(bine_bindings.size()),
         .pBindings = bine_bindings.data()}));
    decode_layout = Check(bine_device.createPipelineLayoutUnique({.setLayoutCount = 1, .pSetLayouts = &*decode_set_layout}));
    const auto bine_module = CompileSPV(ATLAS_DECODE_COMP, bine_device);
    decode_pipeline = Check(bine_device.createComputePipelineUnique(
        {}, vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute, .module = bine_module, .pName = "main"},
                .layout = *decode_layout}));
    bine_device.destroyShaderModule(bine_module);
    decode_failed = !decode_pipeline;
    return bool(decode_pipeline);
}

} // namespace Vulkan
