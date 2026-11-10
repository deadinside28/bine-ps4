// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport frame picker (the frame debugger's click-to-pixel): during a capture whose "Pick" was
// armed, every depth-tested draw is replayed right after its real draw into an R32_UINT target
// with a flat fragment shader that writes the draw's ID. The replay keeps the game's vertex (and
// tessellation) stages, pipeline layout, descriptor bindings, vertex/index buffers, cull/front-face
// and scissor state, so coverage matches the draw; it runs in a separate pass (no extra colour
// attachment of the game's passes and no duplicate of every pipeline key) that shares the game's
// depth buffer and keeps its depth compare with the write off: a fragment owns the pixel only if
// its depth equals the depth the real draw left there, so post passes with the depth test off and
// surfaces hidden behind another one cannot win. The ID is pushed at PushData::scene_size, an
// offset only fragment stages read, so the vertex constants of the replayed draw are not disturbed.
// One copy to host memory at the frame boundary; clicks read the CPU copy. Nothing of this runs
// while no capture is armed (the draw path only sees FrameCapture::Active(), as before).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "render/rasterizer.h"
#include "render/pipeline.h"
#include "render/scheduler.h"
#include "render/vk_frame_capture.h"
#include "shader/resource.h"
#include "vulkan/instance.h"
#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

// The ID target's size: clicks are mapped by the frame's normalized position, so the game's and
// the display's sizes do not have to match.
constexpr u32 PickWidth = FrameCapture::PickTargetWidth;
constexpr u32 PickHeight = FrameCapture::PickTargetHeight;

vk::ImageMemoryBarrier2 PickBarrier(vk::Image image, vk::ImageLayout old_layout,
                                    vk::ImageLayout new_layout, vk::PipelineStageFlags2 src_stage,
                                    vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                                    vk::AccessFlags2 dst_access) {
    return {
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .image = image,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    };
}

} // namespace

struct Rasterizer::PickState {
    VkImage image{};
    VmaAllocation allocation{};
    vk::ImageView view{};
    u32 width = PickWidth;
    u32 height = PickHeight;
    bool init = true; ///< the image is still UNDEFINED (first use)
    bool used = false; ///< this capture recorded at least one ID draw
    u32 draws = 0;     ///< ID draws of the capture (diagnostics, one line per pick)
};

void Rasterizer::RecordPickDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                                bool is_indexed, u32 num_indices, u32 num_instances,
                                u32 first_vertex, u32 first_instance, u32 pick_id) {
    if (state.width == 0 || state.height == 0) {
        return;
    }
    if (!pick_state) {
        pick_state = std::make_shared<PickState>();
    }
    auto& p = *pick_state;
    const vk::Device device = instance.GetDevice();
    if (!p.image) {
        const VkImageCreateInfo image_ci = vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eR32Uint,
            .extent = {p.width, p.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .usage = vk::ImageUsageFlagBits::eColorAttachment |
                     vk::ImageUsageFlagBits::eTransferSrc,
        };
        const VmaAllocationCreateInfo alloc_ci{
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        };
        VkImage image{};
        if (vmaCreateImage(instance.GetAllocator(), &image_ci, &alloc_ci, &image, &p.allocation,
                           nullptr) != VK_SUCCESS) {
            static bool told = false;
            if (!told) {
                told = true;
                std::printf("Frame picker: no memory for the %ux%u ID target\n", p.width, p.height);
            }
            return;
        }
        p.image = image;
        p.view = Check(device.createImageView({
            .image = image,
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eR32Uint,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        }));
        SetObjectName(device, vk::Image(image), "Frame picker ID {}x{}", p.width, p.height);
        p.init = true;
    }
    const vk::Pipeline pick = pipeline->GetPickPipeline();
    if (!pick) {
        return;
    }
    const vk::PipelineLayout layout = pipeline->GetLayout();

    // The ID pass shares the game's depth attachment, so its size has to be the ID target's (the
    // rasterizer only gives an ID to such passes). The viewport and scissor the real draw set
    // stay current.
    const vk::ImageView depth_view = state.depth_stencil_attachment.image_view;
    const vk::ImageLayout depth_layout = state.depth_stencil_attachment.image_layout;
    const bool has_stencil = state.depth_stencil_attachment.has_stencil;

    // The real draw's pass ends; the ID pass is a pass of its own. The next game draw reopens
    // its pass (and, as a new pass, sets its viewports again).
    scheduler.EndRendering();
    const bool clear = !p.used;
    p.used = true;
    ++p.draws;
    const vk::Image image = vk::Image(p.image);
    const vk::ImageView view = p.view;
    const bool init = p.init;
    p.init = false;
    const u32 width = p.width, height = p.height;
    const u32 id_offset = u32(offsetof(Shader::PushData, scene_size));
    scheduler.Record([=](vk::CommandBuffer cmd) {
        const vk::ImageMemoryBarrier2 barrier = PickBarrier(
            image, init ? vk::ImageLayout::eUndefined : vk::ImageLayout::eColorAttachmentOptimal,
            vk::ImageLayout::eColorAttachmentOptimal,
            init ? vk::PipelineStageFlagBits2::eNone
                 : vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            init ? vk::AccessFlags2{} : vk::AccessFlagBits2::eColorAttachmentWrite,
            vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite);
        // The real draw wrote its colour and depth; the ID pass reads the depth (load).
        const vk::MemoryBarrier2 to_depth{
            .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput |
                            vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                            vk::PipelineStageFlagBits2::eLateFragmentTests,
            .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite |
                             vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                            vk::PipelineStageFlagBits2::eLateFragmentTests |
                            vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                             vk::AccessFlagBits2::eColorAttachmentWrite,
        };
        cmd.pipelineBarrier2({
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &to_depth,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier,
        });
        const vk::RenderingAttachmentInfo attachment{
            .imageView = view,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = {.color = {.uint32 = std::array<u32, 4>{0, 0, 0, 0}}},
        };
        const vk::RenderingAttachmentInfo depth_attachment{
            .imageView = depth_view,
            .imageLayout = depth_layout,
            .loadOp = vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
        };
        const vk::RenderingInfo info{
            .renderArea = {{0, 0}, {width, height}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &attachment,
            .pDepthAttachment = &depth_attachment,
            .pStencilAttachment = has_stencil ? &depth_attachment : nullptr,
        };
        cmd.beginRendering(info);
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pick);
        // EQUAL against the depth the real draw left keeps the replay to the pixels that draw
        // wrote; a fragment hidden behind another surface keeps that surface's depth and is
        // rejected (the replayed draw writes no depth). Alpha-tested fragments are rejected the
        // same way, though the flat shader has no discard.
        cmd.setDepthTestEnable(true);
        cmd.setDepthWriteEnable(false);
        cmd.setDepthCompareOp(vk::CompareOp::eEqual);
        // The game's stencil state is dynamic too: leaving it on would run the game's stencil op
        // a second time on the shared depth-stencil image (and a stencil-test miss would drop the
        // ID). The pick only asks which draw is visible, so the stencil test is off.
        cmd.setStencilTestEnable(false);
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eFragment, id_offset, sizeof(u32),
                          &pick_id);
        if (is_indexed) {
            cmd.drawIndexed(num_indices, num_instances, 0, s32(first_vertex), first_instance);
        } else {
            cmd.draw(num_indices, num_instances, first_vertex, first_instance);
        }
        cmd.endRendering();
        // The game's next draws read and write the depth again.
        const vk::MemoryBarrier2 after_depth{
            .srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                            vk::PipelineStageFlagBits2::eLateFragmentTests,
            .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead,
            .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                            vk::PipelineStageFlagBits2::eLateFragmentTests |
                            vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                             vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                             vk::AccessFlagBits2::eColorAttachmentWrite,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after_depth});
    });
    // The pick draw changed depth test/write/compare in the command buffer, outside the cache;
    // the next draw re-emits the dynamic state (only during a pick capture).
    scheduler.GetDynamicState().Invalidate();
    scheduler.InvalidateCommandDedup();
}

void Rasterizer::FinishPickCapture() {
    if (!pick_state || !pick_state->used) {
        return;
    }
    auto& p = *pick_state;
    p.used = false;
    std::printf("Frame picker: %u ID draws of %ux%u\n", p.draws, p.width, p.height);
    p.draws = 0;
    const u64 epoch = FrameCapture::PendingPickEpoch();
    const VkDeviceSize size = VkDeviceSize(p.width) * p.height * sizeof(u32);
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    const VmaAllocationCreateInfo alloc_ci{
        .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    };
    VkBuffer buffer{};
    VmaAllocation allocation{};
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(instance.GetAllocator(), &buffer_ci, &alloc_ci, &buffer, &allocation,
                        &info) != VK_SUCCESS) {
        std::printf("Frame picker: no host buffer for the ID readback\n");
        return;
    }
    scheduler.EndRendering();
    const vk::Image image = vk::Image(p.image);
    const u32 width = p.width, height = p.height;
    scheduler.Record([image, buffer, width, height](vk::CommandBuffer cmd) {
        const vk::ImageMemoryBarrier2 to_src = PickBarrier(
            image, vk::ImageLayout::eColorAttachmentOptimal,
            vk::ImageLayout::eTransferSrcOptimal,
            vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            vk::AccessFlagBits2::eColorAttachmentWrite, vk::PipelineStageFlagBits2::eTransfer,
            vk::AccessFlagBits2::eTransferRead);
        cmd.pipelineBarrier2({
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &to_src,
        });
        const vk::BufferImageCopy region{
            .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .imageExtent = {width, height, 1},
        };
        cmd.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, buffer, region);
        // Back to colour attachment for the next pick capture.
        const vk::ImageMemoryBarrier2 back = PickBarrier(
            image, vk::ImageLayout::eTransferSrcOptimal,
            vk::ImageLayout::eColorAttachmentOptimal, vk::PipelineStageFlagBits2::eTransfer,
            vk::AccessFlagBits2::eTransferRead, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite);
        cmd.pipelineBarrier2({
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &back,
        });
    });
    scheduler.DeferPriorityOperation(
        [allocator = instance.GetAllocator(), buffer, allocation, info, width, height, epoch] {
            vmaInvalidateAllocation(allocator, allocation, 0, VK_WHOLE_SIZE);
            std::vector<u32> pixels(size_t(width) * height);
            std::memcpy(pixels.data(), info.pMappedData, pixels.size() * sizeof(u32));
            FrameCapture::PublishPickPixels(std::move(pixels), width, height, epoch);
            vmaDestroyBuffer(allocator, buffer, allocation);
        });
}

void Rasterizer::DestroyPick() {
    if (!pick_state) {
        return;
    }
    auto& p = *pick_state;
    if (p.view) {
        instance.GetDevice().destroyImageView(p.view);
    }
    if (p.image) {
        vmaDestroyImage(instance.GetAllocator(), p.image, p.allocation);
    }
    pick_state.reset();
}

} // namespace Vulkan
