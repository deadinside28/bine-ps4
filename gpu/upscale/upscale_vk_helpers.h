// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <span>
#include <utility>
#include <vk_mem_alloc.h>

#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace Vulkan::UpscaleVk {

struct OwnedVmaBuffer {
    vk::Buffer handle{};
    VmaAllocation allocation{};
    VmaAllocationInfo info{};

    explicit operator bool() const noexcept {
        return static_cast<bool>(handle);
    }

    void Release(VmaAllocator allocator) noexcept {
        if (handle) {
            vmaDestroyBuffer(allocator, static_cast<VkBuffer>(handle), allocation);
            handle = vk::Buffer{};
            allocation = nullptr;
            info = {};
        }
    }
};

[[nodiscard]] inline OwnedVmaBuffer AllocBuffer(VmaAllocator allocator, vk::DeviceSize bytes,
                                                vk::BufferUsageFlags usage,
                                                VmaAllocationCreateFlags vma_flags = {},
                                                VmaMemoryUsage mem_usage = VMA_MEMORY_USAGE_AUTO) {
    vk::BufferCreateInfo ci{};
    ci.size = bytes;
    ci.usage = usage;
    ci.sharingMode = vk::SharingMode::eExclusive;

    VmaAllocationCreateInfo alloc_ci{};
    alloc_ci.usage = mem_usage;
    alloc_ci.flags = vma_flags;

    OwnedVmaBuffer out{};
    const auto raw_ci = static_cast<VkBufferCreateInfo>(ci);
    VkBuffer raw_buf = VK_NULL_HANDLE;
    if (vmaCreateBuffer(allocator, &raw_ci, &alloc_ci, &raw_buf, &out.allocation, &out.info) ==
        VK_SUCCESS) {
        out.handle = vk::Buffer{raw_buf};
    }
    return out;
}

template <typename HostImg>
[[nodiscard]] inline vk::ImageCreateInfo MakeImageInfo2D(vk::Format format, u32 w, u32 h,
                                                           vk::ImageUsageFlags usage,
                                                           vk::ImageCreateFlags flags = {}) noexcept {
    vk::ImageCreateInfo ci{};
    ci.flags = flags;
    ci.imageType = vk::ImageType::e2D;
    ci.format = format;
    ci.extent = vk::Extent3D{w, h, 1U};
    ci.mipLevels = 1U;
    ci.arrayLayers = 1U;
    ci.samples = vk::SampleCountFlagBits::e1;
    ci.tiling = vk::ImageTiling::eOptimal;
    ci.usage = usage;
    ci.initialLayout = vk::ImageLayout::eUndefined;
    return ci;
}

template <typename HostImg>
[[nodiscard]] inline HostImg MakeHostImage2D(vk::Device device, VmaAllocator allocator,
                                            vk::Format format, u32 w, u32 h,
                                            vk::ImageUsageFlags usage,
                                            vk::ImageCreateFlags flags = {}) {
    HostImg img(device, allocator);
    img.Create(MakeImageInfo2D<HostImg>(format, w, h, usage, flags));
    return img;
}

[[nodiscard]] constexpr vk::ImageSubresourceRange Subresource2D(
    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor, u32 base_mip = 0U,
    u32 mip_count = 1U, u32 base_layer = 0U, u32 layer_count = 1U) noexcept {
    vk::ImageSubresourceRange r{};
    r.aspectMask = aspect;
    r.baseMipLevel = base_mip;
    r.levelCount = mip_count;
    r.baseArrayLayer = base_layer;
    r.layerCount = layer_count;
    return r;
}

[[nodiscard]] inline vk::ImageView CreateRawView2D(vk::Device device, vk::Image image,
                                                   vk::Format format,
                                                   vk::ImageAspectFlags aspect =
                                                       vk::ImageAspectFlagBits::eColor,
                                                   const void* pnext = nullptr,
                                                   vk::ComponentMapping swizzle = {}) {
    vk::ImageViewCreateInfo ci{};
    ci.pNext = pnext;
    ci.image = image;
    ci.viewType = vk::ImageViewType::e2D;
    ci.format = format;
    ci.components = swizzle;
    ci.subresourceRange = Subresource2D(aspect);
    return Check(device.createImageView(ci));
}

[[nodiscard]] inline vk::UniqueImageView CreateUniqueView2D(
    vk::Device device, vk::Image image, vk::Format format,
    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor, const void* pnext = nullptr,
    vk::ComponentMapping swizzle = {}) {
    vk::ImageViewCreateInfo ci{};
    ci.pNext = pnext;
    ci.image = image;
    ci.viewType = vk::ImageViewType::e2D;
    ci.format = format;
    ci.components = swizzle;
    ci.subresourceRange = Subresource2D(aspect);
    return Check(device.createImageViewUnique(ci));
}

[[nodiscard]] inline vk::UniqueSampler CreateClampSampler(vk::Device device, vk::Filter filter,
                                                          vk::SamplerAddressMode addr =
                                                              vk::SamplerAddressMode::eClampToEdge,
                                                          float max_lod = VK_LOD_CLAMP_NONE) {
    vk::SamplerCreateInfo ci{};
    ci.magFilter = filter;
    ci.minFilter = filter;
    ci.mipmapMode = vk::SamplerMipmapMode::eNearest;
    ci.addressModeU = addr;
    ci.addressModeV = addr;
    ci.addressModeW = addr;
    ci.minLod = 0.0f;
    ci.maxLod = max_lod;
    return Check(device.createSamplerUnique(ci));
}

[[nodiscard]] inline vk::DescriptorSetLayoutBinding StageBinding(
    u32 slot, vk::DescriptorType kind, vk::ShaderStageFlags stages = vk::ShaderStageFlagBits::eCompute,
    const vk::Sampler* immutable_sampler = nullptr) noexcept {
    vk::DescriptorSetLayoutBinding b{};
    b.binding = slot;
    b.descriptorType = kind;
    b.descriptorCount = 1U;
    b.stageFlags = stages;
    b.pImmutableSamplers = immutable_sampler;
    return b;
}

[[nodiscard]] inline vk::DescriptorSetLayoutBinding ComputeBinding(
    u32 slot, vk::DescriptorType kind, const vk::Sampler* immutable_sampler = nullptr) noexcept {
    return StageBinding(slot, kind, vk::ShaderStageFlagBits::eCompute, immutable_sampler);
}

[[nodiscard]] inline vk::UniqueDescriptorSetLayout CreatePushComputeSetLayout(
    vk::Device device, std::span<const vk::DescriptorSetLayoutBinding> bindings) {
    vk::DescriptorSetLayoutCreateInfo ci{};
    ci.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    ci.bindingCount = static_cast<u32>(bindings.size());
    ci.pBindings = bindings.data();
    return Check(device.createDescriptorSetLayoutUnique(ci));
}

[[nodiscard]] inline vk::UniquePipelineLayout CreateComputePushLayout(
    vk::Device device, vk::DescriptorSetLayout set_layout, u32 push_bytes,
    vk::ShaderStageFlags push_stages = vk::ShaderStageFlagBits::eCompute) {
    vk::PushConstantRange pc{};
    pc.stageFlags = push_stages;
    pc.offset = 0U;
    pc.size = push_bytes;

    vk::PipelineLayoutCreateInfo ci{};
    ci.setLayoutCount = set_layout ? 1U : 0U;
    ci.pSetLayouts = set_layout ? &set_layout : nullptr;
    ci.pushConstantRangeCount = push_bytes > 0U ? 1U : 0U;
    ci.pPushConstantRanges = push_bytes > 0U ? &pc : nullptr;
    return Check(device.createPipelineLayoutUnique(ci));
}

[[nodiscard]] inline vk::UniquePipeline CreateComputePipeline(
    vk::Device device, vk::PipelineLayout layout, vk::ShaderModule module,
    const vk::SpecializationInfo* spec = nullptr, const char* entry = "main") {
    vk::PipelineShaderStageCreateInfo stage{};
    stage.stage = vk::ShaderStageFlagBits::eCompute;
    stage.module = module;
    stage.pName = entry;
    stage.pSpecializationInfo = spec;

    vk::ComputePipelineCreateInfo ci{};
    ci.stage = stage;
    ci.layout = layout;
    return Check(device.createComputePipelineUnique(vk::PipelineCache{}, ci));
}

[[nodiscard]] inline vk::UniquePipeline CreateComputePipelineFromWords(
    vk::Device device, vk::PipelineLayout layout, std::span<const u32> spirv_words,
    const vk::SpecializationInfo* spec = nullptr, const char* entry = "main") {
    const vk::ShaderModule mod = CompileSPV(spirv_words, device);
    auto pipe = CreateComputePipeline(device, layout, mod, spec, entry);
    device.destroyShaderModule(mod);
    return pipe;
}

[[nodiscard]] constexpr vk::WriteDescriptorSet ImageWrite(u32 binding, vk::DescriptorType kind,
                                                          const vk::DescriptorImageInfo* info) noexcept {
    vk::WriteDescriptorSet w{};
    w.dstBinding = binding;
    w.descriptorCount = 1U;
    w.descriptorType = kind;
    w.pImageInfo = info;
    return w;
}

[[nodiscard]] constexpr vk::WriteDescriptorSet BufferWrite(u32 binding, vk::DescriptorType kind,
                                                           const vk::DescriptorBufferInfo* info) noexcept {
    vk::WriteDescriptorSet w{};
    w.dstBinding = binding;
    w.descriptorCount = 1U;
    w.descriptorType = kind;
    w.pBufferInfo = info;
    return w;
}

[[nodiscard]] inline vk::ImageBlit MakeBlit2D(vk::ImageAspectFlags aspect, s32 sx0, s32 sy0,
                                              s32 sx1, s32 sy1, s32 dx0, s32 dy0, s32 dx1,
                                              s32 dy1) noexcept {
    vk::ImageBlit blit{};
    blit.srcSubresource = vk::ImageSubresourceLayers{aspect, 0U, 0U, 1U};
    blit.srcOffsets = std::array{vk::Offset3D{sx0, sy0, 0}, vk::Offset3D{sx1, sy1, 1}};
    blit.dstSubresource = vk::ImageSubresourceLayers{aspect, 0U, 0U, 1U};
    blit.dstOffsets = std::array{vk::Offset3D{dx0, dy0, 0}, vk::Offset3D{dx1, dy1, 1}};
    return blit;
}

[[nodiscard]] inline vk::ImageCopy MakeCopy2D(u32 w, u32 h,
                                              vk::ImageAspectFlags aspect =
                                                  vk::ImageAspectFlagBits::eColor) noexcept {
    vk::ImageCopy cp{};
    cp.srcSubresource = vk::ImageSubresourceLayers{aspect, 0U, 0U, 1U};
    cp.dstSubresource = vk::ImageSubresourceLayers{aspect, 0U, 0U, 1U};
    cp.extent = vk::Extent3D{w, h, 1U};
    return cp;
}

[[nodiscard]] constexpr vk::ImageMemoryBarrier2 MakeImageBarrier2(
    vk::Image image, vk::ImageAspectFlags aspect, vk::ImageLayout from_layout,
    vk::PipelineStageFlags2 src_stage, vk::AccessFlags2 src_access, vk::ImageLayout to_layout,
    vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access,
    u32 src_queue = VK_QUEUE_FAMILY_IGNORED, u32 dst_queue = VK_QUEUE_FAMILY_IGNORED) noexcept {
    vk::ImageMemoryBarrier2 b{};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = from_layout;
    b.newLayout = to_layout;
    b.srcQueueFamilyIndex = src_queue;
    b.dstQueueFamilyIndex = dst_queue;
    b.image = image;
    b.subresourceRange = Subresource2D(aspect);
    return b;
}

inline void BarrierImage2(vk::CommandBuffer cmd, vk::Image image, vk::ImageAspectFlags aspect,
                          vk::ImageLayout from_layout, vk::PipelineStageFlags2 src_stage,
                          vk::AccessFlags2 src_access, vk::ImageLayout to_layout,
                          vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access,
                          u32 src_queue = VK_QUEUE_FAMILY_IGNORED,
                          u32 dst_queue = VK_QUEUE_FAMILY_IGNORED) {
    const vk::ImageMemoryBarrier2 b =
        MakeImageBarrier2(image, aspect, from_layout, src_stage, src_access, to_layout, dst_stage,
                          dst_access, src_queue, dst_queue);
    vk::DependencyInfo dep{};
    dep.imageMemoryBarrierCount = 1U;
    dep.pImageMemoryBarriers = &b;
    cmd.pipelineBarrier2(dep);
}

inline void TransitColorFromAny(vk::CommandBuffer cmd, vk::Image image, vk::ImageLayout from_layout,
                                vk::ImageLayout to_layout, vk::PipelineStageFlags2 dst_stage,
                                vk::AccessFlags2 dst_access) {
    BarrierImage2(cmd, image, vk::ImageAspectFlagBits::eColor, from_layout,
                  vk::PipelineStageFlagBits2::eAllCommands,
                  vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite, to_layout,
                  dst_stage, dst_access);
}

inline void BarrierBuffer2(vk::CommandBuffer cmd, vk::Buffer buffer, vk::DeviceSize offset,
                           vk::DeviceSize size, vk::PipelineStageFlags2 src_stage,
                           vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                           vk::AccessFlags2 dst_access) {
    vk::BufferMemoryBarrier2 b{};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.buffer = buffer;
    b.offset = offset;
    b.size = size;

    vk::DependencyInfo dep{};
    dep.bufferMemoryBarrierCount = 1U;
    dep.pBufferMemoryBarriers = &b;
    cmd.pipelineBarrier2(dep);
}

inline void BarrierMemory2(vk::CommandBuffer cmd, vk::PipelineStageFlags2 src_stage,
                           vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                           vk::AccessFlags2 dst_access) {
    vk::MemoryBarrier2 b{};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;

    vk::DependencyInfo dep{};
    dep.memoryBarrierCount = 1U;
    dep.pMemoryBarriers = &b;
    cmd.pipelineBarrier2(dep);
}

[[nodiscard]] inline vk::DescriptorImageInfo DescriptorView(vk::ImageView view,
                                                            vk::ImageLayout layout,
                                                            vk::Sampler sampler = {}) noexcept {
    vk::DescriptorImageInfo info{};
    info.sampler = sampler;
    info.imageView = view;
    info.imageLayout = layout;
    return info;
}

} // namespace Vulkan::UpscaleVk
