// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "textures/blitter.h"

#include <array>
#include <bit>

#include "bbgpu/shaders/depth_from_color_frag.h"
#include "bbgpu/shaders/fullscreen_vert.h"
#include "bbgpu/shaders/texel_copy_frag.h"
#include "bbgpu/shaders/texel_copy_msaa_frag.h"
#include "common/assert.h"
#include "render/scheduler.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace VideoCore {

namespace {

[[nodiscard]] vk::SampleCountFlagBits ToSampleCount(u32 sample_count) {
    ASSERT_MSG(sample_count >= 1 && sample_count <= 16 && std::has_single_bit(sample_count),
               "{} samples", sample_count);
    return static_cast<vk::SampleCountFlagBits>(sample_count);
}

[[nodiscard]] vk::UniqueShaderModule CreateModule(vk::Device device, std::span<const u32> spirv) {
    return vk::UniqueShaderModule{Vulkan::CompileSPV(spirv, device), device};
}

[[nodiscard]] vk::PipelineShaderStageCreateInfo MakeStageCI(vk::ShaderStageFlagBits stage_bit,
                                                              vk::ShaderModule mod) noexcept {
    return vk::PipelineShaderStageCreateInfo{
        .stage = stage_bit,
        .module = mod,
        .pName = "main",
    };
}

[[nodiscard]] vk::PipelineDepthStencilStateCreateInfo MakeBlitDepthState(bool is_depth) noexcept {
    vk::PipelineDepthStencilStateCreateInfo depth{};
    depth.depthTestEnable = is_depth ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable = is_depth ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = vk::CompareOp::eAlways;
    return depth;
}

[[nodiscard]] vk::PipelineColorBlendStateCreateInfo MakeBlitBlendState(
    bool is_depth, const vk::PipelineColorBlendAttachmentState* attachment) noexcept {
    vk::PipelineColorBlendStateCreateInfo blend{};
    if (!is_depth) {
        blend.attachmentCount = 1u;
        blend.pAttachments = attachment;
    }
    return blend;
}

[[nodiscard]] vk::UniquePipeline BuildBlitPipeline(vk::Device device, vk::PipelineLayout layout,
                                                   vk::ShaderModule vs, vk::ShaderModule fs,
                                                   u32 samples, vk::Format format, bool is_depth) {
    const std::array stages{
        MakeStageCI(vk::ShaderStageFlagBits::eVertex, vs),
        MakeStageCI(vk::ShaderStageFlagBits::eFragment, fs),
    };

    vk::PipelineRenderingCreateInfo rendering{};
    if (is_depth) {
        rendering.depthAttachmentFormat = format;
    } else {
        rendering.colorAttachmentCount = 1u;
        rendering.pColorAttachmentFormats = &format;
    }

    const vk::PipelineVertexInputStateCreateInfo vertex_input{};
    vk::PipelineInputAssemblyStateCreateInfo assembly{};
    assembly.topology = vk::PrimitiveTopology::eTriangleList;
    const vk::PipelineViewportStateCreateInfo viewport{};
    vk::PipelineRasterizationStateCreateInfo raster{};
    raster.lineWidth = 1.0f;
    vk::PipelineMultisampleStateCreateInfo msaa{};
    msaa.rasterizationSamples = ToSampleCount(samples);

    const vk::PipelineDepthStencilStateCreateInfo depth = MakeBlitDepthState(is_depth);
    vk::PipelineColorBlendAttachmentState attach_blend{};
    attach_blend.colorWriteMask =
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    const vk::PipelineColorBlendStateCreateInfo blend = MakeBlitBlendState(is_depth, &attach_blend);

    const std::array dyn_states{
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
    };
    vk::PipelineDynamicStateCreateInfo dyn{};
    dyn.dynamicStateCount = static_cast<u32>(dyn_states.size());
    dyn.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo info{};
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pDynamicState = &dyn;
    info.pStages = stages.data();
    info.stageCount = static_cast<u32>(stages.size());
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pNext = &rendering;
    info.pMultisampleState = &msaa;
    info.pColorBlendState = &blend;
    info.pDepthStencilState = &depth;
    info.layout = layout;

    auto [res, pipe] = device.createGraphicsPipelineUnique(VK_NULL_HANDLE, info);
    ASSERT_MSG(res == vk::Result::eSuccess, "blitter pipeline: {}", vk::to_string(res));
    return std::move(pipe);
}

} // namespace

ImageBlitter::ImageBlitter(const Vulkan::Instance& vk_instance, Vulkan::Scheduler& sched)
    : instance{vk_instance}, scheduler{sched} {
    const vk::Device dev = instance.GetDevice();
    vertex = CreateModule(dev, FULLSCREEN_VERT);
    depth_from_color = CreateModule(dev, DEPTH_FROM_COLOR_FRAG);
    copy = CreateModule(dev, TEXEL_COPY_FRAG);
    copy_msaa = CreateModule(dev, TEXEL_COPY_MSAA_FRAG);

    const vk::DescriptorSetLayoutBinding tex_binding{
        .binding = 0u,
        .descriptorType = vk::DescriptorType::eSampledImage,
        .descriptorCount = 1u,
        .stageFlags = vk::ShaderStageFlagBits::eFragment,
    };
    const vk::DescriptorSetLayoutCreateInfo dsl_ci{
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = 1u,
        .pBindings = &tex_binding,
    };
    set_layout = Vulkan::Check(dev.createDescriptorSetLayoutUnique(dsl_ci));

    const vk::DescriptorSetLayout raw_dsl = *set_layout;
    const vk::PipelineLayoutCreateInfo pl_ci{
        .setLayoutCount = 1u,
        .pSetLayouts = &raw_dsl,
    };
    pipeline_layout = Vulkan::Check(dev.createPipelineLayoutUnique(pl_ci));
    Vulkan::SetObjectName(dev, *pipeline_layout, "blitter layout");
}

ImageBlitter::~ImageBlitter() = default;

vk::Pipeline ImageBlitter::GetPipeline(Kind kind, u32 num_samples, vk::Format format) {
    for (const auto& cached : pipelines) {
        if (cached.kind == kind && cached.num_samples == num_samples && cached.format == format) {
            return *cached.pipeline;
        }
    }
    const bool depth_mode = (kind == Kind::DepthFromColor);
    const vk::ShaderModule frag_mod =
        depth_mode ? *depth_from_color : (kind == Kind::CopyMsaa ? *copy_msaa : *copy);
    auto built = BuildBlitPipeline(instance.GetDevice(), *pipeline_layout, *vertex, frag_mod,
                                   num_samples, format, depth_mode);
    Vulkan::SetObjectName(instance.GetDevice(), *built, "blit {} to {} samples",
                          depth_mode ? "color as depth" : "texels", num_samples);
    const vk::Pipeline raw = *built;
    pipelines.push_back(Pipeline{kind, num_samples, format, std::move(built)});
    return raw;
}

vk::ImageView ImageBlitter::View(vk::Image image, vk::Format format, vk::ImageAspectFlags aspect,
                                 vk::ImageUsageFlags usage) {
    vk::ImageViewUsageCreateInfo usage_ext{};
    usage_ext.usage = usage;
    vk::ImageViewCreateInfo view_ci{};
    view_ci.subresourceRange = vk::ImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};
    view_ci.format = format;
    view_ci.viewType = vk::ImageViewType::e2D;
    view_ci.image = image;
    view_ci.pNext = &usage_ext;

    const auto [res, handle] = instance.GetDevice().createImageView(view_ci);
    ASSERT_MSG(res == vk::Result::eSuccess, "blitter view: {}", vk::to_string(res));
    return handle;
}

void ImageBlitter::Draw(vk::Pipeline pipeline, vk::ImageView source_view, u32 width, u32 height) {
    const vk::CommandBuffer cmd = scheduler.CommandBuffer();
    const Vulkan::Breadcrumbs::Scope crumb{cmd, scheduler.CrumbStream(), "image blit"};

    const vk::DescriptorImageInfo img_desc{
        {}, source_view, vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::WriteDescriptorSet push_write{};
    push_write.pImageInfo = &img_desc;
    push_write.descriptorType = vk::DescriptorType::eSampledImage;
    push_write.descriptorCount = 1u;
    push_write.dstBinding = 0u;
    cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, *pipeline_layout, 0u, push_write);

    const vk::Rect2D scissor_rect{{0, 0}, {width, height}};
    const vk::Viewport viewport_box{0.0f, 0.0f, static_cast<float>(width),
                                    static_cast<float>(height), 0.0f, 1.0f};
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
    cmd.setViewportWithCount(viewport_box);
    cmd.setScissorWithCount(scissor_rect);
    if (Vulkan::DynCheck::Enabled()) {
        Vulkan::DynCheck::Set(cmd, {scissor_rect}, "blitter");
        Vulkan::DynCheck::SetViewports(cmd, {viewport_box}, "blitter");
    }
    cmd.draw(3u, 1u, 0u, 0u);
    scheduler.EndRendering();
    scheduler.InvalidateCommandDedup();
    scheduler.GetDynamicState().Invalidate();
}

void ImageBlitter::ColorAsMsDepth(u32 width, u32 height, u32 num_samples, vk::Format src_format,
                                  vk::Format dst_format, vk::Image source, vk::Image dest) {
    const vk::ImageView src_v =
        View(source, src_format, vk::ImageAspectFlagBits::eColor, vk::ImageUsageFlagBits::eSampled);
    const vk::ImageView dst_v = View(dest, dst_format, vk::ImageAspectFlagBits::eDepth,
                                     vk::ImageUsageFlagBits::eDepthStencilAttachment);
    scheduler.DeferOperation([dev = instance.GetDevice(), src_v, dst_v] {
        dev.destroyImageView(dst_v);
        dev.destroyImageView(src_v);
    });
    Vulkan::RenderState state{};
    state.num_layers = 1u;
    state.height = height;
    state.width = width;
    state.depth_stencil_attachment.depth_clear = true;
    state.depth_stencil_attachment.has_depth = true;
    state.depth_stencil_attachment.image_layout = vk::ImageLayout::eDepthAttachmentOptimal;
    state.depth_stencil_attachment.image_view = dst_v;
    scheduler.BeginRendering(state);
    Draw(GetPipeline(Kind::DepthFromColor, num_samples, dst_format), src_v, width, height);
}

void ImageBlitter::CopyMsImage(u32 width, u32 height, u32 num_samples, vk::Format format,
                               bool src_msaa, vk::Image source, vk::Image dest) {
    const vk::ImageView src_v =
        View(source, format, vk::ImageAspectFlagBits::eColor, vk::ImageUsageFlagBits::eSampled);
    const vk::ImageView dst_v =
        View(dest, format, vk::ImageAspectFlagBits::eColor, vk::ImageUsageFlagBits::eColorAttachment);
    scheduler.DeferOperation([dev = instance.GetDevice(), src_v, dst_v] {
        dev.destroyImageView(dst_v);
        dev.destroyImageView(src_v);
    });
    Vulkan::RenderState state{};
    state.num_layers = 1u;
    state.height = height;
    state.width = width;
    state.num_color_attachments = 1u;
    state.color_attachments[0].is_clear = true;
    state.color_attachments[0].image_layout = vk::ImageLayout::eColorAttachmentOptimal;
    state.color_attachments[0].image_view = dst_v;
    scheduler.BeginRendering(state);
    Draw(GetPipeline(src_msaa ? Kind::CopyMsaa : Kind::Copy, num_samples, format), src_v, width,
         height);
}

} // namespace VideoCore
