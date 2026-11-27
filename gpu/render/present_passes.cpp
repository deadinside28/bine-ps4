// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/present_passes.h"

#include <array>

#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

#include "bbgpu/shaders/fullscreen_vert.h"
#include "bbgpu/shaders/present_encode_frag.h"

namespace Vulkan {

namespace {

vk::UniqueSampler MakeLinearSampler(vk::Device device) {
    vk::SamplerCreateInfo info{};
    info.magFilter = vk::Filter::eLinear;
    info.minFilter = vk::Filter::eLinear;
    info.mipmapMode = vk::SamplerMipmapMode::eNearest;
    info.addressModeU = vk::SamplerAddressMode::eClampToEdge;
    info.addressModeV = vk::SamplerAddressMode::eClampToEdge;
    info.addressModeW = vk::SamplerAddressMode::eClampToEdge;
    info.maxAnisotropy = 1.0f;
    info.minLod = -1000.0f;
    info.maxLod = 1000.0f;
    return Check<"create present sampler">(device.createSamplerUnique(info));
}

} // namespace

EncodePass::EncodePass(vk::Device device, vk::Format output_format)
    : sampler{MakeLinearSampler(device)} {
    vk::DescriptorSetLayoutBinding sampler_binding{};
    sampler_binding.binding = 0;
    sampler_binding.descriptorType = vk::DescriptorType::eCombinedImageSampler;
    sampler_binding.descriptorCount = 1;
    sampler_binding.stageFlags = vk::ShaderStageFlagBits::eFragment;

    vk::DescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_info.bindingCount = 1;
    dsl_info.pBindings = &sampler_binding;
    set_layout = Check<"create encode set layout">(device.createDescriptorSetLayoutUnique(dsl_info));

    vk::PushConstantRange pc_range{};
    pc_range.stageFlags = vk::ShaderStageFlagBits::eFragment;
    pc_range.size = sizeof(Settings);
    const vk::DescriptorSetLayout raw_set = *set_layout;
    vk::PipelineLayoutCreateInfo pl_info{};
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &raw_set;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pc_range;
    layout = Check<"create encode layout">(device.createPipelineLayoutUnique(pl_info));

    const vk::ShaderModule vs_mod = CompileSPV(FULLSCREEN_VERT, device);
    const vk::ShaderModule fs_mod = CompileSPV(PRESENT_ENCODE_FRAG, device);
    ASSERT_MSG(vs_mod && fs_mod, "encode pass shaders did not compile");

    std::array<vk::PipelineShaderStageCreateInfo, 2> stages{};
    stages[0].stage = vk::ShaderStageFlagBits::eVertex;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].stage = vk::ShaderStageFlagBits::eFragment;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    vk::PipelineRenderingCreateInfo rendering_ci{};
    rendering_ci.colorAttachmentCount = 1;
    rendering_ci.pColorAttachmentFormats = &output_format;

    vk::PipelineVertexInputStateCreateInfo vi_ci{};
    vk::PipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.topology = vk::PrimitiveTopology::eTriangleList;

    vk::PipelineViewportStateCreateInfo vp_ci{};
    vp_ci.viewportCount = 1;
    vp_ci.scissorCount = 1;

    vk::PipelineRasterizationStateCreateInfo rs_ci{};
    rs_ci.lineWidth = 1.0f;

    vk::PipelineMultisampleStateCreateInfo ms_ci{};
    ms_ci.rasterizationSamples = vk::SampleCountFlagBits::e1;

    vk::PipelineColorBlendAttachmentState cb_att{};
    cb_att.colorWriteMask = vk::ColorComponentFlagBits::eA | vk::ColorComponentFlagBits::eB |
                            vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eR;
    vk::PipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.pAttachments = &cb_att;
    cb_ci.attachmentCount = 1;

    const std::array<vk::DynamicState, 2> dyn_states{
        vk::DynamicState::eScissor,
        vk::DynamicState::eViewport,
    };
    vk::PipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.pDynamicStates = dyn_states.data();
    dyn_ci.dynamicStateCount = static_cast<u32>(dyn_states.size());

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &rendering_ci;
    gp_info.stageCount = u32(stages.size());
    gp_info.pStages = stages.data();
    gp_info.pVertexInputState = &vi_ci;
    gp_info.pInputAssemblyState = &ia_ci;
    gp_info.pViewportState = &vp_ci;
    gp_info.pRasterizationState = &rs_ci;
    gp_info.pMultisampleState = &ms_ci;
    gp_info.pColorBlendState = &cb_ci;
    gp_info.pDynamicState = &dyn_ci;
    gp_info.layout = *layout;

    pipeline = Check<"create encode pipeline">(device.createGraphicsPipelineUnique({}, gp_info));
    device.destroyShaderModule(vs_mod);
    device.destroyShaderModule(fs_mod);
    SetObjectName(device, *pipeline, "present encode");
}

EncodePass::~EncodePass() = default;

void EncodePass::Render(vk::CommandBuffer cmdbuf, vk::ImageView input, vk::ImageView output,
                        vk::Extent2D output_size, const Settings& settings) {
    vk::Viewport vp{};
    vp.width = static_cast<float>(output_size.width);
    vp.height = static_cast<float>(output_size.height);
    vp.maxDepth = 1.0f;
    vk::Rect2D scissor{{0, 0}, output_size};

    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
    cmdbuf.setViewport(0, vp);
    cmdbuf.setScissor(0, scissor);

    vk::DescriptorImageInfo img_info{};
    img_info.sampler = *sampler;
    img_info.imageView = input;
    img_info.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
    vk::WriteDescriptorSet desc_write{};
    desc_write.dstBinding = 0;
    desc_write.descriptorCount = 1;
    desc_write.descriptorType = vk::DescriptorType::eCombinedImageSampler;
    desc_write.pImageInfo = &img_info;
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, *layout, 0, desc_write);
    cmdbuf.pushConstants(*layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(Settings),
                         &settings);

    vk::RenderingAttachmentInfo color_att{};
    color_att.imageView = output;
    color_att.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
    color_att.loadOp = vk::AttachmentLoadOp::eDontCare;
    color_att.storeOp = vk::AttachmentStoreOp::eStore;
    vk::RenderingInfo render_info{};
    render_info.renderArea = scissor;
    render_info.layerCount = 1;
    render_info.colorAttachmentCount = 1;
    render_info.pColorAttachments = &color_att;
    cmdbuf.beginRendering(render_info);
    cmdbuf.draw(3, 1, 0, 0);
    cmdbuf.endRendering();
}

} // namespace Vulkan
