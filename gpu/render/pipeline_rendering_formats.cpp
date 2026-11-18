// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_rendering_formats.h"

#include <algorithm>

#include "common/logging/log.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline.h"
#include "vulkan/instance.h"

namespace Vulkan {

vk::PipelineRenderingCreateInfo PipelineRenderingFormats::PipelineCreateInfo() const noexcept {
    vk::PipelineRenderingCreateInfo info{};
    info.pNext = mixed_depth_samples ? &sample_counts : nullptr;
    info.colorAttachmentCount = num_color_attachments;
    info.pColorAttachmentFormats = color_formats.data();
    info.depthAttachmentFormat = depth_format;
    info.stencilAttachmentFormat = stencil_format;
    return info;
}

vk::CommandBufferInheritanceRenderingInfo
PipelineRenderingFormats::InheritanceRenderingInfo(vk::RenderingFlags flags) const noexcept {
    vk::CommandBufferInheritanceRenderingInfo info{};
    info.pNext = mixed_depth_samples ? &sample_counts : nullptr;
    info.flags = flags;
    info.colorAttachmentCount = num_color_attachments;
    info.pColorAttachmentFormats = color_formats.data();
    info.depthAttachmentFormat = depth_format;
    info.stencilAttachmentFormat = stencil_format;
    info.rasterizationSamples = rasterization_samples;
    return info;
}

void FillPipelineRenderingFormats(const Instance& instance, const GraphicsPipelineKey& key,
                                  PipelineRenderingFormats& out) {
    FillPipelineRenderingFormatsImpl(instance, key, out);
}

} // namespace Vulkan
