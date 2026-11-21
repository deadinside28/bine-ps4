// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_PASS_TRACE: the render pass description behind the GPU-hang report (pass_trace.h).
#include "render/pass_trace.h"

#include "render/scheduler.h"
#include "textures/texture_view_trace.h"

namespace Vulkan::GameVkPassTrace {

namespace {

void FillAttachment(Breadcrumbs::PassAttachmentTrace& bine_out, vk::ImageView bine_view,
                    vk::ImageLayout bine_layout, vk::AttachmentLoadOp bine_load,
                    vk::AttachmentStoreOp bine_store,
                    vk::AttachmentLoadOp bine_stencilLoad) noexcept {
    bine_out.view = u64(static_cast<VkImageView>(bine_view));
    bine_out.layout = u32(bine_layout);
    bine_out.load = u8(bine_load);
    bine_out.store = u8(bine_store);
    bine_out.stencil_load = u8(bine_stencilLoad);
    const VideoCore::TextureViewTrace::Lookup lookup =
        VideoCore::TextureViewTrace::LookupView(bine_out.view);
    bine_out.known = lookup.known;
    bine_out.freed = lookup.freed;
    bine_out.reused = lookup.reused;
    if (!lookup.known) {
        return;
    }
    const auto& info = lookup.info;
    bine_out.address = info.address;
    bine_out.image_uid = info.image_uid;
    bine_out.guest_size = info.guest_size;
    bine_out.format = info.format;
    bine_out.width = info.width;
    bine_out.height = info.height;
    bine_out.depth = info.depth;
    bine_out.usage = info.usage;
    bine_out.samples = u16(info.samples);
    bine_out.htile = info.htile;
    bine_out.cmask = info.cmask;
    bine_out.fmask = info.fmask;
    bine_out.created_pass = info.created_pass;
    bine_out.freed_pass = 0;
}

} // namespace

bool Enabled() noexcept {
    return VideoCore::TextureViewTrace::Enabled();
}

void Describe(const RenderState& bine_state, bool bine_resume, bool bine_mixed,
              bool bine_secondaryContents, Breadcrumbs::PassTrace& bine_out) noexcept {
    VideoCore::TextureViewTrace::NextPass();
    bine_out = {};
    bine_out.pass_tick = VideoCore::TextureViewTrace::CurrentPass();
    bine_out.width = bine_state.width;
    bine_out.height = bine_state.height;
    bine_out.layers = bine_state.num_layers;
    bine_out.num_colors = u8(std::min<u32>(bine_state.num_color_attachments, 8));
    bine_out.resumed = bine_resume;
    bine_out.mixed = bine_mixed;
    bine_out.secondary_contents = bine_secondaryContents;
    // The pass consumes its clears when it begins; a cut's resume loads (scheduler.cpp's `load`).
    const auto load = [bine_resume](bool bine_clear) {
        return bine_clear && !bine_resume ? vk::AttachmentLoadOp::eClear
                                          : vk::AttachmentLoadOp::eLoad;
    };
    for (u32 i = 0; i < bine_out.num_colors; ++i) {
        const RenderAttachment& color = bine_state.color_attachments[i];
        FillAttachment(bine_out.colors[i], color.image_view, color.image_layout,
                       load(color.is_clear), vk::AttachmentStoreOp::eStore,
                       vk::AttachmentLoadOp::eNone);
    }
    const RenderAttachment& ds = bine_state.depth_stencil_attachment;
    const vk::AttachmentLoadOp depth_load =
        ds.has_depth ? load(ds.depth_clear) : vk::AttachmentLoadOp::eNone;
    const vk::AttachmentLoadOp stencil_load =
        ds.has_stencil ? load(ds.stencil_clear) : vk::AttachmentLoadOp::eNone;
    FillAttachment(bine_out.depth, ds.image_view, ds.image_layout, depth_load,
                   vk::AttachmentStoreOp::eStore, stencil_load);
}

} // namespace Vulkan::GameVkPassTrace
