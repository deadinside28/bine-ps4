// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter delegating MSAA/depth `ImageBlitter` pipelines & draws to
// `BineCore` via `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/blitter.h"

#include "common/assert.h"
#include "render/scheduler.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

} // namespace

ImageBlitter::ImageBlitter(const Vulkan::Instance& vk_instance, Vulkan::Scheduler& sched)
    : scheduler_{sched}, api_{RequireResourcesApi()} {
    const int32_t rc = api_->blitter_create(vk_instance.AbiHandle(), &handle_);
    ASSERT_MSG(rc == 0 && handle_ != nullptr, "blitter_create failed ({})", rc);
}

ImageBlitter::~ImageBlitter() {
    if (api_ != nullptr && handle_ != nullptr) {
        api_->blitter_destroy(handle_);
        handle_ = nullptr;
    }
}

void ImageBlitter::ExecuteDraw(uint32_t blit_kind, u32 num_samples, vk::Format target_format,
                               BineGpuVkImageView src_view, u32 width, u32 height) {
    const vk::CommandBuffer cmd = scheduler_.CommandBuffer();
    const Vulkan::Breadcrumbs::Scope crumb{cmd, scheduler_.CrumbStream(), "image blit"};
    const int32_t rc = api_->blitter_record_draw(
        handle_, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), blit_kind,
        num_samples, static_cast<uint32_t>(target_format), src_view, width, height);
    ASSERT_MSG(rc == 0, "blitter_record_draw failed ({})", rc);

    if (Vulkan::DynCheck::Enabled()) {
        const vk::Rect2D scissor_rect{{0, 0}, {width, height}};
        const vk::Viewport viewport_box{0.0f, 0.0f, static_cast<float>(width),
                                        static_cast<float>(height), 0.0f, 1.0f};
        Vulkan::DynCheck::Set(cmd, {scissor_rect}, "blitter");
        Vulkan::DynCheck::SetViewports(cmd, {viewport_box}, "blitter");
    }
    scheduler_.EndRendering();
    scheduler_.InvalidateCommandDedup();
    scheduler_.GetDynamicState().Invalidate();
}

void ImageBlitter::ColorAsMsDepth(u32 width, u32 height, u32 num_samples, vk::Format src_format,
                                  vk::Format dst_format, vk::Image source, vk::Image dest) {
    BineGpuVkImageView src_v = nullptr;
    BineGpuVkImageView dst_v = nullptr;
    ASSERT(api_->blitter_create_temp_view(
               handle_, static_cast<BineGpuVkImage>(static_cast<VkImage>(source)),
               static_cast<uint32_t>(src_format), VK_IMAGE_ASPECT_COLOR_BIT,
               VK_IMAGE_USAGE_SAMPLED_BIT, &src_v) == 0);
    ASSERT(api_->blitter_create_temp_view(
               handle_, static_cast<BineGpuVkImage>(static_cast<VkImage>(dest)),
               static_cast<uint32_t>(dst_format), VK_IMAGE_ASPECT_DEPTH_BIT,
               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &dst_v) == 0);

    const BineGpuResourcesApi* api = api_;
    const BineGpuBlitterHandle h = handle_;
    scheduler_.DeferOperation([api, h, src_v, dst_v] {
        api->blitter_destroy_temp_view(h, dst_v);
        api->blitter_destroy_temp_view(h, src_v);
    });

    Vulkan::RenderState state{};
    state.num_layers = 1u;
    state.height = height;
    state.width = width;
    state.depth_stencil_attachment.depth_clear = true;
    state.depth_stencil_attachment.has_depth = true;
    state.depth_stencil_attachment.image_layout = vk::ImageLayout::eDepthAttachmentOptimal;
    state.depth_stencil_attachment.image_view = vk::ImageView{static_cast<VkImageView>(dst_v)};
    scheduler_.BeginRendering(state);
    ExecuteDraw(BINE_GPU_BLIT_DEPTH_FROM_COLOR, num_samples, dst_format, src_v, width, height);
}

void ImageBlitter::CopyMsImage(u32 width, u32 height, u32 num_samples, vk::Format format,
                               bool src_msaa, vk::Image source, vk::Image dest) {
    BineGpuVkImageView src_v = nullptr;
    BineGpuVkImageView dst_v = nullptr;
    ASSERT(api_->blitter_create_temp_view(
               handle_, static_cast<BineGpuVkImage>(static_cast<VkImage>(source)),
               static_cast<uint32_t>(format), VK_IMAGE_ASPECT_COLOR_BIT,
               VK_IMAGE_USAGE_SAMPLED_BIT, &src_v) == 0);
    ASSERT(api_->blitter_create_temp_view(
               handle_, static_cast<BineGpuVkImage>(static_cast<VkImage>(dest)),
               static_cast<uint32_t>(format), VK_IMAGE_ASPECT_COLOR_BIT,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &dst_v) == 0);

    const BineGpuResourcesApi* api = api_;
    const BineGpuBlitterHandle h = handle_;
    scheduler_.DeferOperation([api, h, src_v, dst_v] {
        api->blitter_destroy_temp_view(h, dst_v);
        api->blitter_destroy_temp_view(h, src_v);
    });

    Vulkan::RenderState state{};
    state.num_layers = 1u;
    state.height = height;
    state.width = width;
    state.num_color_attachments = 1u;
    state.color_attachments[0].is_clear = true;
    state.color_attachments[0].image_layout = vk::ImageLayout::eColorAttachmentOptimal;
    state.color_attachments[0].image_view = vk::ImageView{static_cast<VkImageView>(dst_v)};
    scheduler_.BeginRendering(state);
    ExecuteDraw(src_msaa ? BINE_GPU_BLIT_COPY_MSAA : BINE_GPU_BLIT_COPY, num_samples, format,
                src_v, width, height);
}

} // namespace VideoCore
