// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "textures/image_view.h"

#include "vulkan/instance.h"
#include "textures/texture_view_trace.h"
#include "textures/image.h"
#include "shader/resource.h"
#include "render/gcn_to_vk.h"
#include "common/logging/log.h"

#include <utility>
#include <cstdint>
#include <bit>
#include <array>
#include <algorithm>

namespace VideoCore {

namespace {

namespace GcnVk = Vulkan::GcnToVk;

[[nodiscard]] vk::ImageViewType TranslateViewType(Gcn::ImageType kind) {
    using Gcn::ImageType;
    struct Entry {
        ImageType gcn;
        vk::ImageViewType vk;
    };
    static constexpr std::array kViewMap{
        Entry{ImageType::Color1D, vk::ImageViewType::e1D},
        Entry{ImageType::Color1DArray, vk::ImageViewType::e1DArray},
        Entry{ImageType::Color2D, vk::ImageViewType::e2D},
        Entry{ImageType::Color2DMsaa, vk::ImageViewType::e2D},
        Entry{ImageType::Color2DArray, vk::ImageViewType::e2DArray},
        Entry{ImageType::Color3D, vk::ImageViewType::e3D},
    };
    for (const auto& entry : kViewMap) {
        if (entry.gcn == kind) {
            return entry.vk;
        }
    }
    UNREACHABLE_MSG("view of image type {}", static_cast<u64>(kind));
}

[[nodiscard]] bool CheckViewCompatibility(Gcn::ImageType view_kind,
                                          Gcn::ImageType img_kind) noexcept {
    using Gcn::ImageType;
    if (view_kind == ImageType::Color1D || view_kind == ImageType::Color1DArray) {
        return img_kind == ImageType::Color1D;
    }
    if (view_kind == ImageType::Color3D) {
        return img_kind == ImageType::Color3D;
    }
    if (view_kind == ImageType::Color2D || view_kind == ImageType::Color2DArray ||
        view_kind == ImageType::Color2DMsaa || view_kind == ImageType::Color2DMsaaArray) {
        return img_kind == ImageType::Color2D || img_kind == ImageType::Color3D;
    }
    return false;
}

[[nodiscard]] constexpr Gcn::ImageType SliceCountToViewType(u32 slice_count) noexcept {
    return slice_count > 1 ? Gcn::ImageType::Color2DArray : Gcn::ImageType::Color2D;
}

[[nodiscard]] u64 ViewHandleU64(vk::ImageView handle) noexcept {
    return static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkImageView>(handle)));
}

struct ResolvedViewFormat {
    vk::Format format;
    vk::ImageAspectFlags aspect;
};

[[nodiscard]] ResolvedViewFormat ResolveAspectAndFormat(const Image& image, vk::Format requested) {
    vk::ImageAspectFlags aspect = image.aspect_mask;
    vk::Format fmt = requested;
    if ((image.aspect_mask & vk::ImageAspectFlagBits::eDepth) &&
        GcnVk::IsFormatDepthCompatible(fmt)) {
        return {image.info.pixel_format, vk::ImageAspectFlagBits::eDepth};
    }
    if ((image.aspect_mask & vk::ImageAspectFlagBits::eStencil) &&
        GcnVk::IsFormatStencilCompatible(fmt)) {
        return {image.info.pixel_format, vk::ImageAspectFlagBits::eStencil};
    }
    return {fmt, aspect};
}

void RecordViewTrace(vk::ImageView handle, const Image& image, vk::Format actual_format) {
    if (!TextureViewTrace::Enabled()) {
        return;
    }
    TextureViewTrace::RegisterView(TextureViewTrace::ViewInfo{
        .view = ViewHandleU64(handle),
        .image_uid = image.image_uid,
        .address = image.info.guest_address,
        .htile = image.info.meta_info.htile_addr,
        .cmask = image.info.meta_info.cmask_addr,
        .fmask = image.info.meta_info.fmask_addr,
        .guest_size = image.info.guest_size,
        .format = static_cast<u32>(actual_format),
        .width = image.info.size.width,
        .height = image.info.size.height,
        .depth = image.info.size.depth,
        .usage = static_cast<u32>(image.usage_flags),
        .samples = image.info.num_samples,
        .created_pass = TextureViewTrace::CurrentPass(),
    });
}

[[nodiscard]] vk::ImageSubresourceRange MakeViewSubresourceRange(
    vk::ImageAspectFlags aspect, const SubresourceRange& range) noexcept {
    vk::ImageSubresourceRange out{};
    out.levelCount = range.extent.levels;
    out.baseMipLevel = range.base.level;
    out.layerCount = range.extent.layers;
    out.baseArrayLayer = range.base.layer;
    out.aspectMask = aspect;
    return out;
}

[[nodiscard]] vk::UniqueImageView BuildUniqueImageView(vk::Device dev, vk::Format format,
                                                       vk::ImageAspectFlags aspect,
                                                       const Image& target_image,
                                                       const ImageViewInfo& info,
                                                       const void* pnext) {
    vk::ImageViewCreateInfo create_info{};
    create_info.pNext = pnext;
    create_info.format = format;
    create_info.viewType = TranslateViewType(info.type);
    create_info.image = target_image.GetImage();
    create_info.components = info.mapping;
    create_info.subresourceRange = MakeViewSubresourceRange(aspect, info.range);
    auto [res, handle] = dev.createImageViewUnique(create_info);
    ASSERT_MSG(res == vk::Result::eSuccess, "image view: {}", vk::to_string(res));
    return std::move(handle);
}

} // namespace

ImageViewInfo::ImageViewInfo(const Gcn::DepthBuffer& depth_buf, Gcn::DepthView depth_view,
                             Gcn::DepthControl depth_ctrl) {
    const u32 base_layer = depth_view.slice_start;
    const u32 layer_count = depth_view.NumSlices() - base_layer;
    range.base.layer = base_layer;
    range.extent.layers = layer_count;
    type = SliceCountToViewType(layer_count);
    is_storage = depth_ctrl.depth_write_enable;
    format = GcnVk::DepthFormat(depth_buf.z_info.format, depth_buf.stencil_info.format);
}

ImageViewInfo::ImageViewInfo(const Gcn::ColorBuffer& color_buf) noexcept {
    const u32 base_layer = color_buf.BaseSlice();
    const u32 layer_count = color_buf.NumSlices() - base_layer;
    range.base.layer = base_layer;
    range.extent.layers = layer_count;
    type = SliceCountToViewType(layer_count);
    format = GcnVk::SurfaceFormat(color_buf.GetDataFmt(), color_buf.GetNumberFmt());
}

ImageViewInfo::ImageViewInfo(const Gcn::Image& gcn_image,
                             const Shader::ImageResource& binding_desc) noexcept
    : is_storage{binding_desc.is_written} {
    auto num_fmt = gcn_image.GetNumberFmt();
    if (is_storage && num_fmt == Gcn::NumberFormat::Srgb) {
        num_fmt = Gcn::NumberFormat::Unorm;
    }
    vk::Format fmt = GcnVk::SurfaceFormat(gcn_image.GetDataFmt(), num_fmt);
    if (binding_desc.is_depth) {
        fmt = GcnVk::PromoteFormatToDepth(fmt);
    }
    format = fmt;
    type = gcn_image.GetViewType(binding_desc.is_array);
    min_lod = static_cast<u32>(gcn_image.min_lod);
    const u32 max_base = gcn_image.NumLayers() - 1;
    range.base.layer = std::min<u32>(gcn_image.base_array, max_base);
    range.base.level = gcn_image.base_level;
    range.extent.layers = gcn_image.NumViewLayers(binding_desc.is_array);
    range.extent.levels = gcn_image.NumViewLevels(binding_desc.is_array);
    if (!is_storage) {
        mapping = GcnVk::ComponentMapping(gcn_image.DstSelect());
    }
}

ImageView::ImageView(const Vulkan::Instance& vk_instance, const ImageViewInfo& view_info,
                     const Image& target_image)
    : info{view_info} {
    if (!CheckViewCompatibility(info.type, target_image.info.type)) {
        LOG_ERROR(Render_Vulkan, "image view type {} does not fit image type {}",
                  static_cast<u64>(info.type), static_cast<u64>(target_image.info.type));
    }

    const vk::ImageUsageFlags view_usage = [&] {
        const vk::ImageUsageFlags raw = target_image.GetViewUsage();
        return info.is_storage ? raw : (raw & ~vk::ImageUsageFlagBits::eStorage);
    }();
    vk::ImageViewMinLodCreateInfoEXT min_lod_ext{};
    const bool has_min_lod = info.min_lod != 0 && vk_instance.IsImageViewMinLodSupported();
    if (has_min_lod) {
        const u32 highest_mip = info.range.base.level + info.range.extent.levels - 1;
        min_lod_ext.minLod =
            std::min(static_cast<float>(info.min_lod) * (1.0f / 256.0f),
                     static_cast<float>(highest_mip));
    }
    vk::ImageViewUsageCreateInfo usage_ext{};
    usage_ext.pNext = has_min_lod ? &min_lod_ext : nullptr;
    usage_ext.usage = view_usage;

    const auto [fmt, aspect] = ResolveAspectAndFormat(target_image, info.format);
    const vk::Format supported_fmt =
        vk_instance.GetSupportedFormat(fmt, target_image.GetViewFormatFeatures());

    image_view = BuildUniqueImageView(vk_instance.GetDevice(), supported_fmt, aspect, target_image,
                                      info, &usage_ext);

    RecordViewTrace(*image_view, target_image, supported_fmt);

    const char* aspect_tag = (aspect & vk::ImageAspectFlagBits::eDepth)     ? "depth"
                             : (aspect & vk::ImageAspectFlagBits::eStencil) ? "stencil"
                                                                            : "color";
    const u32 mip_end = info.range.base.level + info.range.extent.levels - 1u;
    const u32 layer_end = info.range.base.layer + info.range.extent.layers - 1u;
    const std::string debug_name = fmt::format(
        "view {}x{}x{} {:#x}+{:#x} levels {}..{} layers {}..{} {}",
        target_image.info.size.width, target_image.info.size.height, target_image.info.size.depth,
        target_image.info.guest_address, target_image.info.guest_size, info.range.base.level,
        mip_end, info.range.base.layer, layer_end, aspect_tag);
    Vulkan::SetObjectName(vk_instance.GetDevice(), *image_view, "{}", debug_name);
}

ImageView::~ImageView() {
    TextureViewTrace::UnregisterView(ViewHandleU64(image_view.get()));
}

} // namespace VideoCore
