// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter translating PS4 GCN view descriptors into
// `bine-sdk/include/bine/gpu_resources_abi.h` `BineGpuImageViewConfig`.
#include "textures/image_view.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "render/gcn_to_vk.h"
#include "shader/resource.h"
#include "textures/image.h"
#include "textures/texture_view_trace.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

namespace GcnVk = Vulkan::GcnToVk;

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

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
    : info{view_info}, api_{RequireResourcesApi()} {
    if (!CheckViewCompatibility(info.type, target_image.info.type)) {
        LOG_ERROR(Render_Vulkan, "image view type {} does not fit image type {}",
                  static_cast<u64>(info.type), static_cast<u64>(target_image.info.type));
    }

    const auto [fmt, aspect] = ResolveAspectAndFormat(target_image, info.format);
    const char* aspect_tag = (aspect & vk::ImageAspectFlagBits::eDepth)     ? "depth"
                             : (aspect & vk::ImageAspectFlagBits::eStencil) ? "stencil"
                                                                            : "color";
    const std::string debug_label = fmt::format(
        "view {}x{}x{} ({}) {:#x}:{:#x} [{}:{} {}:{}]", target_image.info.size.width,
        target_image.info.size.height, target_image.info.size.depth, aspect_tag,
        target_image.info.guest_address, target_image.info.guest_size, info.range.base.level,
        info.range.base.level + info.range.extent.levels - 1, info.range.base.layer,
        info.range.base.layer + info.range.extent.layers - 1);

    BineGpuImageViewConfig cfg{};
    bine_gpu_image_view_config_init(&cfg);
    cfg.image = static_cast<BineGpuVkImage>(static_cast<VkImage>(target_image.GetImage()));
    cfg.format_features = static_cast<uint64_t>(
        static_cast<VkFormatFeatureFlags2>(target_image.GetViewFormatFeatures()));
    cfg.view_type = static_cast<uint32_t>(TranslateViewType(info.type));
    cfg.format = static_cast<uint32_t>(fmt);
    cfg.aspect_mask = static_cast<uint32_t>(static_cast<VkImageAspectFlags>(aspect));
    cfg.image_usage =
        static_cast<uint32_t>(static_cast<VkImageUsageFlags>(target_image.GetViewUsage()));
    cfg.base_mip_level = info.range.base.level;
    cfg.level_count = info.range.extent.levels;
    cfg.base_array_layer = info.range.base.layer;
    cfg.layer_count = info.range.extent.layers;
    cfg.swizzle_r = static_cast<uint32_t>(info.mapping.r);
    cfg.swizzle_g = static_cast<uint32_t>(info.mapping.g);
    cfg.swizzle_b = static_cast<uint32_t>(info.mapping.b);
    cfg.swizzle_a = static_cast<uint32_t>(info.mapping.a);
    cfg.min_lod_fixed_4_8 = info.min_lod;
    cfg.is_storage = info.is_storage ? 1u : 0u;
    cfg.debug_name = debug_label.c_str();

    BineGpuImageViewState st{};
    bine_gpu_image_view_state_init(&st);
    const int32_t rc =
        api_->image_view_create(vk_instance.AbiHandle(), &cfg, &abi_handle_, &st);
    ASSERT_MSG(rc == 0 && abi_handle_ != nullptr && st.vk_image_view != nullptr,
               "image_view_create failed ({})", rc);
    image_view.raw = vk::ImageView{static_cast<VkImageView>(st.vk_image_view)};

    if (TextureViewTrace::Enabled()) {
        TextureViewTrace::RegisterView(TextureViewTrace::ViewInfo{
            .view = ViewHandleU64(image_view.raw),
            .image_uid = target_image.image_uid,
            .address = target_image.info.guest_address,
            .htile = target_image.info.meta_info.htile_addr,
            .cmask = target_image.info.meta_info.cmask_addr,
            .fmask = target_image.info.meta_info.fmask_addr,
            .guest_size = target_image.info.guest_size,
            .format = st.actual_format,
            .width = target_image.info.size.width,
            .height = target_image.info.size.height,
            .depth = target_image.info.size.depth,
            .usage = static_cast<u32>(target_image.usage_flags),
            .samples = target_image.info.num_samples,
            .created_pass = TextureViewTrace::CurrentPass(),
        });
    }
}

ImageView::ImageView(ImageView&& other) noexcept
    : info{other.info},
      image_view{std::exchange(other.image_view, {})},
      self_id{other.self_id},
      api_{other.api_},
      abi_handle_{std::exchange(other.abi_handle_, nullptr)} {}

ImageView& ImageView::operator=(ImageView&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (image_view.raw && TextureViewTrace::Enabled()) {
        TextureViewTrace::UnregisterView(ViewHandleU64(image_view.raw));
    }
    if (api_ != nullptr && abi_handle_ != nullptr) {
        api_->image_view_destroy(abi_handle_);
    }
    info = other.info;
    image_view = std::exchange(other.image_view, {});
    self_id = other.self_id;
    api_ = other.api_;
    abi_handle_ = std::exchange(other.abi_handle_, nullptr);
    return *this;
}

ImageView::~ImageView() {
    if (image_view.raw && TextureViewTrace::Enabled()) {
        TextureViewTrace::UnregisterView(ViewHandleU64(image_view.raw));
    }
    if (api_ != nullptr && abi_handle_ != nullptr) {
        api_->image_view_destroy(abi_handle_);
        abi_handle_ = nullptr;
    }
    image_view.raw = vk::ImageView{};
}

} // namespace VideoCore
