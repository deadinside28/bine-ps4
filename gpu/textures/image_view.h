// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: how a binding sees an image: view type, format, levels and layers, swizzle.
#pragma once

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "textures/types.h"
#include "vulkan/vk_common.h"

namespace Shader {
struct ImageResource;
}

namespace Vulkan {
class Instance;
}

namespace VideoCore {

struct ImageViewInfo {
    ImageViewInfo() = default;
    /// A texture or storage image binding.
    ImageViewInfo(const Gcn::Image& bine_image, const Shader::ImageResource& bine_desc) noexcept;
    /// A color target.
    explicit ImageViewInfo(const Gcn::ColorBuffer& bine_buffer) noexcept;
    /// A depth target.
    ImageViewInfo(const Gcn::DepthBuffer& bine_buffer, Gcn::DepthView bine_view, Gcn::DepthControl bine_control);

    Gcn::ImageType type = Gcn::ImageType::Color2D;
    vk::Format format = vk::Format::eR8G8B8A8Unorm;
    SubresourceRange range;
    vk::ComponentMapping mapping{};
    u32 min_lod = 0; ///< 4.8 fixed point
    bool is_storage = false;

    auto operator<=>(const ImageViewInfo&) const = default;
};

struct Image;

struct ImageView {
    ImageView(const Vulkan::Instance& bine_instance, const ImageViewInfo& bine_info, const Image& bine_image);
    ~ImageView();
    ImageView(const ImageView&) = delete;
    ImageView& operator=(const ImageView&) = delete;
    ImageView(ImageView&&) = default;
    ImageView& operator=(ImageView&&) = default;

    ImageViewInfo info;
    vk::UniqueImageView image_view;
};

} // namespace VideoCore
