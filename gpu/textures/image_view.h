// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for `ImageView`,
// keeping GCN descriptor constructors in `bine-ps4` and ~0 ns inline `VkImageView` reads.
#pragma once

#include <utility>

#include <bine/gpu_resources_abi.h>

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "textures/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Instance;
}

namespace Shader {
struct ImageResource;
}

namespace VideoCore {

struct Image;

struct ImageViewInfo {
    ImageViewInfo() = default;
    ImageViewInfo(const Gcn::Image& gcn_image, const Shader::ImageResource& binding_desc) noexcept;
    explicit ImageViewInfo(const Gcn::ColorBuffer& color_buf) noexcept;
    ImageViewInfo(const Gcn::DepthBuffer& depth_buf, Gcn::DepthView depth_view,
                  Gcn::DepthControl depth_ctrl);

    auto operator<=>(const ImageViewInfo&) const noexcept = default;

    Gcn::ImageType type = Gcn::ImageType::Color2D;
    vk::Format format = vk::Format::eR8G8B8A8Unorm;
    SubresourceRange range{};
    vk::ComponentMapping mapping{};
    u32 min_lod = 0;
    bool is_storage = false;
};

struct ImageViewHandleMirror {
    vk::ImageView raw{};
    [[nodiscard]] vk::ImageView operator*() const noexcept {
        return raw;
    }
    [[nodiscard]] vk::ImageView get() const noexcept {
        return raw;
    }
    explicit operator bool() const noexcept {
        return static_cast<bool>(raw);
    }
};

struct ImageView {
    ImageView(ImageView&& other) noexcept;
    ImageView& operator=(ImageView&& other) noexcept;
    ImageView(const ImageView&) = delete;
    ImageView& operator=(const ImageView&) = delete;

    ImageView(const Vulkan::Instance& vk_instance, const ImageViewInfo& view_info,
              const Image& target_image);
    ~ImageView();

    ImageViewInfo info{};
    ImageViewHandleMirror image_view{};
    ImageViewId self_id{};

private:
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuImageViewHandle abi_handle_{nullptr};
};

} // namespace VideoCore
