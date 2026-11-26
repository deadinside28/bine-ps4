// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: handle aliases, dimensions, and subresource coordinate types.
#pragma once

#include <compare>

#include "common/slot_vector.h"
#include "common/types.h"

namespace VideoCore {

using ImageViewId = Common::SlotId;
using ImageId = Common::SlotId;

/// 3D image dimensions in texels.
struct Extent3D {
    u32 width{};
    u32 height{};
    u32 depth{};

    auto operator<=>(const Extent3D&) const noexcept = default;
};

/// 2D image or block dimensions.
struct Extent2D {
    u32 width{};
    u32 height{};

    auto operator<=>(const Extent2D&) const noexcept = default;
};

/// Count of mip levels and array layers in a subresource span.
struct SubresourceExtent {
    u32 levels{1};
    u32 layers{1};

    auto operator<=>(const SubresourceExtent&) const noexcept = default;
};

/// Starting mip level and array layer of a subresource span.
struct SubresourceBase {
    u32 level{0};
    u32 layer{0};

    auto operator<=>(const SubresourceBase&) const noexcept = default;
};

/// Complete mip/layer slice selection within a texture.
struct SubresourceRange {
    SubresourceBase base{};
    SubresourceExtent extent{};

    auto operator<=>(const SubresourceRange&) const noexcept = default;
};

} // namespace VideoCore
