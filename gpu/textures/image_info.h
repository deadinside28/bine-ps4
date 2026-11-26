// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: guest and host image geometry, tiling parameters, and mipmap layout.
#pragma once

#include <array>

#include "vulkan/vk_common.h"
#include "textures/types.h"
#include "gcn/tiling.h"
#include "gcn/sharps.h"
#include "gcn/regs_targets.h"
#include "common/types.h"

namespace BbVideoOut {
struct BufferAttributeGroup;
}

namespace Shader {
struct ImageResource;
}

namespace VideoCore {

struct ImageProperties {
    u32 has_stencil : 1 = 0;
    u32 is_depth : 1 = 0;
    u32 is_block : 1 = 0;
    u32 is_pow2 : 1 = 0;
    u32 is_tiled : 1 = 0;
    u32 is_volume : 1 = 0;
};

struct ImageInfo {
    struct MipInfo {
        u32 size{};
        u32 pitch{};
        u32 height{};
        u32 offset{};
    };

    ImageInfo() = default;
    ImageInfo(const Gcn::DepthBuffer& depth_buf, u32 slice_count, VAddr htile_addr,
              Gcn::CbDbExtent hint, bool write_addr = false) noexcept;
    ImageInfo(const Gcn::ColorBuffer& color_buf, Gcn::CbDbExtent hint) noexcept;
    ImageInfo(const Gcn::Image& gcn_image, const Shader::ImageResource& binding_desc) noexcept;
    ImageInfo(const BbVideoOut::BufferAttributeGroup& vo_group, VAddr cpu_addr) noexcept;

    void UpdateSize();
    [[nodiscard]] bool IsCompatible(const ImageInfo& other) const;
    [[nodiscard]] s32 MipOf(const ImageInfo& parent) const;
    [[nodiscard]] s32 SliceOf(const ImageInfo& parent, s32 mip_level) const;
    [[nodiscard]] ImageInfo Reduced(u32 dropped_levels) const;

    [[nodiscard]] Extent2D BlockDim() const noexcept {
        if (props.is_block) {
            return Extent2D{pitch >> 2u, size.height >> 2u};
        }
        return Extent2D{pitch, size.height};
    }

    [[nodiscard]] bool IsTiled() const noexcept {
        return Gcn::TileMode::DisplayLinearAligned != tile_mode;
    }

    VAddr guest_address{};
    u32 guest_size{};
    VAddr stencil_addr{};
    u32 stencil_size{};
    Extent3D size{1, 1, 1};
    SubresourceExtent resources{};
    vk::Format pixel_format{vk::Format::eUndefined};
    Gcn::ImageType type{};
    ImageProperties props{};
    u32 num_bits{};
    u32 num_samples{1};
    u32 pitch{};
    u32 micro_tiled_mips{};
    Gcn::TileMode tile_mode{Gcn::TileMode::DisplayLinearAligned};
    Gcn::ArrayMode array_mode{Gcn::ArrayMode::ArrayLinearAligned};
    u8 bank_swizzle{};
    bool alt_tile{};
    u8 skip_levels{};
    std::array<MipInfo, 16> mips_layout{};

    struct {
        VAddr htile_addr{};
        VAddr cmask_addr{};
        VAddr fmask_addr{};
        s32 htile_clear_mask{-1};
    } meta_info{};
};

} // namespace VideoCore
