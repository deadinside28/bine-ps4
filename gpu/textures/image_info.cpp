// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "textures/image_info.h"

#include <algorithm>
#include <bit>

#include "common/assert.h"
#include "platform/kernel.h"
#include "platform/videoout/videoout.h"
#include "render/gcn_to_vk.h"
#include "shader/resource.h"
#include "textures/surface_layout.h"

namespace VideoCore {

namespace {

using Vulkan::GcnToVk::DepthFormat;
using Vulkan::GcnToVk::PromoteFormatToDepth;
using Vulkan::GcnToVk::SurfaceFormat;

[[nodiscard]] vk::Format ResolveVideoOutFormat(BbVideoOut::PixelFormat px_fmt) {
    using enum BbVideoOut::PixelFormat;
    switch (px_fmt) {
    case A8B8G8R8Srgb:
    case A8R8G8B8Srgb:
        return vk::Format::eR8G8B8A8Srgb;
    case A2R10G10B10:
    case A2R10G10B10Srgb:
    case A2R10G10B10Bt2020Pq:
        return vk::Format::eA2B10G10R10UnormPack32;
    default:
        UNREACHABLE_MSG("display buffer format {:#x}", static_cast<u32>(px_fmt));
    }
}

void FinalizeSingleLevelTarget(ImageInfo& target, u32 tiled_slice_size, u32 tiled_height) {
    if (target.props.is_tiled) {
        const u32 total = tiled_slice_size * target.resources.layers;
        target.guest_size = total;
        target.mips_layout[0] = ImageInfo::MipInfo{total, target.pitch, tiled_height, 0};
        return;
    }
    const auto linear = LinearAlignedSize(target.pitch, target.size.height, target.num_bits,
                                          target.num_samples);
    const u32 total = static_cast<u32>(linear.bytes) * target.resources.layers;
    target.guest_size = total;
    target.mips_layout[0] = ImageInfo::MipInfo{total, target.pitch, target.size.height, 0};
}

} // namespace

ImageInfo::ImageInfo(const BbVideoOut::BufferAttributeGroup& vo_group, VAddr cpu_addr) noexcept {
    const auto& attr = vo_group.attrib;
    const bool is_tiled = (attr.tiling_mode == BbVideoOut::TilingMode::Tile);
    props.is_tiled = is_tiled;
    tile_mode = is_tiled ? Gcn::TileMode::Display2DThin : Gcn::TileMode::DisplayLinearAligned;
    array_mode = Gcn::GetArrayMode(tile_mode);
    pixel_format = ResolveVideoOutFormat(attr.pixel_format);
    type = Gcn::ImageType::Color2D;
    size = Extent3D{attr.width, attr.height, 1};
    pitch = is_tiled ? ((attr.width + 127u) & ~127u) : attr.width;
    num_bits = (attr.pixel_format == BbVideoOut::PixelFormat::A16R16G16B16Float) ? 64u : 32u;
    ASSERT_MSG(num_bits == 32, "64-bit display buffers");
    guest_address = cpu_addr;
    UpdateSize();
}

ImageInfo::ImageInfo(const Gcn::ColorBuffer& color_buf, Gcn::CbDbExtent hint) noexcept {
    tile_mode = color_buf.GetTileMode();
    array_mode = Gcn::GetArrayMode(tile_mode);
    props.is_tiled = color_buf.IsTiled();
    pixel_format = SurfaceFormat(color_buf.GetDataFmt(), color_buf.GetNumberFmt());
    type = Gcn::ImageType::Color2D;
    num_samples = color_buf.NumSamples();
    num_bits = Gcn::NumBitsPerBlock(color_buf.GetDataFmt());
    pitch = color_buf.Pitch();
    size = Extent3D{hint.Valid() ? hint.width : pitch,
                    hint.Valid() ? hint.height : color_buf.Height(), 1};
    resources.layers = color_buf.NumSlices();
    meta_info.cmask_addr = color_buf.info.fast_clear ? color_buf.CmaskAddress() : 0;
    meta_info.fmask_addr = color_buf.info.compression ? color_buf.FmaskAddress() : 0;
    guest_address = color_buf.Address();
    alt_tile = Libraries::Kernel::sceKernelIsNeoMode() && color_buf.info.alt_tile_mode;
    FinalizeSingleLevelTarget(*this, color_buf.GetColorSliceSize(), color_buf.Height());
}

ImageInfo::ImageInfo(const Gcn::DepthBuffer& depth_buf, u32 slice_count, VAddr htile_addr,
                     Gcn::CbDbExtent hint, bool write_addr) noexcept {
    tile_mode = depth_buf.GetTileMode();
    array_mode = Gcn::GetArrayMode(tile_mode);
    pixel_format = DepthFormat(depth_buf.z_info.format, depth_buf.stencil_info.format);
    type = Gcn::ImageType::Color2D;
    props.is_tiled = depth_buf.IsTiled();
    props.is_depth = true;
    props.has_stencil = (depth_buf.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid);
    num_samples = depth_buf.NumSamples();
    num_bits = depth_buf.NumBits();
    pitch = depth_buf.Pitch();
    size = Extent3D{hint.Valid() ? hint.width : pitch,
                    hint.Valid() ? hint.height : depth_buf.Height(), 1};
    resources.layers = slice_count;
    meta_info.htile_addr = depth_buf.z_info.tile_surface_enable ? htile_addr : 0;
    stencil_addr = write_addr ? depth_buf.StencilWriteAddress() : depth_buf.StencilAddress();
    stencil_size = pitch * size.height;
    guest_address = write_addr ? depth_buf.DepthWriteAddress() : depth_buf.DepthAddress();
    FinalizeSingleLevelTarget(*this, depth_buf.GetDepthSliceSize(), depth_buf.Height());
}

ImageInfo::ImageInfo(const Gcn::Image& gcn_image,
                     const Shader::ImageResource& binding_desc) noexcept {
    tile_mode = gcn_image.GetTileMode();
    array_mode = Gcn::GetArrayMode(tile_mode);
    pixel_format = SurfaceFormat(gcn_image.GetDataFmt(), gcn_image.GetNumberFmt());
    if (binding_desc.is_depth) {
        pixel_format = PromoteFormatToDepth(pixel_format);
        props.is_depth = true;
    }
    type = gcn_image.GetBaseType();
    props.is_tiled = gcn_image.IsTiled();
    props.is_volume = (type == Gcn::ImageType::Color3D);
    props.is_pow2 = gcn_image.pow2pad;
    props.is_block = Gcn::IsBlockCoded(gcn_image.GetDataFmt());
    size = Extent3D{
        static_cast<u32>(gcn_image.width) + 1u,
        static_cast<u32>(gcn_image.height) + 1u,
        props.is_volume ? (static_cast<u32>(gcn_image.depth) + 1u) : 1u,
    };
    pitch = gcn_image.Pitch();
    resources = SubresourceExtent{gcn_image.NumLevels(), gcn_image.NumLayers()};
    num_samples = gcn_image.NumSamples();
    num_bits = Gcn::NumBitsPerBlock(gcn_image.GetDataFmt());
    bank_swizzle = gcn_image.GetBankSwizzle();
    guest_address = gcn_image.Address();
    alt_tile = Libraries::Kernel::sceKernelIsNeoMode() && gcn_image.alt_tile_mode;
    UpdateSize();
}

ImageInfo ImageInfo::Reduced(u32 dropped_levels) const {
    ImageInfo copy = *this;
    copy.size.width = std::max(size.width >> dropped_levels, 1u);
    copy.size.height = std::max(size.height >> dropped_levels, 1u);
    copy.pitch = std::max(pitch >> dropped_levels, 1u);
    copy.resources.levels = resources.levels - dropped_levels;
    for (u32 lvl = 0; lvl < copy.resources.levels; ++lvl) {
        copy.mips_layout[lvl] = mips_layout[lvl + dropped_levels];
    }
    copy.micro_tiled_mips = micro_tiled_mips >> dropped_levels;
    copy.skip_levels = static_cast<u8>(dropped_levels);
    return copy;
}

} // namespace VideoCore
