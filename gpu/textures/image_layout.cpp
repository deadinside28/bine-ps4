// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Layout computation and subresource matching for ImageInfo (standalone, no renderer deps).
#include "textures/image_info.h"

#include <algorithm>
#include <bit>

#include "common/assert.h"
#include "textures/format_class.h"
#include "textures/surface_layout.h"

namespace VideoCore {

namespace {

[[nodiscard]] constexpr u32 CeilDivPow2Blocks(u32 texels, u32 level, u32 block_side) noexcept {
    const u32 mip_texels = texels >> level;
    const u32 blocks = (mip_texels + block_side - 1u) / block_side;
    return blocks > 1u ? blocks : 1u;
}

[[nodiscard]] u32 ShiftForBlocks(const ImageInfo& info) noexcept {
    return info.props.is_block ? 2u : 0u;
}

[[nodiscard]] bool DimensionsMatchAtMip(const ImageInfo& child, const ImageInfo& parent,
                                        u32 mip_idx) noexcept {
    const u32 c_shift = ShiftForBlocks(child);
    const u32 p_shift = ShiftForBlocks(parent);
    const auto clamp1 = [](u32 v) noexcept { return v > 1u ? v : 1u; };
    return clamp1(child.size.width >> c_shift) == clamp1(parent.size.width >> (mip_idx + p_shift)) &&
           clamp1(child.size.height >> c_shift) == clamp1(parent.size.height >> (mip_idx + p_shift));
}

[[nodiscard]] bool MatchesSlicePitch(const ImageInfo& child, const ImageInfo& parent,
                                     u32 mip_idx) noexcept {
    const u32 c_pitch = std::max(child.pitch >> ShiftForBlocks(child), 1u);
    const u32 p_pitch = std::max(parent.mips_layout[mip_idx].pitch >> ShiftForBlocks(parent), 1u);
    return c_pitch == p_pitch && DimensionsMatchAtMip(child, parent, mip_idx);
}

} // namespace

bool ImageInfo::IsCompatible(const ImageInfo& other) const {
    if (num_bits != other.num_bits || num_samples != other.num_samples) {
        return false;
    }
    return IsVulkanFormatCompatible(pixel_format, other.pixel_format) ||
           IsVulkanFormatCompatible(other.pixel_format, pixel_format);
}

void ImageInfo::UpdateSize() {
    guest_size = 0;
    micro_tiled_mips = 0;
    const bool is_macro = Gcn::IsMacroTiled(array_mode);
    const u32 thickness = Gcn::GetMicroTileThickness(array_mode);
    const u32 block_extent = props.is_block ? 4u : 1u;

    for (u32 lvl = 0; lvl < resources.levels; ++lvl) {
        u32 w = CeilDivPow2Blocks(pitch, lvl, block_extent);
        u32 h = CeilDivPow2Blocks(size.height, lvl, block_extent);
        u32 d = std::max(size.depth >> lvl, 1u);
        if (props.is_pow2) {
            w = std::bit_ceil(w);
            h = std::bit_ceil(h);
            d = std::bit_ceil(d);
        }

        LevelSize span{};
        u32 lvl_thick = 1;
        switch (array_mode) {
        case Gcn::ArrayMode::ArrayLinearGeneral:
            UNREACHABLE_MSG("linear general textures");
        case Gcn::ArrayMode::ArrayLinearAligned:
            span = LinearAlignedSize(w, h, num_bits, num_samples);
            break;
        default:
            if (is_macro &&
                IsMacroTiledMip(w, h, num_bits, num_samples, tile_mode, lvl, alt_tile)) {
                lvl_thick = thickness;
                span = MacroTiledSize(w, h, num_bits, num_samples, tile_mode, alt_tile);
            } else {
                lvl_thick = std::min(thickness, 4u);
                span = MicroTiledSize(w, h, lvl_thick, num_bits, num_samples);
                if (is_macro) {
                    micro_tiled_mips |= (1u << lvl);
                }
            }
            break;
        }

        auto& out = mips_layout[lvl];
        out.pitch = props.is_block ? std::max(span.pitch * 4u, 32u) : span.pitch;
        out.height = props.is_block ? std::max(span.height * 4u, 32u) : span.height;
        const u32 total_slices = d * resources.layers;
        const u32 aligned_slices = ((total_slices + lvl_thick - 1u) / lvl_thick) * lvl_thick;
        out.size = static_cast<u32>(span.bytes) * aligned_slices;
        out.offset = guest_size;
        guest_size += out.size;
    }
}

s32 ImageInfo::MipOf(const ImageInfo& parent) const {
    if (array_mode != parent.array_mode || resources.levels != 1 || !IsCompatible(parent)) {
        return -1;
    }
    const u32 child_block_pitch = pitch >> ShiftForBlocks(*this);
    const u32 parent_shift = ShiftForBlocks(parent);

    s32 matched = -1;
    for (u32 m = 0; m < parent.resources.levels; ++m) {
        const auto& mip = parent.mips_layout[m];
        const VAddr lo = parent.guest_address + mip.offset;
        const VAddr hi = lo + mip.size;
        const u32 slice_bytes = mip.size / parent.resources.layers;
        if (guest_address < lo || guest_address >= hi) {
            continue;
        }
        if ((guest_address - lo) % slice_bytes == 0 &&
            child_block_pitch == (mip.pitch >> parent_shift)) {
            matched = static_cast<s32>(m);
            break;
        }
    }
    if (matched < 0 || !DimensionsMatchAtMip(*this, parent, static_cast<u32>(matched))) {
        return -1;
    }

    const bool slice_from_3d =
        parent.type == Gcn::ImageType::Color3D && type == Gcn::ImageType::Color2D;
    if (slice_from_3d) {
        if (resources.layers != std::max(parent.size.depth >> matched, 1u)) {
            return -1;
        }
    } else if (type != parent.type) {
        return -1;
    }
    return matched;
}

s32 ImageInfo::SliceOf(const ImageInfo& parent, s32 mip_level) const {
    if (!IsCompatible(parent) || type != parent.type ||
        !MatchesSlicePitch(*this, parent, static_cast<u32>(mip_level))) {
        return -1;
    }
    const auto& mip = parent.mips_layout[mip_level];
    const u32 slice_bytes = mip.size / parent.resources.layers;
    if (guest_size % slice_bytes != 0) {
        return -1;
    }
    const VAddr delta = guest_address - (parent.guest_address + mip.offset);
    return (delta % guest_size == 0) ? static_cast<s32>(delta / guest_size) : -1;
}

} // namespace VideoCore
