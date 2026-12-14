// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the resource descriptors shaders read from their user data (Sea Islands ISA,
// chapter 8): buffers (V#, 128 bits), images (T#, 256 bits) and samplers (S#, 128 bits).
#pragma once

#include <algorithm>
#include <bit>
#include <cstring>
#include <string_view>

#include <fmt/format.h>

#include "platform/ps4_common.h"
#include "gcn/formats.h"
#include "gcn/tiling.h"
#include "gcn/xmacro.h"

namespace Gcn {


// Descriptor bit layouts (V#, T#, S#) and their enum values. The bit widths and numbers are
// the hardware's; the static_asserts after each struct freeze the size.
#define BB_SHARP_BUFFER_HEAD(X)                                                                   \
    X(u64, base_address, 40) X(u64, , 8) X(u64, stride, 14) X(u64, cache_swizzle, 1)              \
    X(u64, swizzle_enable, 1)
#define BB_SHARP_BUFFER_TAIL(X)                                                                   \
    X(u32, dst_sel_x, 3) X(u32, dst_sel_y, 3) X(u32, dst_sel_z, 3) X(u32, dst_sel_w, 3)           \
    X(u32, num_format, 3) X(u32, data_format, 4) X(u32, element_size, 2) X(u32, index_stride, 2)  \
    X(u32, add_tid_enable, 1) X(u32, , 3) X(u32, mtype, 3) X(u32, type, 2)

#define BB_SHARP_IMAGE_HEAD(X)                                                                    \
    X(u64, base_address, 38) X(u64, mtype_l2, 2) X(u64, min_lod, 12) X(u64, data_format, 6)       \
    X(u64, num_format, 4) X(u64, mtype, 2)

#define BB_SHARP_IMAGE_SIZE(X)                                                                    \
    X(u64, width, 14) X(u64, height, 14) X(u64, perf_modulation, 3) X(u64, interlaced, 1)          \
    X(u64, dst_sel_x, 3) X(u64, dst_sel_y, 3) X(u64, dst_sel_z, 3) X(u64, dst_sel_w, 3)           \
    X(u64, base_level, 4) X(u64, last_level, 4) X(u64, tiling_index, 5) X(u64, pow2pad, 1)        \
    X(u64, mtype2, 1) X(u64, atc, 1) X(u64, type, 4)

#define BB_SHARP_IMAGE_TAIL(X)                                                                    \
    X(u64, depth, 13) X(u64, pitch, 14) X(u64, , 5) X(u64, base_array, 13) X(u64, last_array, 13) \
    X(u64, , 6)

#define BB_SHARP_IMAGE_META(X)                                                                    \
    X(u64, min_lod_warn, 12) X(u64, counter_bank_id, 8) X(u64, lod_hw_cnt_en, 1)                  \
    X(u64, compression_en, 1) X(u64, alpha_is_on_msb, 1) X(u64, color_transform, 1)               \
    X(u64, alt_tile_mode, 1) X(u64, , 39)

#define BB_SHARP_SAMPLER_HEAD(X)                                                                  \
    X(ClampMode, clamp_x, 3) X(ClampMode, clamp_y, 3) X(ClampMode, clamp_z, 3)                    \
    X(AnisoRatio, max_aniso, 3) X(DepthCompare, depth_compare_func, 3) X(u64, force_unnormalized, 1) \
    X(u64, aniso_threshold, 3) X(u64, mc_coord_trunc, 1) X(u64, force_degamma, 1)                 \
    X(u64, aniso_bias, 6) X(u64, trunc_coord, 1) X(u64, disable_cube_wrap, 1)                     \
    X(FilterMode, filter_mode, 2) X(u64, , 1) X(u64, min_lod, 12) X(u64, max_lod, 12)             \
    X(u64, perf_mip, 4) X(u64, perf_z, 4)

#define BB_SHARP_SAMPLER_TAIL(X)                                                                  \
    X(u64, lod_bias, 14) X(u64, lod_bias_sec, 6) X(Filter, xy_mag_filter, 2)                      \
    X(Filter, xy_min_filter, 2) X(u64, z_filter, 2) X(MipFilter, mip_filter, 2)                   \
    X(u64, mip_point_preclamp, 1) X(u64, disable_lsb_ceil, 1) X(u64, , 2)                         \
    X(u64, border_color_ptr, 12) X(u64, , 18) X(BorderColor, border_color_type, 2)

#define BB_SHARP_IMAGE_TYPES(X)                                                                   \
    X(Invalid, 0) X(Color1D, 8) X(Color2D, 9) X(Color3D, 10) X(Cube, 11) X(Color1DArray, 12)      \
    X(Color2DArray, 13) X(Color2DMsaa, 14) X(Color2DMsaaArray, 15)
#define BB_SHARP_CLAMP_MODES(X)                                                                   \
    X(Wrap, 0) X(Mirror, 1) X(ClampLastTexel, 2) X(MirrorOnceLastTexel, 3)                        \
    X(ClampHalfBorder, 4) X(MirrorOnceHalfBorder, 5) X(ClampBorder, 6) X(MirrorOnceBorder, 7)
#define BB_SHARP_ANISO_RATIOS(X) X(One) X(Two) X(Four) X(Eight) X(Sixteen)
#define BB_SHARP_DEPTH_COMPARES(X)                                                                \
    X(Never, 0) X(Less, 1) X(Equal, 2) X(LessEqual, 3) X(Greater, 4) X(NotEqual, 5)              \
    X(GreaterEqual, 6) X(Always, 7)
#define BB_SHARP_FILTER_MODES(X) X(Blend, 0) X(Min, 1) X(Max, 2)
#define BB_SHARP_FILTERS(X) X(Point, 0) X(Bilinear, 1) X(AnisoPoint, 2) X(AnisoLinear, 3)
#define BB_SHARP_MIP_FILTERS(X) X(None, 0) X(Point, 1) X(Linear, 2)
#define BB_SHARP_BORDER_COLORS(X) X(TransparentBlack, 0) X(OpaqueBlack, 1) X(White, 2) X(Custom, 3)

/// V#: a buffer.
struct Buffer {
    BB_SHARP_BUFFER_HEAD(BB_X_FIELD)

    u32 num_records;
    /// `type`: 0 for a buffer (the bits of a T#'s type).
    BB_SHARP_BUFFER_TAIL(BB_X_FIELD)

    /// A descriptor of nothing (address 1: not a null pointer).
    static constexpr Buffer Null() {
        return Placeholder(0);
    }
    static constexpr Buffer Placeholder(u32 size) {
        Buffer buffer{};
        buffer.base_address = 1u;
        buffer.num_records = size;
        return buffer;
    }

    bool Valid() const {
        return type == 0u;
    }
    explicit operator bool() const noexcept {
        return num_records > 0;
    }
    bool operator==(const Buffer& other) const noexcept {
        return std::memcmp(&other, this, sizeof(Buffer)) == 0;
    }

    CompMapping DstSelect() const {
        return RemapSwizzle(DataFormat(data_format), {.r = CompSwizzle(dst_sel_x),
                                                      .g = CompSwizzle(dst_sel_y),
                                                      .b = CompSwizzle(dst_sel_z),
                                                      .a = CompSwizzle(dst_sel_w)});
    }
    NumberFormat GetNumberFmt() const noexcept {
        const DataFormat format{data_format};
        return RemapNumberFormat(NumberFormat{num_format}, format);
    }
    DataFormat GetDataFmt() const noexcept {
        return RemapDataFormat(DataFormat{data_format});
    }
    NumberConversion GetNumberConversion() const noexcept {
        const DataFormat format{data_format};
        return MapNumberConversion(NumberFormat{num_format}, format);
    }
    u32 GetStride() const noexcept {
        return stride;
    }
    /// Exact 64-bit byte size: `num_records` of `stride` bytes, or raw bytes when `stride == 0`.
    constexpr u64 GetSizeBytes() const noexcept {
        return stride == 0 ? u64(num_records) : u64(stride) * u64(num_records);
    }
    /// Bytes (32-bit saturated so unbounded `num_records = 0xFFFFFFFF` never wraps to a small value).
    constexpr u32 GetSize() const noexcept {
        const u64 bytes = GetSizeBytes();
        return bytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<u32>(bytes);
    }
    constexpr u32 NumDwords() const noexcept {
        const u64 dwords = (GetSizeBytes() + 3ull) >> 2;
        return dwords > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<u32>(dwords);
    }
    /// Swizzled buffers: 8, 16, 32 or 64 records per index.
    u32 GetIndexStride() const noexcept {
        return 8u << index_stride;
    }
    /// Swizzled buffers: 2, 4, 8 or 16 bytes per element.
    u32 GetElementSize() const noexcept {
        return 2u << element_size;
    }
};
static_assert(sizeof(Buffer) == 16);

enum class ImageType : u64 {
    BB_SHARP_IMAGE_TYPES(BB_X_VALUE)
};

constexpr std::string_view NameOf(ImageType type) {
    constexpr std::string_view names[] = {"Color1D",      "Color2D",      "Color3D",
                                          "Cube",         "Color1DArray", "Color2DArray",
                                          "Color2DMsaa",  "Color2DMsaaArray"};
    if (type == ImageType::Invalid) {
        return "Invalid";
    }
    const u64 index = u64(type) - u64(ImageType::Color1D);
    return index < std::size(names) ? names[index] : "Unknown";
}

/// T#: an image.
struct Image {
    BB_SHARP_IMAGE_HEAD(BB_X_FIELD)



    /// `type` is an ImageType; a V# has zero here.
    BB_SHARP_IMAGE_SIZE(BB_X_FIELD)

    BB_SHARP_IMAGE_TAIL(BB_X_FIELD)



    BB_SHARP_IMAGE_META(BB_X_FIELD)


    /// A 1x1 image of nothing, for unbound slots (depth: a 32-bit float format).
    static constexpr Image Null(bool is_depth) {
        Image image{};
        const DataFormat data_format =
            is_depth ? DataFormat::Format32 : DataFormat::Format8_8_8_8;
        image.data_format = static_cast<u64>(data_format);
        image.num_format = static_cast<u64>(is_depth ? NumberFormat::Float : NumberFormat::Unorm);
        image.dst_sel_x = static_cast<u64>(CompSwizzle::Red);
        image.dst_sel_y = static_cast<u64>(CompSwizzle::Green);
        image.dst_sel_z = static_cast<u64>(CompSwizzle::Blue);
        image.dst_sel_w = static_cast<u64>(CompSwizzle::Alpha);
        image.tiling_index = static_cast<u64>(TileMode::Thin1DThin);
        image.type = static_cast<u64>(ImageType::Color2D);
        return image;
    }

    bool Valid() const {
        return type & 8u;
    }
    VAddr Address() const {
        return base_address * 256;
    }
    explicit operator bool() const noexcept {
        return base_address > 0;
    }

    CompMapping DstSelect() const {
        return RemapSwizzle(DataFormat(data_format), {.r = CompSwizzle(dst_sel_x),
                                                      .g = CompSwizzle(dst_sel_y),
                                                      .b = CompSwizzle(dst_sel_z),
                                                      .a = CompSwizzle(dst_sel_w)});
    }

    u32 Pitch() const {
        return pitch + 1;
    }

    bool IsCubePlaceholder() const noexcept {
        const auto img_type = ImageType(type);
        if (img_type != ImageType::Color2D && img_type != ImageType::Color2DArray) {
            return false;
        }
        if (width != 0 || height != 0 || depth != 0 || base_level != 0 || last_level != 0 ||
            base_array != 0 || last_array != 0) {
            return false;
        }
        const auto dfmt = GetDataFmt();
        if (dfmt == DataFormat::FormatInvalid) {
            return false;
        }
        const auto nfmt = GetNumberFmt();
        return nfmt != NumberFormat::Uint && nfmt != NumberFormat::Sint;
    }

    bool IsCube() const noexcept {
        return ImageType(type) == ImageType::Cube;
    }
    bool IsMsaa() const noexcept {
        return ImageType(type) == ImageType::Color2DMsaa ||
               ImageType(type) == ImageType::Color2DMsaaArray;
    }
    /// The type, cubes as 2D arrays.
    ImageType GetType() const noexcept {
        return IsCube() ? ImageType::Color2DArray : ImageType(type);
    }

    /// Layers: array slices (cubes: six faces each, 3D images one), padded to a power of two.
    [[nodiscard]] u32 NumLayers() const noexcept {
        u32 layers = GetType() == ImageType::Color3D ? 1 : u32(depth) + 1;
        if (IsCube()) {
            layers *= 6;
        }
        return pow2pad ? std::bit_ceil(layers) : layers;
    }
    /// MSAA images keep their sample count where others keep the last level.
    u32 NumLevels() const {
        return IsMsaa() ? 1u : 1 + u32(last_level);
    }
    u32 NumSamples() const {
        return IsMsaa() ? u32(1) << last_level : 1u;
    }

    DataFormat GetDataFmt() const noexcept {
        return RemapDataFormat(DataFormat{static_cast<u32>(data_format)});
    }
    NumberFormat GetNumberFmt() const noexcept {
        const DataFormat format{static_cast<u32>(data_format)};
        return RemapNumberFormat(NumberFormat{static_cast<u32>(num_format)}, format);
    }
    NumberConversion GetNumberConversion() const noexcept {
        const DataFormat format{static_cast<u32>(data_format)};
        return MapNumberConversion(NumberFormat{static_cast<u32>(num_format)}, format);
    }

    TileMode GetTileMode() const {
        return TileMode(tiling_index);
    }
    bool IsTiled() const {
        const TileMode mode = GetTileMode();
        return mode != TileMode::DisplayLinearAligned && mode != TileMode::DisplayLinearGeneral;
    }

    /// PS4 Pro alternate tiling: the bank swizzle kept in the low bits of the address.
    u8 GetBankSwizzle() const {
        const TileMode tile_mode = GetTileMode();
        const DataFormat dfmt = GetDataFmt();
        if (!alt_tile_mode || dfmt == DataFormat::FormatInvalid ||
            !IsMacroTiled(GetArrayMode(tile_mode))) {
            return 0;
        }
        const auto macro =
            CalculateMacrotileMode(tile_mode, NumBitsPerElement(dfmt), NumSamples());
        const u32 banks = GetAltNumBanks(macro);
        return u8((((banks - 1) << 4) & base_address) >> 4);
    }

    /// The type without arrays and samples.
    ImageType GetBaseType() const noexcept {
        switch (const ImageType t = GetType()) {
        case ImageType::Color1DArray:
            return ImageType::Color1D;
        case ImageType::Color2DArray:
        case ImageType::Color2DMsaa:
        case ImageType::Color2DMsaaArray:
            return ImageType::Color2D;
        default:
            return t;
        }
    }

    /// The type of a view an instruction makes (`is_array`: it addresses layers). Cubes stay
    /// arrays either way.
    ImageType GetViewType(bool is_array) const noexcept {
        const ImageType t = GetType();
        if (IsCube() || is_array) {
            return t;
        }
        switch (t) {
        case ImageType::Color1DArray:
            return ImageType::Color1D;
        case ImageType::Color2DArray:
            return ImageType::Color2D;
        case ImageType::Color2DMsaaArray:
            return ImageType::Color2DMsaa;
        default:
            return t;
        }
    }

    /// Levels of such a view (at least one).
    [[nodiscard]] u32 NumViewLevels(bool is_array) const noexcept {
        const ImageType t = GetViewType(is_array);
        if (t == ImageType::Color2DMsaa || t == ImageType::Color2DMsaaArray) {
            return 1;
        }
        const u32 end = std::min<u32>(u32(last_level) + 1, NumLevels());
        return end > base_level ? end - u32(base_level) : 1;
    }

    /// Layers of such a view (at least one).
    [[nodiscard]] u32 NumViewLayers(bool is_array) const noexcept {
        switch (GetViewType(is_array)) {
        case ImageType::Color3D:
        case ImageType::Color2DMsaa:
        case ImageType::Color2D:
        case ImageType::Color1D:
            return 1;
        default: {
            const u32 end = std::min<u32>(u32(last_array) + 1, NumLayers());
            return end > base_array ? end - u32(base_array) : 1;
        }
        }
    }
};
static_assert(sizeof(Image) == 32);

enum class ClampMode : u64 {
    BB_SHARP_CLAMP_MODES(BB_X_VALUE)
};

enum class AnisoRatio : u64 {
    BB_SHARP_ANISO_RATIOS(BB_X_NAME)
};

enum class DepthCompare : u64 {
    BB_SHARP_DEPTH_COMPARES(BB_X_VALUE)
};

enum class FilterMode : u64 {
    BB_SHARP_FILTER_MODES(BB_X_VALUE)
};

enum class Filter : u64 {
    BB_SHARP_FILTERS(BB_X_VALUE)
};

constexpr bool IsAnisoFilter(Filter filter) {
    return filter == Filter::AnisoPoint || filter == Filter::AnisoLinear;
}

enum class MipFilter : u64 {
    BB_SHARP_MIP_FILTERS(BB_X_VALUE)
};

enum class BorderColor : u64 {
    BB_SHARP_BORDER_COLORS(BB_X_VALUE)
};

/// S#: a sampler.
struct Sampler {
    BB_SHARP_SAMPLER_HEAD(BB_X_FIELD)



    BB_SHARP_SAMPLER_TAIL(BB_X_FIELD)


    explicit operator bool() const noexcept {
        u64 raw[2];
        std::memcpy(raw, this, sizeof(raw));
        return raw[0] != 0 || raw[1] != 0;
    }
    bool Valid() const noexcept {
        return true;
    }
    bool operator==(const Sampler& other) const noexcept {
        return std::memcmp(&other, this, sizeof(Sampler)) == 0;
    }

    /// Signed 6.8 fixed point.
    float LodBias() const noexcept {
        return float(s16(u16(lod_bias << 2)) >> 2) / 256.0f;
    }
    /// Unsigned 4.8 fixed point.
    float MinLod() const noexcept {
        return float(min_lod) / 256.0f;
    }
    float MaxLod() const noexcept {
        return float(max_lod) / 256.0f;
    }
    float MaxAniso() const {
        // 3 bits, 0..4 valid: a stale S# read ahead (draw preparation) may hold 5..7; clamped
        // like the hardware's 16x cap instead of ending the session.
        const u32 ratio = std::min(u32(max_aniso), u32(AnisoRatio::Sixteen));
        return float(1u << ratio);
    }
};
static_assert(sizeof(Sampler) == 16);

} // namespace Gcn

template <>
struct fmt::formatter<Gcn::ImageType> : fmt::formatter<std::string_view> {
    auto format(Gcn::ImageType type, format_context& ctx) const {
        return fmt::formatter<std::string_view>::format(Gcn::NameOf(type), ctx);
    }
};
