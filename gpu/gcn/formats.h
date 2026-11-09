// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the data and number formats of buffers, images and render targets (Sea Islands
// ISA, "Data and Image Formats"), their component swizzles, and how the translator maps the ones
// Vulkan lacks (the remaps: a component order or number format Vulkan has, plus a conversion the
// shaders apply).
#pragma once

#include <array>
#include <string_view>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/types.h"
#include "gcn/xmacro.h"

namespace Gcn {


// Data and number formats: the numbers are the hardware's (Sea Islands ISA tables 8.3, 8.4).
#define BB_FMT_DATA_FORMATS(X)                                                                   \
    X(FormatInvalid, 0) X(Format8, 1) X(Format16, 2) X(Format8_8, 3) X(Format32, 4)               \
    X(Format16_16, 5) X(Format10_11_11, 6) X(Format11_11_10, 7) X(Format10_10_10_2, 8)            \
    X(Format2_10_10_10, 9) X(Format8_8_8_8, 10) X(Format32_32, 11) X(Format16_16_16_16, 12)       \
    X(Format32_32_32, 13) X(Format32_32_32_32, 14) X(Format5_6_5, 16) X(Format1_5_5_5, 17)        \
    X(Format5_5_5_1, 18) X(Format4_4_4_4, 19) X(Format8_24, 20) X(Format24_8, 21)                 \
    X(FormatX24_8_32, 22) X(FormatGB_GR, 32) X(FormatBG_RG, 33) X(Format5_9_9_9, 34)              \
    X(FormatBc1, 35) X(FormatBc2, 36) X(FormatBc3, 37) X(FormatBc4, 38) X(FormatBc5, 39)          \
    X(FormatBc6, 40) X(FormatBc7, 41) X(FormatFmask8_S2_F1, 44) X(FormatFmask8_S4_F1, 45)         \
    X(FormatFmask8_S8_F1, 46) X(FormatFmask8_S2_F2, 47) X(FormatFmask8_S4_F2, 48)                 \
    X(FormatFmask8_S4_F4, 49) X(FormatFmask16_S16_F1, 50) X(FormatFmask16_S8_F2, 51)              \
    X(FormatFmask32_S16_F2, 52) X(FormatFmask32_S8_F4, 53) X(FormatFmask32_S8_F8, 54)             \
    X(FormatFmask64_S16_F4, 55) X(FormatFmask64_S16_F8, 56) X(Format4_4, 57) X(Format6_5_5, 58)   \
    X(Format1, 59) X(Format1_Reversed, 60) X(Format32_As_8, 61) X(Format32_As_8_8, 62)            \
    X(Format32_As_32_32_32_32, 63)

#define BB_FMT_NUMBER_FORMATS(X)                                                                  \
    X(Unorm, 0) X(Snorm, 1) X(Uscaled, 2) X(Sscaled, 3) X(Uint, 4) X(Sint, 5) X(SnormNz, 6)      \
    X(Float, 7) X(Srgb, 9) X(Ubnorm, 10) X(UbnormNz, 11) X(Ubint, 12) X(Ubscaled, 13)

#define BB_FMT_NUMBER_CLASSES(X) X(Float, 0) X(Sint, 1) X(Uint, 2)
#define BB_FMT_COMP_SWIZZLES(X)                                                                   \
    X(Zero, 0) X(One, 1) X(Red, 4) X(Green, 5) X(Blue, 6) X(Alpha, 7)
#define BB_FMT_NUMBER_CONVERSIONS(X)                                                              \
    X(None, 0) X(UintToUscaled, 1) X(SintToSscaled, 2) X(UnormToUbnorm, 3) X(Sint8ToSnormNz, 4)   \
    X(Sint16ToSnormNz, 5) X(Uint32ToUnorm, 6) X(SrgbToNorm, 7)

#define BB_FMT_MAPPING_FIELDS(X) X(CompSwizzle, r) X(CompSwizzle, g) X(CompSwizzle, b)            \
    X(CompSwizzle, a)

enum class DataFormat : u32 {
    BB_FMT_DATA_FORMATS(BB_X_VALUE)
};

enum class NumberFormat : u32 {
    BB_FMT_NUMBER_FORMATS(BB_X_VALUE)
};

/// How a shader sees a format's values.
enum class NumberClass : u8 {
    BB_FMT_NUMBER_CLASSES(BB_X_VALUE)
};

/// A destination component's source (DST_SEL).
enum class CompSwizzle : u8 {
    BB_FMT_COMP_SWIZZLES(BB_X_VALUE)
};

/// What the shaders do to a value read or written in the Vulkan format chosen for a remapped one.
enum class NumberConversion : u32 {
    BB_FMT_NUMBER_CONVERSIONS(BB_X_VALUE)
};

/// The four destination selects of a resource.
union CompMapping {
    struct {
        BB_FMT_MAPPING_FIELDS(BB_X_ALIAS)
    };
    std::array<CompSwizzle, 4> array;

    bool operator==(const CompMapping& bine_other) const {
        return bine_other.array == array;
    }

    /// The four values a read of `data` (r, g, b, a) gives.
    template <typename T>
    [[nodiscard]] auto Apply(const std::array<T, 4>& bine_data) const -> std::array<T, 4> {
        std::array<T, 4> bine_out;
        for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
            const u32 bine_sel = u32(array[bine_i]);
            bine_out[bine_i] = bine_sel >= u32(CompSwizzle::Red) ? bine_data[bine_sel - u32(CompSwizzle::Red)]
                                                  : T(bine_sel == u32(CompSwizzle::One) ? 1 : 0);
        }
        return bine_out;
    }

    /// A write mask of destination components as a mask of source components.
    [[nodiscard]] u32 ApplyMask(u32 bine_mask) const {
        u32 bine_out = 0;
        for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
            bine_out |= ((bine_mask >> bine_i) & 1) << Map(bine_i);
        }
        return bine_out;
    }

    /// The selects that undo this one (components nothing selects read zero).
    [[nodiscard]] CompMapping Inverse() const {
        CompMapping bine_out{};
        for (u32 bine_source = 0; bine_source < 4; ++bine_source) {
            bine_out.array[bine_source] = CompSwizzle::Zero;
            for (u32 bine_i = 0; bine_i < 4; ++bine_i) {
                if (u32(array[bine_i]) == u32(CompSwizzle::Red) + bine_source) {
                    bine_out.array[bine_source] = CompSwizzle(u32(CompSwizzle::Red) + bine_i);
                    break;
                }
            }
        }
        return bine_out;
    }

    /// The source component of destination `comp` (constants keep their own index).
    [[nodiscard]] u32 Map(u32 bine_comp) const {
        const u32 bine_sel = u32(array[bine_comp]);
        return bine_sel >= u32(CompSwizzle::Red) ? bine_sel - u32(CompSwizzle::Red) : bine_comp;
    }
};

inline constexpr CompMapping IdentityMapping = {
    .r{CompSwizzle::Red},
    .g{CompSwizzle::Green},
    .b{CompSwizzle::Blue},
    .a{CompSwizzle::Alpha},
};

constexpr bool IsBlockCoded(DataFormat bine_format) {
    return bine_format <= DataFormat::FormatBc7 && bine_format >= DataFormat::FormatBc1;
}

constexpr bool IsFmask(DataFormat bine_format) {
    return bine_format <= DataFormat::FormatFmask64_S16_F8 && bine_format >= DataFormat::FormatFmask8_S2_F1;
}

constexpr bool Is32BitPerComponent(DataFormat bine_format) {
    return bine_format == DataFormat::Format32 || bine_format == DataFormat::Format32_32 ||
           bine_format == DataFormat::Format32_32_32 || bine_format == DataFormat::Format32_32_32_32;
}

/// Packed formats stored with the components in the reverse order of a Vulkan format.
constexpr DataFormat RemapDataFormat(DataFormat bine_format) {
    switch (bine_format) {
    case DataFormat::Format5_5_5_1:
        return DataFormat::Format1_5_5_5;
    case DataFormat::Format10_10_10_2:
        return DataFormat::Format2_10_10_10;
    case DataFormat::Format11_11_10:
        return DataFormat::Format10_11_11;
    default:
        return bine_format;
    }
}

/// The number format of the Vulkan format used (the difference made up by NumberConversion).
constexpr NumberFormat RemapNumberFormat(NumberFormat bine_format, DataFormat bine_dataFormat) {
    switch (bine_format) {
    case NumberFormat::Srgb:
        // BC4/BC5 hold non-color data and BC6 HDR floats: none has an sRGB Vulkan format.
        return bine_dataFormat == DataFormat::FormatBc4 || bine_dataFormat == DataFormat::FormatBc5 ||
                       bine_dataFormat == DataFormat::FormatBc6
                   ? NumberFormat::Unorm
                   : bine_format;
    case NumberFormat::Float:
        // 8-bit float: games read the stencil of a depth-stencil image this way. As uint it
        // matches the stencil format and passes the bits through.
        return bine_dataFormat == DataFormat::Format8 ? NumberFormat::Uint : bine_format;
    case NumberFormat::Ubnorm:
        return NumberFormat::Unorm;
    case NumberFormat::SnormNz:
    case NumberFormat::Sscaled:
        return NumberFormat::Sint;
    case NumberFormat::Uscaled:
        return NumberFormat::Uint;
    case NumberFormat::Unorm:
        // 32-bit unorm has no Vulkan format: read as uint, scaled in the shader.
        return Is32BitPerComponent(bine_dataFormat) ? NumberFormat::Uint : bine_format;
    default:
        return bine_format;
    }
}

/// The component order of the Vulkan format used, as destination selects.
constexpr CompMapping RemapSwizzle(DataFormat bine_format, CompMapping bine_swizzle) {
    const CompSwizzle bine_in[4] = {bine_swizzle.r, bine_swizzle.g, bine_swizzle.b, bine_swizzle.a};
    const auto bine_order = [&bine_in](u32 bine_r, u32 bine_g, u32 bine_b, u32 bine_a) {
        return CompMapping{.r = bine_in[bine_r], .g = bine_in[bine_g], .b = bine_in[bine_b], .a = bine_in[bine_a]};
    };
    // One component: the PS4 shows it as R or A as the selects say, Vulkan only as R.
    const auto bine_alphaToRed = [](CompSwizzle bine_sel) {
        return bine_sel == CompSwizzle::Alpha ? CompSwizzle::Red : bine_sel;
    };
    switch (bine_format) {
    case DataFormat::Format1_5_5_5:
    case DataFormat::Format11_11_10:
    case DataFormat::Format5_6_5:
        return bine_order(2, 1, 0, 3);
    case DataFormat::Format10_10_10_2:
        return bine_order(3, 2, 1, 0);
    case DataFormat::Format4_4_4_4:
        return bine_order(1, 2, 3, 0);
    case DataFormat::Format8:
    case DataFormat::Format16:
    case DataFormat::Format32:
        return CompMapping{.r = bine_alphaToRed(bine_in[0]),
                           .g = bine_alphaToRed(bine_in[1]),
                           .b = bine_alphaToRed(bine_in[2]),
                           .a = bine_alphaToRed(bine_in[3])};
    default:
        return bine_swizzle;
    }
}

constexpr NumberConversion MapNumberConversion(NumberFormat bine_numFmt, DataFormat bine_dataFmt) {
    // These three map to one conversion whatever the data format is.
    if (bine_numFmt == NumberFormat::Uscaled) {
        return NumberConversion::UintToUscaled;
    }
    if (bine_numFmt == NumberFormat::Sscaled) {
        return NumberConversion::SintToSscaled;
    }
    if (bine_numFmt == NumberFormat::Ubnorm) {
        return NumberConversion::UnormToUbnorm;
    }
    switch (bine_numFmt) {
    case NumberFormat::Srgb:
        return bine_dataFmt == DataFormat::FormatBc6 ? NumberConversion::SrgbToNorm
                                                 : NumberConversion::None;
    case NumberFormat::Unorm:
        return Is32BitPerComponent(bine_dataFmt) ? NumberConversion::Uint32ToUnorm
                                             : NumberConversion::None;
    case NumberFormat::SnormNz:
        switch (bine_dataFmt) {
        case DataFormat::Format16_16_16_16:
        case DataFormat::Format16_16:
        case DataFormat::Format16:
            return NumberConversion::Sint16ToSnormNz;
        case DataFormat::Format8_8_8_8:
        case DataFormat::Format8_8:
        case DataFormat::Format8:
            return NumberConversion::Sint8ToSnormNz;
        default:
            // No real descriptor has it; a half-written one read ahead by a draw-preparation
            // worker can (#166). Nothing to convert: a specialization keyed by it never matches.
            return NumberConversion::None;
        }
    default:
        return NumberConversion::None;
    }
}

constexpr NumberClass GetNumberClass(NumberFormat bine_nfmt) {
    return bine_nfmt == NumberFormat::Sint   ? NumberClass::Sint
           : bine_nfmt == NumberFormat::Uint ? NumberClass::Uint
                                        : NumberClass::Float;
}

constexpr bool IsRgb(CompSwizzle bine_swizzle) {
    return bine_swizzle == CompSwizzle::Green || bine_swizzle == CompSwizzle::Blue ||
           bine_swizzle == CompSwizzle::Red;
}

constexpr bool IsInteger(NumberFormat bine_nfmt) {
    return bine_nfmt == NumberFormat::Uint || bine_nfmt == NumberFormat::Sint;
}

std::string_view NameOf(NumberFormat bine_fmt);
std::string_view NameOf(DataFormat bine_fmt);

/// Bits per element, components and bits per block (a texel, or a 4x4 block of compressed
/// formats). Reserved formats: no components, ~0 bits.
u32 NumBitsPerElement(DataFormat bine_format);
u32 NumComponents(DataFormat bine_format);
u32 NumBitsPerBlock(DataFormat bine_format);

} // namespace Gcn

template <>
struct fmt::formatter<Gcn::DataFormat> : fmt::formatter<std::string_view> {
    auto format(Gcn::DataFormat bine_fmt, format_context& bine_ctx) const {
        return fmt::formatter<std::string_view>::format(Gcn::NameOf(bine_fmt), bine_ctx);
    }
};

template <>
struct fmt::formatter<Gcn::NumberFormat> : fmt::formatter<std::string_view> {
    auto format(Gcn::NumberFormat bine_fmt, format_context& bine_ctx) const {
        return fmt::formatter<std::string_view>::format(Gcn::NameOf(bine_fmt), bine_ctx);
    }
};
