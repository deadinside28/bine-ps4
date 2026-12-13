// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader ABI v2: state a shader module no longer depends on is passed as Vulkan
// specialization constants when BB_SPEC_CONST=1 (docs/SHADER_ABI_V2.ru.md step 1).
#pragma once

#include <array>
#include <span>
#include <utility>

#include "shader/runtime_info.h"

namespace Shader::AbiV2 {

// One u32 per specialization constant. Fragment shaders use the color-export block.
inline constexpr u32 ColorSwizzleBase = 0;        // [0, 32): 8 MRTs * 4 destinations
inline constexpr u32 ColorExportFormatBase = 32;  // [32, 40): one ShaderExportFormat per MRT
inline constexpr u32 ColorConversionBase = 40;    // [40, 48): one NumberConversion per MRT
inline constexpr u32 ColorSelfScaleBase = 48;     // [48, 56): one bool per MRT
inline constexpr u32 SpecConstantCount = 56;

[[nodiscard]] constexpr u32 ColorSwizzleSpecId(u32 cb, u32 component) {
    return ColorSwizzleBase + cb * 4 + component;
}
[[nodiscard]] constexpr u32 ColorExportFormatSpecId(u32 cb) {
    return ColorExportFormatBase + cb;
}
[[nodiscard]] constexpr u32 ColorConversionSpecId(u32 cb) {
    return ColorConversionBase + cb;
}
[[nodiscard]] constexpr u32 ColorSelfScaleSpecId(u32 cb) {
    return ColorSelfScaleBase + cb;
}
static_assert(ColorSelfScaleSpecId(MaxColorBuffers - 1) < SpecConstantCount);

/// BB_SPEC_CONST=1: the generator emits specialization constants and the module key ignores the
/// fields they carry. Off: the previous compile-time path, unchanged.
[[nodiscard]] bool Enabled();

/// Fills `values` for a graphics pipeline. `color_buffers` is the pipeline key's (the values the
/// draw had), so preloaded pipelines get the same values as the first compile.
void FillColorConstants(std::span<u32> values,
                        const std::array<PsColorBuffer, MaxColorBuffers>& color_buffers);

/// Fills `values` from `color_buffers` for MRTs present in `active_mrt_mask` and substitutes
/// canonical identity ABGR_32 values for unexported MRTs that the compiled SPIR-V never reads.
void FillCanonicalColorConstants(
    std::span<u32> values,
    const std::array<PsColorBuffer, MaxColorBuffers>& color_buffers,
    u32 active_mrt_mask);

/// Zeroes the runtime info the specialization comparison and the cached metadata keep for the
/// fields passed as specialization constants (the generator still sees their real values).
void NormalizeRuntimeInfo(RuntimeInfo& runtime_info);

/// RuntimeInfo equality with the specialization-constant fields ignored.
[[nodiscard]] bool RuntimeInfoEquals(const RuntimeInfo& a, const RuntimeInfo& b);

// --- BB_GPL_FS_DYNAMIC_SPEC: dynamic FragmentShader color-export encoding --------------------
// Push-constant `draw_id` layout for Ready single-stage draws when BB_GPL_FS_DYNAMIC_SPEC=1:
//   - ~0u (`DynamicColorSpecNoRow`): no draw row (`ReadyCompactNoRow`), falls back to Preset 0
//   - bits [0..17]  (`DynamicColorSpecRowMask`): 18-bit PrepArena row slot [0..262143]
//   - bits [18..29] (`DynamicColorSpecInlineShift`): 4 x 3-bit Tier-1 preset indices (MRTs 0..3)
//   - bit  30       (`DynamicColorSpecRowFallbackBit`): Tier-2 full 8-MRT packed words in
//                   `ReadyGpuDrawRow::clip_planes` dwords [16..23] (clip planes 4 & 5)
//   - bit  31: reserved for `ReadyMultiDrawPinnedRowBit` (0x80000000u)
inline constexpr u32 DynamicColorSpecNoRow = ~u32{0};
inline constexpr u32 DynamicColorSpecRowBits = 18u;
inline constexpr u32 DynamicColorSpecRowMask = (1u << DynamicColorSpecRowBits) - 1u; // 0x0003FFFFu
inline constexpr u32 DynamicColorSpecInlineShift = DynamicColorSpecRowBits;          // 18u
inline constexpr u32 DynamicColorSpecRowFallbackBit = 0x40000000u;                   // bit 30
inline constexpr u32 DynamicColorSpecRowClipDwordBase = 16u;                         // clip_planes[16..23]
inline constexpr u32 DynamicColorSpecPresetCount = 8u;
inline constexpr u32 DynamicColorSpecWordSentinel = 0x40000000u;                     // normalized IEEE-754 float [2.0f, 512.0f)

[[nodiscard]] constexpr u32 PackMrtColorSpecWord(u32 sw0, u32 sw1, u32 sw2, u32 sw3,
                                                 u32 export_fmt, u32 num_conv,
                                                 u32 self_scale) noexcept {
    return DynamicColorSpecWordSentinel |
           ((sw0 & 0xFu) << 0) |
           ((sw1 & 0xFu) << 4) |
           ((sw2 & 0xFu) << 8) |
           ((sw3 & 0xFu) << 12) |
           ((export_fmt & 0x1Fu) << 16) |
           ((num_conv & 0xFu) << 21) |
           ((self_scale & 0x1u) << 25);
}

[[nodiscard]] constexpr u32 PackMrtFromSpecValues(std::span<const u32> spec56, u32 cb) noexcept {
    if (cb >= MaxColorBuffers || spec56.size() < SpecConstantCount) {
        return DynamicColorSpecWordSentinel;
    }
    return PackMrtColorSpecWord(
        spec56[ColorSwizzleSpecId(cb, 0)],
        spec56[ColorSwizzleSpecId(cb, 1)],
        spec56[ColorSwizzleSpecId(cb, 2)],
        spec56[ColorSwizzleSpecId(cb, 3)],
        spec56[ColorExportFormatSpecId(cb)],
        spec56[ColorConversionSpecId(cb)],
        spec56[ColorSelfScaleSpecId(cb)] != 0u ? 1u : 0u);
}

[[nodiscard]] inline const std::array<u32, DynamicColorSpecPresetCount>&
DynamicColorSpecPresetWords() noexcept {
    static const std::array<u32, DynamicColorSpecPresetCount> presets = [] {
        std::array<PsColorBuffer, MaxColorBuffers> cbs{};
        for (auto& cb : cbs) {
            cb.data_format = ::Gcn::DataFormat::Format8_8_8_8;
            cb.num_format = ::Gcn::NumberFormat::Unorm;
            cb.num_conversion = ::Gcn::NumberConversion::None;
            cb.export_format = ::Gcn::ShaderExportFormat::ABGR_32;
            cb.swizzle = ::Gcn::IdentityMapping;
            cb.blend_self_scale = false;
        }
        auto bgra = ::Gcn::IdentityMapping;
        std::swap(bgra.array[0], bgra.array[2]);

        // 0: ABGR_32 RGBA, 1: FP16_ABGR RGBA, 2: UNORM16_ABGR RGBA, 3: SNORM16_ABGR RGBA,
        // 4: ABGR_32 BGRA, 5: UNORM16_ABGR BGRA, 6: R_32 RGBA, 7: GR_32 RGBA.
        cbs[1].export_format = static_cast<::Gcn::ShaderExportFormat>(4u);
        cbs[2].export_format = static_cast<::Gcn::ShaderExportFormat>(5u);
        cbs[3].export_format = static_cast<::Gcn::ShaderExportFormat>(6u);
        cbs[4].swizzle = bgra;
        cbs[5].export_format = static_cast<::Gcn::ShaderExportFormat>(5u);
        cbs[5].swizzle = bgra;
        cbs[6].export_format = static_cast<::Gcn::ShaderExportFormat>(1u);
        cbs[7].export_format = static_cast<::Gcn::ShaderExportFormat>(2u);

        std::array<u32, SpecConstantCount> vals{};
        FillColorConstants(vals, cbs);
        std::array<u32, DynamicColorSpecPresetCount> out{};
        for (u32 i = 0; i < DynamicColorSpecPresetCount; ++i) {
            out[i] = PackMrtFromSpecValues(vals, i);
        }
        return out;
    }();
    return presets;
}

struct PackedDynamicColorSpec {
    std::array<u32, MaxColorBuffers> words{};
    u32 draw_id_upper_bits = 0u;
    bool needs_row_fallback = false;
};

[[nodiscard]] inline PackedDynamicColorSpec EncodeDynamicColorSpec(
    const std::array<PsColorBuffer, MaxColorBuffers>& color_buffers,
    u32 active_mrt_mask,
    bool canonical_unexported = true) noexcept {
    PackedDynamicColorSpec out{};
    std::array<u32, SpecConstantCount> spec56{};
    if (canonical_unexported) {
        FillCanonicalColorConstants(spec56, color_buffers, active_mrt_mask);
    } else {
        FillColorConstants(spec56, color_buffers);
    }
    const auto& presets = DynamicColorSpecPresetWords();
    for (u32 cb = 0; cb < MaxColorBuffers; ++cb) {
        out.words[cb] = PackMrtFromSpecValues(spec56, cb);
    }
    u32 inline_bits = 0u;
    bool fallback = false;
    for (u32 cb = 0; cb < 4u; ++cb) {
        if ((active_mrt_mask & (1u << cb)) == 0u) {
            continue;
        }
        u32 matched = DynamicColorSpecPresetCount;
        for (u32 p = 0; p < DynamicColorSpecPresetCount; ++p) {
            if (out.words[cb] == presets[p]) {
                matched = p;
                break;
            }
        }
        if (matched >= DynamicColorSpecPresetCount) {
            fallback = true;
            break;
        }
        inline_bits |= (matched & 0x7u) << (DynamicColorSpecInlineShift + cb * 3u);
    }
    if (!fallback) {
        for (u32 cb = 4u; cb < MaxColorBuffers; ++cb) {
            if ((active_mrt_mask & (1u << cb)) != 0u && out.words[cb] != presets[0]) {
                fallback = true;
                break;
            }
        }
    }
    out.needs_row_fallback = fallback;
    out.draw_id_upper_bits = fallback ? DynamicColorSpecRowFallbackBit : inline_bits;
    return out;
}

[[nodiscard]] constexpr u32 ComposeDynamicColorSpecDrawId(u32 raw_row,
                                                          u32 draw_id_upper_bits) noexcept {
    if (raw_row == DynamicColorSpecNoRow) {
        return DynamicColorSpecNoRow;
    }
    return (raw_row & DynamicColorSpecRowMask) |
           (draw_id_upper_bits & 0x7FFC0000u);
}

} // namespace Shader::AbiV2
