// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the render target registers: color buffers and blending (CB_*), depth and
// stencil (DB_*).
#pragma once

#include <array>

#include "common/assert.h"
#include "common/types.h"
#include "gcn/regs_gfx7.inc"
#include "gcn/xmacro.h"
#include "gcn/formats.h"
#include "gcn/tiling.h"

namespace Gcn {


// Register enum values (CB_*, DB_*): the numbers are the hardware's.
#define BB_TGT_BLEND_FACTORS(X)                                                                   \
    X(Zero, 0) X(One, 1) X(SrcColor, 2) X(OneMinusSrcColor, 3) X(SrcAlpha, 4)                     \
    X(OneMinusSrcAlpha, 5) X(DstAlpha, 6) X(OneMinusDstAlpha, 7) X(DstColor, 8)                   \
    X(OneMinusDstColor, 9) X(SrcAlphaSaturate, 10) X(ConstantColor, 13)                          \
    X(OneMinusConstantColor, 14) X(Src1Color, 15) X(InvSrc1Color, 16) X(Src1Alpha, 17)            \
    X(InvSrc1Alpha, 18) X(ConstantAlpha, 19) X(OneMinusConstantAlpha, 20)

#define BB_TGT_BLEND_FUNCS(X)                                                                     \
    X(Add, 0) X(Subtract, 1) X(Min, 2) X(Max, 3) X(ReverseSubtract, 4)

#define BB_TGT_OPERATION_MODES(X)                                                                 \
    X(Disable, 0) X(Normal, 1) X(EliminateFastClear, 2) X(Resolve, 3) X(Err, 4)                   \
    X(FmaskDecompress, 5)

#define BB_TGT_LOGIC_OPS(X)                                                                       \
    X(Clear, 0x00) X(Nor, 0x11) X(AndInverted, 0x22) X(CopyInverted, 0x33) X(AndReverse, 0x44)    \
    X(Invert, 0x55) X(BrushXor, 0x5a) X(Xor, 0x66) X(Nand, 0x77) X(And, 0x88) X(Equiv, 0x99)     \
    X(Noop, 0xAA) X(OrInverted, 0xBB) X(Copy, 0xCC) X(OrReverse, 0xDD) X(Or, 0xEE) X(Set, 0xFF)

#define BB_TGT_COMPONENTS(X)                                                                      \
    X(ComponentR, 1u << 0) X(ComponentG, 1u << 1) X(ComponentB, 1u << 2) X(ComponentA, 1u << 3)

#define BB_TGT_ENDIAN_SWAPS(X) X(None, 0) X(Swap8In16, 1) X(Swap8In32, 2) X(Swap8In64, 3)
#define BB_TGT_SWAP_MODES(X)                                                                      \
    X(Standard, 0) X(Alternate, 1) X(StandardReverse, 2) X(AlternateReverse, 3)
#define BB_TGT_ROUND_MODES(X) X(ByHalf, 0) X(Truncate, 1)
#define BB_TGT_Z_ORDERS(X) X(LateZ, 0) X(EarlyZLateZ, 1) X(ReZ, 2) X(EarlyZReZ, 3)
#define BB_TGT_CONSERVATIVE_DEPTHS(X) X(Any, 0) X(LessThanZ, 1) X(GreaterThanZ, 2)
#define BB_TGT_COMPARE_FUNCS(X)                                                                   \
    X(Never, 0) X(Less, 1) X(Equal, 2) X(LessEqual, 3) X(Greater, 4) X(NotEqual, 5)              \
    X(GreaterEqual, 6) X(Always, 7)
#define BB_TGT_STENCIL_FUNCS(X)                                                                   \
    X(Keep, 0) X(Zero, 1) X(Ones, 2) X(ReplaceTest, 3) X(ReplaceOp, 4) X(AddClamp, 5)             \
    X(SubClamp, 6) X(Invert, 7) X(AddWrap, 8) X(SubWrap, 9) X(And, 10) X(Or, 11) X(Xor, 12)      \
    X(Nand, 13) X(Nor, 14) X(Xnor, 15)
#define BB_TGT_FORCE_ENABLES(X) X(Off, 0) X(Enable, 1) X(Disable, 2)
#define BB_TGT_FORCE_SUMMS(X) X(Off, 0) X(MinZ, 1) X(MaxZ, 2) X(Both, 3)
#define BB_TGT_Z_FORMATS(X) X(Invalid, 0) X(Z16, 1) X(Z32Float, 3)
#define BB_TGT_STENCIL_FORMATS(X) X(Invalid, 0) X(Stencil8, 1)

inline constexpr u32 NUM_COLOR_BUFFERS{8};

/// CB_BLEND_RED..ALPHA.
using BlendConstants = std::array<float, 4>;

/// CB_BLEND0_CONTROL..7.
struct BlendControl {
    enum class BlendFactor : u32 {
        BB_TGT_BLEND_FACTORS(BB_X_VALUE)
    };
    enum class BlendFunc : u32 {
        BB_TGT_BLEND_FUNCS(BB_X_VALUE)
    };

    GCN_FIELDS_BlendControl

    bool operator==(const BlendControl& other) const = default;
};

/// CB_COLOR_CONTROL.
struct ColorControl {
    enum class OperationMode : u32 {
        BB_TGT_OPERATION_MODES(BB_X_VALUE)
    };
    /// ROP3 codes of the logic operations.
    enum class LogicOp : u32 {
        BB_TGT_LOGIC_OPS(BB_X_VALUE)
    };

    GCN_FIELDS_ColorControl
};

/// CB_TARGET_MASK / CB_SHADER_MASK: four component bits per target.
struct ColorBufferMask {
    enum ColorComponent : u32 {
        BB_TGT_COMPONENTS(BB_X_VALUE)
    };

    u32 raw;

    u32 GetMask(u32 buf_id) const {
        return (raw >> (buf_id * 4)) & 0xf;
    }
    void SetMask(u32 buf_id, u32 mask) {
        const u32 shift = buf_id * 4;
        raw = (raw & ~(0xfu << shift)) | (mask << shift);
    }
};

/// CB_COLOR0_BASE..CB_COLOR0_CLEAR_WORD1 (+ two unused): one color target, 15 registers apart.
struct ColorBuffer {
    enum class EndianSwap : u32 {
        BB_TGT_ENDIAN_SWAPS(BB_X_VALUE)
    };
    enum class SwapMode : u32 {
        BB_TGT_SWAP_MODES(BB_X_VALUE)
    };
    enum class RoundMode : u32 {
        BB_TGT_ROUND_MODES(BB_X_VALUE)
    };

    u32 base_address; ///< 256-byte units
    struct {
        GCN_FIELDS_ColorBuffer_pitch
    } pitch;
    struct {
        GCN_FIELDS_ColorBuffer_slice
    } slice;
    struct {
        GCN_FIELDS_ColorBuffer_view
    } view;
    union Color0Info {
        u32 raw;
        struct {
            GCN_FIELDS_ColorBuffer_Color0Info
        };
    } info;
    union Color0Attrib {
        u32 raw;
        struct {
            GCN_FIELDS_ColorBuffer_Color0Attrib
        };
    } attrib;
    u32 pad0;
    u32 cmask_base_address;
    struct {
        GCN_FIELDS_ColorBuffer_cmask_slice
    } cmask_slice;
    u32 fmask_base_address;
    struct {
        GCN_FIELDS_ColorBuffer_fmask_slice
    } fmask_slice;
    u32 clear_word0;
    u32 clear_word1;
    std::array<u32, 2> pad1;

    /// Bound: an address and a format.
    explicit operator bool() const {
        return base_address && info.format;
    }

    u32 Pitch() const {
        return (pitch.tile_max + 1) * 8;
    }
    u32 Height() const {
        return ((slice.tile_max + 1) * 64) / Pitch();
    }
    /// Linear general surfaces keep the low address byte in the view's first slice.
    u64 Address() const {
        const u64 low = info.linear_general ? (view.slice_start & 0xff) : 0;
        return (u64(base_address) << 8) | low;
    }
    VAddr CmaskAddress() const {
        return VAddr(u64(cmask_base_address) * 256);
    }
    VAddr FmaskAddress() const {
        return VAddr(u64(fmask_base_address) * 256);
    }
    u32 NumSamples() const {
        return u32(1) << attrib.num_fragments_log2;
    }
    u32 BaseSlice() const {
        return info.linear_general ? 0u : view.slice_start;
    }
    u32 NumSlices() const {
        return 1 + view.slice_max;
    }
    u32 GetColorSliceSize() const {
        const u32 bytes_per_element = NumBitsPerBlock(DataFormat(info.format)) / 8;
        return bytes_per_element * (slice.tile_max + 1) * 64 * NumSamples();
    }

    TileMode GetTileMode() const {
        return info.linear_general ? TileMode::DisplayLinearGeneral : attrib.tile_mode_index;
    }
    bool IsTiled() const {
        const TileMode mode = GetTileMode();
        return mode != TileMode::DisplayLinearAligned && mode != TileMode::DisplayLinearGeneral;
    }

    DataFormat GetDataFmt() const {
        return RemapDataFormat(DataFormat(info.format));
    }
    /// Color buffers say SnormNz where textures say Srgb.
    NumberFormat GetFixedNumberFormat() const {
        const NumberFormat fixed{info.number_type};
        return fixed == NumberFormat::SnormNz ? NumberFormat::Srgb : fixed;
    }
    NumberFormat GetNumberFmt() const {
        const NumberFormat fixed = GetFixedNumberFormat();
        return RemapNumberFormat(fixed, DataFormat(info.format));
    }
    NumberConversion GetNumberConversion() const {
        const DataFormat format = DataFormat(info.format);
        return MapNumberConversion(GetFixedNumberFormat(), format);
    }

    /// The components the target stores, by COMP_SWAP and component count.
    CompMapping Swizzle() const {
        using enum CompSwizzle;
        // [swap][components - 1]: which shader output component lands in r, g, b, a.
        static constexpr CompSwizzle Table[4][4][4] = {
            // Standard
            {{Red, Zero, Zero, Zero},
             {Red, Green, Zero, Zero},
             {Red, Green, Blue, Zero},
             {Red, Green, Blue, Alpha}},
            // Alternate
            {{Green, Zero, Zero, Zero},
             {Red, Alpha, Zero, Zero},
             {Red, Green, Alpha, Zero},
             {Blue, Green, Red, Alpha}},
            // StandardReverse
            {{Blue, Zero, Zero, Zero},
             {Green, Red, Zero, Zero},
             {Blue, Green, Red, Zero},
             {Alpha, Blue, Green, Red}},
            // AlternateReverse
            {{Alpha, Zero, Zero, Zero},
             {Alpha, Red, Zero, Zero},
             {Alpha, Green, Red, Zero},
             {Alpha, Red, Green, Blue}},
        };
        const auto format = DataFormat(info.format);
        const u32 components = NumComponents(format);
        if (components == 0) {
            return {.r = Zero, .g = Zero, .b = Zero, .a = Zero};
        }
        const auto& sel = Table[u32(info.comp_swap)][components - 1];
        return RemapSwizzle(format, {.r = sel[0], .g = sel[1], .b = sel[2], .a = sel[3]});
    }
};

enum class ZOrder : u32 {
    BB_TGT_Z_ORDERS(BB_X_VALUE)
};

enum class ConservativeDepth : u32 {
    BB_TGT_CONSERVATIVE_DEPTHS(BB_X_VALUE)
};

/// DB_SHADER_CONTROL.
struct DepthShaderControl {
    GCN_FIELDS_DepthShaderControl
};

enum class CompareFunc : u32 {
    BB_TGT_COMPARE_FUNCS(BB_X_VALUE)
};

/// DB_DEPTH_CONTROL.
struct DepthControl {
    GCN_FIELDS_DepthControl
};

enum class StencilFunc : u32 {
    BB_TGT_STENCIL_FUNCS(BB_X_VALUE)
};

/// DB_STENCIL_CONTROL.
struct StencilControl {
    GCN_FIELDS_StencilControl
};

/// DB_STENCILREFMASK / _BF.
struct StencilRefMask {
    u8 stencil_test_val;
    u8 stencil_mask;
    u8 stencil_write_mask;
    u8 stencil_op_val;
};

/// DB_RENDER_CONTROL.
struct DepthRenderControl {
    GCN_FIELDS_DepthRenderControl
};

/// DB_DEPTH_VIEW.
struct DepthView {
    GCN_FIELDS_DepthView

    u32 NumSlices() const {
        return 1 + slice_max;
    }
};

enum class ForceEnable : u32 {
    BB_TGT_FORCE_ENABLES(BB_X_VALUE)
};

enum class ForceSumm : u32 {
    BB_TGT_FORCE_SUMMS(BB_X_VALUE)
};

/// DB_RENDER_OVERRIDE.
struct DepthRenderOverride {
    GCN_FIELDS_DepthRenderOverride
};

/// DB_EQAA.
struct Eqaa {
    GCN_FIELDS_Eqaa
};

/// DB_Z_INFO..DB_DEPTH_SLICE: the depth and stencil target.
struct DepthBuffer {
    enum class ZFormat : u32 {
        BB_TGT_Z_FORMATS(BB_X_VALUE)
    };
    enum class StencilFormat : u32 {
        BB_TGT_STENCIL_FORMATS(BB_X_VALUE)
    };

    struct ZInfo {
        GCN_FIELDS_DepthBuffer_ZInfo
    } z_info;
    struct {
        GCN_FIELDS_DepthBuffer_stencil_info
    } stencil_info;
    u32 z_read_base; ///< 256-byte units, as the bases below
    u32 stencil_read_base;
    u32 z_write_base;
    u32 stencil_write_base;
    struct {
        GCN_FIELDS_DepthBuffer_depth_size
    } depth_size;
    struct {
        GCN_FIELDS_DepthBuffer_depth_slice
    } depth_slice;

    u64 DepthAddress() const {
        return u64(z_read_base) * 256;
    }
    u64 StencilAddress() const {
        return u64(stencil_read_base) * 256;
    }
    u64 DepthWriteAddress() const {
        return u64(z_write_base) * 256;
    }
    u64 StencilWriteAddress() const {
        return u64(stencil_write_base) * 256;
    }

    bool DepthValid() const {
        return z_info.format != ZFormat::Invalid && DepthAddress() != 0;
    }
    bool StencilValid() const {
        return stencil_info.format != StencilFormat::Invalid && StencilAddress() != 0;
    }
    bool DepthWriteValid() const {
        return z_info.format != ZFormat::Invalid && DepthWriteAddress() != 0;
    }
    bool StencilWriteValid() const {
        return stencil_info.format != StencilFormat::Invalid && StencilWriteAddress() != 0;
    }

    u32 Pitch() const {
        return (depth_size.pitch_tile_max + 1) * 8;
    }
    u32 Height() const {
        return 8 * (depth_size.height_tile_max + 1);
    }
    u32 NumSamples() const {
        return u32(1) << z_info.num_samples;
    }
    u32 NumBits() const {
        return z_info.format == ZFormat::Z32Float ? 32u : 16u;
    }
    u32 GetDepthSliceSize() const {
        ASSERT(z_info.format != ZFormat::Invalid);
        return (depth_slice.tile_max + 1) * 64 * (NumBits() / 8) * NumSamples();
    }

    TileMode GetTileMode() const {
        return TileMode(z_info.tile_mode_index);
    }
    bool IsTiled() const {
        const TileMode mode = GetTileMode();
        return mode != TileMode::DisplayLinearAligned && mode != TileMode::DisplayLinearGeneral;
    }
};

/// TA_BC_BASE: the border colors of samplers that use custom ones.
struct BorderColorBuffer {
    u64 base_addr : 40; ///< 256-byte units

    template <typename T = VAddr>
    T Address() const {
        return std::bit_cast<T>(u64(base_addr) << 8);
    }
};

/// A render target's size the driver gives in a NOP hint after CB/DB setup.
union CbDbExtent {
    struct {
        u16 width;
        u16 height;
    };
    u32 raw;

    bool Valid() const {
        return raw != 0;
    }
};

} // namespace Gcn
