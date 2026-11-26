// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: surface tiling of the PS4 GPU. A surface names one of 32 tile modes (the
// GB_TILE_MODE table the system programs: array mode, micro tile mode, pipes, splits) and,
// macro tiled, one of 16 macro tile modes (GB_MACROTILE_MODE: banks and their shape). The
// "alt" values are the table of the PS4 Pro's 16-pipe layout.
#pragma once

#include <string_view>

#include "platform/ps4_core_api.h"
#include "gcn/xmacro.h"

namespace Gcn {

inline constexpr size_t NUM_TILE_MODES = 32;

// The pipe configurations, named and numbered as on the hardware.
#define BB_GCN_PIPE_CONFIGS(X)                                                                    \
    X(P2, 0)                                                                                      \
    X(P4_8x16, 4)                                                                                 \
    X(P4_16x16, 5)                                                                                \
    X(P4_16x32, 6)                                                                                \
    X(P4_32x32, 7)                                                                                \
    X(P8_16x16_8x16, 8)                                                                           \
    X(P8_16x32_8x16, 9)                                                                           \
    X(P8_32x32_8x16, 10)                                                                          \
    X(P8_16x32_16x16, 11)                                                                         \
    X(P8_32x32_16x16, 12)                                                                         \
    X(P8_32x32_16x32, 13)                                                                         \
    X(P8_32x64_32x32, 14)                                                                         \
    X(P16_32x32_8x16, 16)                                                                         \
    X(P16_32x32_16x16, 17)                                                                        \
    X(P16, 18)

enum class PipeConfig : u32 {
    BB_GCN_PIPE_CONFIGS(BB_X_VALUE)
};

// How a 256-byte tile is laid out before it splits into pipes.
#define BB_GCN_MICRO_TILES(X)                                                                     \
    X(Display, 0)                                                                                 \
    X(Thin, 1)                                                                                    \
    X(Depth, 2)                                                                                   \
    X(Rotated, 3)                                                                                 \
    X(Thick, 4)

enum class MicroTileMode : u32 {
    BB_GCN_MICRO_TILES(BB_X_VALUE)
};

// The macro tile shapes: (banks in x) x (banks in y) _ (elements per bank), with the duplicate
// variants the API also numbers.
#define BB_GCN_MACRO_TILES(X)                                                                     \
    X(Mode_1x4_16, 0)                                                                             \
    X(Mode_1x2_16, 1)                                                                             \
    X(Mode_1x1_16, 2)                                                                             \
    X(Mode_1x1_16_Dup, 3)                                                                         \
    X(Mode_1x1_8, 4)                                                                              \
    X(Mode_1x1_4, 5)                                                                              \
    X(Mode_1x1_2, 6)                                                                              \
    X(Mode_1x1_2_Dup, 7)                                                                          \
    X(Mode_1x8_16, 8)                                                                             \
    X(Mode_1x4_16_Dup, 9)                                                                         \
    X(Mode_1x2_16_Dup, 10)                                                                        \
    X(Mode_1x1_16_Dup2, 11)                                                                       \
    X(Mode_1x1_8_Dup, 12)                                                                         \
    X(Mode_1x1_4_Dup, 13)                                                                         \
    X(Mode_1x1_2_Dup2, 14)                                                                        \
    X(Mode_1x1_2_Dup3, 15)

enum class MacroTileMode : u32 {
    BB_GCN_MACRO_TILES(BB_X_VALUE)
};

// The array modes: 0 and 1 linear, then tiled 1D/2D/3D shapes, the PRT (sparse) ones included.
#define BB_GCN_ARRAY_MODES(X)                                                                     \
    X(ArrayLinearGeneral, 0)                                                                      \
    X(ArrayLinearAligned, 1)                                                                      \
    X(Array1DTiledThin1, 2)                                                                       \
    X(Array1DTiledThick, 3)                                                                       \
    X(Array2DTiledThin1, 4)                                                                       \
    X(ArrayPrtTiledThin1, 5)                                                                      \
    X(ArrayPrt2DTiledThin1, 6)                                                                    \
    X(Array2DTiledThick, 7)                                                                       \
    X(Array2DTiledXThick, 8)                                                                      \
    X(ArrayPrtTiledThick, 9)                                                                      \
    X(ArrayPrt2DTiledThick, 10)                                                                   \
    X(ArrayPrt3DTiledThin1, 11)                                                                   \
    X(Array3DTiledThin1, 12)                                                                      \
    X(Array3DTiledThick, 13)                                                                      \
    X(Array3DTiledXThick, 14)                                                                     \
    X(ArrayPrt3DTiledThick, 15)

enum class ArrayMode : u32 {
    BB_GCN_ARRAY_MODES(BB_X_VALUE)
};

// The 32 tile modes of the GB_TILE_MODE table.
#define BB_GCN_TILE_MODES(X)                                                                      \
    X(Depth2DThin64, 0)                                                                           \
    X(Depth2DThin128, 1)                                                                          \
    X(Depth2DThin256, 2)                                                                          \
    X(Depth2DThin512, 3)                                                                          \
    X(Depth2DThin1K, 4)                                                                           \
    X(Depth1DThin, 5)                                                                             \
    X(Depth2DThinPrt256, 6)                                                                       \
    X(Depth2DThinPrt1K, 7)                                                                        \
    X(DisplayLinearAligned, 8)                                                                    \
    X(Display1DThin, 9)                                                                           \
    X(Display2DThin, 10)                                                                          \
    X(DisplayThinPrt, 11)                                                                         \
    X(Display2DThinPrt, 12)                                                                       \
    X(Thin1DThin, 13)                                                                             \
    X(Thin2DThin, 14)                                                                             \
    X(Thin3DThin, 15)                                                                             \
    X(ThinThinPrt, 16)                                                                            \
    X(Thin2DThinPrt, 17)                                                                          \
    X(Thin3DThinPrt, 18)                                                                          \
    X(Thick1DThick, 19)                                                                           \
    X(Thick2DThick, 20)                                                                           \
    X(Thick3DThick, 21)                                                                           \
    X(ThickThickPrt, 22)                                                                          \
    X(Thick2DThickPrt, 23)                                                                        \
    X(Thick3DThickPrt, 24)                                                                        \
    X(Thick2DXThick, 25)                                                                          \
    X(Thick3DXThick, 26)                                                                          \
    X(DisplayLinearGeneral, 31)

enum class TileMode : u32 {
    BB_GCN_TILE_MODES(BB_X_VALUE)
};

#undef BB_GCN_PIPE_CONFIGS
#undef BB_GCN_MICRO_TILES
#undef BB_GCN_MACRO_TILES
#undef BB_GCN_ARRAY_MODES
#undef BB_GCN_TILE_MODES

std::string_view NameOf(TileMode tile_mode);

// One query per field of a tile/macro/array mode.
#define BB_GCN_TILE_QUERY(result, name, argument) result name(argument);
BB_GCN_TILE_QUERY(u32, GetSampleSplit, TileMode)
BB_GCN_TILE_QUERY(u32, GetTileSplitHw, TileMode)
BB_GCN_TILE_QUERY(ArrayMode, GetArrayMode, TileMode)
BB_GCN_TILE_QUERY(PipeConfig, GetAltPipeConfig, TileMode)
BB_GCN_TILE_QUERY(MicroTileMode, GetMicroTileMode, TileMode)
BB_GCN_TILE_QUERY(PipeConfig, GetPipeConfig, TileMode)
BB_GCN_TILE_QUERY(u32, GetAltBankHeight, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetAltMacrotileAspect, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetAltNumBanks, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetBankHeight, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetBankWidth, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetMacrotileAspect, MacroTileMode)
BB_GCN_TILE_QUERY(u32, GetNumBanks, MacroTileMode)
BB_GCN_TILE_QUERY(bool, IsMacroTiled, ArrayMode)
BB_GCN_TILE_QUERY(bool, IsPrt, ArrayMode)
BB_GCN_TILE_QUERY(u32, GetMicroTileThickness, ArrayMode)
BB_GCN_TILE_QUERY(u32, GetPipeCount, PipeConfig)
#undef BB_GCN_TILE_QUERY

/// Bytes of a tile before it splits across DRAM rows.
u32 CalculateTileSplit(TileMode mode, ArrayMode array, MicroTileMode micro, u32 bpp);
/// The macro tile mode the system's table gives a macro tiled surface of `bpp` bits per element.
MacroTileMode CalculateMacrotileMode(TileMode mode, u32 bpp, u32 samples);

} // namespace Gcn
