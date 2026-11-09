// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the vertex grouper's registers (VGT_*): primitives and indices, the shader stages
// in use, geometry shaders, tessellation and stream-out.
#pragma once

#include <bit>

#include "common/assert.h"
#include "common/types.h"
#include "gcn/regs_gfx7.inc"
#include "gcn/xmacro.h"

namespace Gcn {

// VGT_PRIMITIVE_TYPE.
#define BB_VGT_PRIMITIVES(X)                                                                      \
    X(None, 0)                                                                                    \
    X(PointList, 1)                                                                               \
    X(LineList, 2)                                                                                \
    X(LineStrip, 3)                                                                               \
    X(TriangleList, 4)                                                                            \
    X(TriangleFan, 5)                                                                             \
    X(TriangleStrip, 6)                                                                           \
    X(PatchPrimitive, 9)                                                                          \
    X(AdjLineList, 10)                                                                            \
    X(AdjLineStrip, 11)                                                                           \
    X(AdjTriangleList, 12)                                                                        \
    X(AdjTriangleStrip, 13)                                                                       \
    X(RectList, 17)                                                                               \
    X(LineLoop, 18)                                                                               \
    X(QuadList, 19)                                                                               \
    X(QuadStrip, 20)                                                                              \
    X(Polygon, 21)

enum class PrimitiveType : u32 {
    BB_VGT_PRIMITIVES(BB_X_VALUE)
};

/// VGT_DMA_BASE_HI, VGT_DMA_BASE: the index buffer.
struct IndexBufferBase {
    BB_X_FIELD(u32, base_addr_hi, 8)
    BB_X_PLAIN(u32, base_addr_lo)

    template <typename T = VAddr>
    T Address() const {
        const u64 low = u64(base_addr_lo) & ~u64{1};
        return std::bit_cast<T>((u64(base_addr_hi) << 32) | low);
    }
};

#define BB_VGT_INDEX_TYPES(X) X(Index16, 0) X(Index32, 1)
enum class IndexType : u32 {
    BB_VGT_INDEX_TYPES(BB_X_VALUE)
};

#define BB_VGT_INDEX_SWAPS(X) X(None, 0) X(Swap16, 1) X(Swap32, 2) X(SwapWord, 3)
enum class IndexSwapMode : u32 {
    BB_VGT_INDEX_SWAPS(BB_X_VALUE)
};

#undef BB_VGT_INDEX_TYPES
#undef BB_VGT_INDEX_SWAPS

/// VGT_DMA_INDEX_TYPE.
union IndexBufferType {
    BB_X_PLAIN(u32, raw)
    struct {
        BB_X_FIELD(IndexType, index_type, 2)
        BB_X_FIELD(IndexSwapMode, swap_mode, 2)
    };
};

/// VGT_NUM_INSTANCES (zero draws one).
struct VgtNumInstances {
    BB_X_PLAIN(u32, num_instances)

    u32 NumInstances() const {
        return num_instances != 0 ? num_instances : 1;
    }
};

/// PA_SU_POLY_OFFSET_DB_FMT_CNTL..BACK_OFFSET.
struct PolygonOffset {
    BB_X_PLAIN(float, depth_bias)
    BB_X_PLAIN(float, front_scale)
    BB_X_PLAIN(float, front_offset)
    BB_X_PLAIN(float, back_scale)
    BB_X_PLAIN(float, back_offset)
};

/// A register holding an address in 256-byte units.
struct Address {
    BB_X_PLAIN(u32, address)

    VAddr GetAddress() const {
        return VAddr{address} * 256;
    }
};

/// VGT_SHADER_STAGES_EN.
union ShaderStageEnable {
#define BB_VGT_STAGE_PATTERNS(X) X(Vs, 0u) X(EsGs, 0xB0u) X(LsHs, 0x45u) X(LsHsEsGs, 0xAD)
    enum VgtStages : u32 {
        BB_VGT_STAGE_PATTERNS(BB_X_VALUE)
    };
#undef BB_VGT_STAGE_PATTERNS

    BB_X_PLAIN(VgtStages, raw)
    struct {
        GCN_FIELDS_ShaderStageEnable
    };

    /// By the stage order of Regs::ProgramForStage (pixel and vertex always run).
    bool IsStageEnabled(u32 stage) const {
        switch (stage) {
        default:
            UNREACHABLE_MSG("stage {}", stage);
        case 4:
            return hs_en;
        case 5:
            return ls_en;
        case 2:
            return gs_en;
        case 3:
            return es_en;
        case 0:
        case 1:
            break;
        }
        return true;
    }
};

/// VGT_GS_INSTANCE_CNT.
union GsInstances {
    BB_X_PLAIN(u32, raw)
    struct {
        GCN_FIELDS_GsInstances
    };

    bool IsEnabled() const {
        return count > 0 && enable;
    }
};

#define BB_VGT_GS_OUTPUTS(X) X(PointList, 0) X(LineStrip, 1) X(TriangleStrip, 2)
enum class GsOutputPrimitiveType : u32 {
    BB_VGT_GS_OUTPUTS(BB_X_VALUE)
};
#undef BB_VGT_GS_OUTPUTS

/// VGT_GSVS_RING_OFFSET_n.
union RingOffset {
    BB_X_PLAIN(u32, raw)
    struct {
        GCN_FIELDS_RingOffset
    };

    u32 GetOffset() const {
        return offset;
    }
};

/// VGT_GS_OUT_PRIM_TYPE.
union GsOutPrimitiveType {
    BB_X_PLAIN(u32, raw)
    struct {
        GCN_FIELDS_GsOutPrimitiveType
    };

    GsOutputPrimitiveType GetPrimitiveType(u32 stream) const {
        ASSERT_MSG(stream < 4, "stream {}", stream);
        if (unique_type_per_stream) {
            return GsOutputPrimitiveType((raw >> (stream * 6)) & 0x3f);
        }
        return outprim_type;
    }
};

#define BB_VGT_GS_SCENARIOS(X)                                                                    \
    X(Off, 0) X(ScenarioA, 1) X(ScenarioB, 2) X(ScenarioG, 3) X(ScenarioC, 4)
enum class GsScenario : u32 {
    BB_VGT_GS_SCENARIOS(BB_X_VALUE)
};
#undef BB_VGT_GS_SCENARIOS

/// VGT_GS_MODE.
struct GsMode {
    GCN_FIELDS_GsMode
};

/// VGT_GS_ONCHIP_CNTL.
struct GsOnchip {
    GCN_FIELDS_GsOnchip
};

/// CP_STRMOUT_CNTL.
struct StreamOutControl {
    GCN_FIELDS_StreamOutControl
};

/// VGT_STRMOUT_CONFIG.
union StreamOutConfig {
    BB_X_PLAIN(u32, raw)
    struct {
        GCN_FIELDS_StreamOutConfig
    };
};

/// VGT_STRMOUT_BUFFER_CONFIG.
struct StreamOutBufferConfig {
    GCN_FIELDS_StreamOutBufferConfig
};

/// VGT_LS_HS_CONFIG.
struct LsHsConfig {
    GCN_FIELDS_LsHsConfig
};

#define BB_VGT_TESS_TYPES(X) X(Isoline, 0) X(Triangle, 1) X(Quad, 2)
#define BB_VGT_TESS_PARTS(X) X(Integer, 0) X(Pow2, 1) X(FracOdd, 2) X(FracEven, 3)
#define BB_VGT_TESS_TOPOS(X) X(Point, 0) X(Line, 1) X(TriangleCw, 2) X(TriangleCcw, 3)
enum class TessellationType : u32 {
    BB_VGT_TESS_TYPES(BB_X_VALUE)
};
enum class TessellationPartitioning : u32 {
    BB_VGT_TESS_PARTS(BB_X_VALUE)
};
enum class TessellationTopology : u32 {
    BB_VGT_TESS_TOPOS(BB_X_VALUE)
};
#undef BB_VGT_TESS_TYPES
#undef BB_VGT_TESS_PARTS
#undef BB_VGT_TESS_TOPOS

/// VGT_TF_PARAM.
struct TessellationConfig {
    GCN_FIELDS_TessellationConfig
};

/// VGT_TF_MEMORY_BASE.
struct TessFactorMemoryBase {
    BB_X_PLAIN(u32, base) ///< 256-byte units

    u64 MemoryBase() const {
        return u64(base) * 256;
    }
};

/// VGT_HOS_MAX_TESS_LEVEL, VGT_HOS_MIN_TESS_LEVEL.
struct TessFactorClamp {
    BB_X_PLAIN(float, hs_max_tess)
    BB_X_PLAIN(float, hs_min_tess)
};

#undef BB_VGT_PRIMITIVES

} // namespace Gcn
