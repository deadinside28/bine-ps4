// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the vertex grouper's registers (VGT_*): primitives and indices, the shader stages
// in use, geometry shaders, tessellation and stream-out.
#pragma once

#include <bit>

#include "common/assert.h"
#include "common/types.h"
#include "gcn/regs_gfx7.inc"

namespace Gcn {

/// VGT_PRIMITIVE_TYPE.
enum class PrimitiveType : u32 {
    None = 0,
    PointList = 1,
    LineList = 2,
    LineStrip = 3,
    TriangleList = 4,
    TriangleFan = 5,
    TriangleStrip = 6,
    PatchPrimitive = 9,
    AdjLineList = 10,
    AdjLineStrip = 11,
    AdjTriangleList = 12,
    AdjTriangleStrip = 13,
    RectList = 17,
    LineLoop = 18,
    QuadList = 19,
    QuadStrip = 20,
    Polygon = 21,
};

/// VGT_DMA_BASE_HI, VGT_DMA_BASE: the index buffer.
struct IndexBufferBase {
    u32 base_addr_hi : 8;
    u32 base_addr_lo;

    template <typename T = VAddr>
    T Address() const {
        return std::bit_cast<T>(u64(base_addr_lo & ~1u) | u64(base_addr_hi) << 32);
    }
};

enum class IndexType : u32 {
    Index16 = 0,
    Index32 = 1,
};

enum class IndexSwapMode : u32 {
    None = 0,
    Swap16 = 1,
    Swap32 = 2,
    SwapWord = 3,
};

/// VGT_DMA_INDEX_TYPE.
union IndexBufferType {
    u32 raw;
    struct {
        IndexType index_type : 2;
        IndexSwapMode swap_mode : 2;
    };
};

/// VGT_NUM_INSTANCES (zero draws one).
struct VgtNumInstances {
    u32 num_instances;

    u32 NumInstances() const {
        return num_instances == 0 ? 1 : num_instances;
    }
};

/// PA_SU_POLY_OFFSET_DB_FMT_CNTL..BACK_OFFSET.
struct PolygonOffset {
    float depth_bias;
    float front_scale;
    float front_offset;
    float back_scale;
    float back_offset;
};

/// A register holding an address in 256-byte units.
struct Address {
    u32 address;

    VAddr GetAddress() const {
        return u64(address) << 8;
    }
};

/// VGT_SHADER_STAGES_EN.
union ShaderStageEnable {
    enum VgtStages : u32 {
        Vs = 0u, ///< the vertex shader alone
        EsGs = 0xB0u,
        LsHs = 0x45u,
        LsHsEsGs = 0xAD,
    };

    VgtStages raw;
    struct {
        GCN_FIELDS_ShaderStageEnable
    };

    /// By the stage order of Regs::ProgramForStage (pixel and vertex always run).
    bool IsStageEnabled(u32 stage) const {
        switch (stage) {
        case 0:
        case 1:
            return true;
        case 2:
            return gs_en;
        case 3:
            return es_en;
        case 4:
            return hs_en;
        case 5:
            return ls_en;
        default:
            UNREACHABLE_MSG("stage {}", stage);
        }
    }
};

/// VGT_GS_INSTANCE_CNT.
union GsInstances {
    u32 raw;
    struct {
        GCN_FIELDS_GsInstances
    };

    bool IsEnabled() const {
        return enable && count > 0;
    }
};

enum class GsOutputPrimitiveType : u32 {
    PointList = 0,
    LineStrip = 1,
    TriangleStrip = 2,
};

/// VGT_GSVS_RING_OFFSET_n.
union RingOffset {
    u32 raw;
    struct {
        GCN_FIELDS_RingOffset
    };

    u32 GetOffset() const {
        return offset;
    }
};

/// VGT_GS_OUT_PRIM_TYPE.
union GsOutPrimitiveType {
    u32 raw;
    struct {
        GCN_FIELDS_GsOutPrimitiveType
    };

    GsOutputPrimitiveType GetPrimitiveType(u32 stream) const {
        ASSERT_MSG(stream < 4, "stream {}", stream);
        if (!unique_type_per_stream) {
            return outprim_type;
        }
        return GsOutputPrimitiveType((raw >> (stream * 6)) & 0x3f);
    }
};

enum class GsScenario : u32 {
    Off = 0,
    ScenarioA = 1,
    ScenarioB = 2,
    ScenarioG = 3,
    ScenarioC = 4,
};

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
    u32 raw;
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

enum class TessellationType : u32 {
    Isoline = 0,
    Triangle = 1,
    Quad = 2,
};

enum class TessellationPartitioning : u32 {
    Integer = 0,
    Pow2 = 1,
    FracOdd = 2,
    FracEven = 3,
};

enum class TessellationTopology : u32 {
    Point = 0,
    Line = 1,
    TriangleCw = 2,
    TriangleCcw = 3,
};

/// VGT_TF_PARAM.
struct TessellationConfig {
    GCN_FIELDS_TessellationConfig
};

/// VGT_TF_MEMORY_BASE.
struct TessFactorMemoryBase {
    u32 base; ///< 256-byte units

    u64 MemoryBase() const {
        return u64(base) << 8;
    }
};

/// VGT_HOS_MAX_TESS_LEVEL, VGT_HOS_MIN_TESS_LEVEL.
struct TessFactorClamp {
    float hs_max_tess;
    float hs_min_tess;
};

} // namespace Gcn
