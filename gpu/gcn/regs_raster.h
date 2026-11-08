// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the rasterizer's registers (PA_*): clipping, culling and polygon modes, viewports
// and scissors, multisampling.
#pragma once

#include <algorithm>

#include "common/types.h"
#include "gcn/regs_gfx7.inc"

namespace Gcn {

inline constexpr u32 NUM_VIEWPORTS = 16;
inline constexpr u32 NUM_CLIP_PLANES = 6;

enum class ClipSpace : u32 {
    MinusWToW = 0,
    ZeroToW = 1,
};

enum class PrimKillCond : u32 {
    AllVtx = 0,
    AnyVtx = 1,
};

/// PA_CL_CLIP_CNTL.
struct ClipperControl {
    GCN_FIELDS_ClipperControl

    /// Depth clipping on at both planes (one plane alone cannot be expressed: off).
    bool ZclipEnable() const {
        return !zclip_near_disable && !zclip_far_disable;
    }
};

enum class PolygonMode : u32 {
    Point = 0,
    Line = 1,
    Fill = 2,
};

enum class ProvokingVtxLast : u32 {
    First = 0,
    Last = 1,
};

enum class CullMode : u32 {
    None = 0,
    Front = 1,
    Back = 2,
    FrontAndBack = 3,
};

enum class FrontFace : u32 {
    CounterClockwise = 0,
    Clockwise = 1,
};

/// PA_SU_SC_MODE_CNTL.
struct PolygonControl {
    GCN_FIELDS_PolygonControl

    PolygonMode PolyMode() const {
        return enable_polygon_mode ? polygon_mode_front : PolygonMode::Fill;
    }
    CullMode CullingMode() const {
        return CullMode(cull_front | cull_back << 1);
    }
    bool NeedsBias() const {
        return enable_polygon_offset_back || enable_polygon_offset_front ||
               enable_polygon_offset_para;
    }
};

/// PA_CL_VS_OUT_CNTL.
struct VsOutputControl {
    GCN_FIELDS_VsOutputControl

    bool IsClipDistEnabled(u32 index) const {
        return (clip_distance_enable >> index) & 1;
    }
    bool IsCullDistEnabled(u32 index) const {
        return (cull_distance_enable >> index) & 1;
    }
};

/// PA_SU_LINE_CNTL: the width in 1/8 pixels.
struct LineControl {
    u32 width_fixed_point;

    float Width() const {
        return float(width_fixed_point) / 8.0f;
    }
};

/// PA_SC_MODE_CNTL_0.
struct ModeControl {
    GCN_FIELDS_ModeControl
};

/// PA_SC_SCREEN_SCISSOR_TL/BR: signed corners.
struct Scissor {
    struct {
        s16 top_left_x;
        s16 top_left_y;
    };
    struct {
        s16 bottom_right_x;
        s16 bottom_right_y;
    };

    static u16 Clamp(s16 value) {
        return u16(std::max<s16>(0, value));
    }
    u32 GetWidth() const {
        return u32(Clamp(bottom_right_x) - Clamp(top_left_x));
    }
    u32 GetHeight() const {
        return u32(Clamp(bottom_right_y) - Clamp(top_left_y));
    }
};

/// PA_SC_WINDOW_OFFSET.
struct WindowOffset {
    s32 window_x_offset : 16;
    s32 window_y_offset : 16;
};

/// PA_SC_WINDOW_SCISSOR, PA_SC_GENERIC_SCISSOR, PA_SC_VPORT_SCISSOR_n: TL and BR registers.
struct ViewportScissor {
    struct {
        u16 top_left_x : 15;
        u16 top_left_y : 15;
        u16 window_offset_disable : 1;
    };
    struct {
        u16 bottom_right_x : 15;
        u16 bottom_right_y : 15;
    };

    u32 GetWidth() const {
        return bottom_right_x - top_left_x;
    }
    u32 GetHeight() const {
        return bottom_right_y - top_left_y;
    }
};

/// PA_SC_VPORT_ZMIN/ZMAX_n.
struct ViewportDepth {
    float zmin;
    float zmax;
};

/// PA_CL_VPORT_XSCALE_n..ZOFFSET_n.
struct ViewportBounds {
    float xscale;
    float xoffset;
    float yscale;
    float yoffset;
    float zscale;
    float zoffset;
};

/// PA_CL_VTE_CNTL.
struct ViewportControl {
    GCN_FIELDS_ViewportControl
};

/// PA_CL_UCP_n_X..W.
struct ClipUserData {
    u32 data_x;
    u32 data_y;
    u32 data_z;
    u32 data_w;
};

/// PA_SC_AA_CONFIG.
struct AaConfig {
    GCN_FIELDS_AaConfig

    u32 NumSamples() const {
        return 1u << msaa_num_samples;
    }
};

} // namespace Gcn
