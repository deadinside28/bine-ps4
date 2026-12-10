// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the rasterizer's registers (PA_*): clipping, culling and polygon modes, viewports
// and scissors, multisampling.
#pragma once

#include <algorithm>

#include "platform/ps4_core_api.h"
#include "gcn/regs_gfx7.inc"
#include "gcn/xmacro.h"

namespace Gcn {

inline constexpr u32 NUM_VIEWPORTS{16};
inline constexpr u32 NUM_CLIP_PLANES{6};

#define BB_PA_CLIP_SPACES(X) X(MinusWToW, 0) X(ZeroToW, 1)
#define BB_PA_KILL_CONDS(X) X(AllVtx, 0) X(AnyVtx, 1)
enum class ClipSpace : u32 {
    BB_PA_CLIP_SPACES(BB_X_VALUE)
};
enum class PrimKillCond : u32 {
    BB_PA_KILL_CONDS(BB_X_VALUE)
};
#undef BB_PA_CLIP_SPACES
#undef BB_PA_KILL_CONDS

/// PA_CL_CLIP_CNTL.
struct ClipperControl {
    GCN_FIELDS_ClipperControl

    /// Depth clipping on at both planes (one plane alone cannot be expressed: off).
    bool ZclipEnable() const {
        return !(zclip_near_disable || zclip_far_disable);
    }
};

#define BB_PA_POLYGON_MODES(X) X(Point, 0) X(Line, 1) X(Fill, 2)
#define BB_PA_PROVOKING(X) X(First, 0) X(Last, 1)
#define BB_PA_CULL_MODES(X) X(None, 0) X(Front, 1) X(Back, 2) X(FrontAndBack, 3)
#define BB_PA_FRONT_FACES(X) X(CounterClockwise, 0) X(Clockwise, 1)
enum class PolygonMode : u32 {
    BB_PA_POLYGON_MODES(BB_X_VALUE)
};
enum class ProvokingVtxLast : u32 {
    BB_PA_PROVOKING(BB_X_VALUE)
};
enum class CullMode : u32 {
    BB_PA_CULL_MODES(BB_X_VALUE)
};
enum class FrontFace : u32 {
    BB_PA_FRONT_FACES(BB_X_VALUE)
};
#undef BB_PA_POLYGON_MODES
#undef BB_PA_PROVOKING
#undef BB_PA_CULL_MODES
#undef BB_PA_FRONT_FACES

/// PA_SU_SC_MODE_CNTL.
struct PolygonControl {
    GCN_FIELDS_PolygonControl

    PolygonMode PolyMode() const {
        return enable_polygon_mode != 0 ? polygon_mode_front : PolygonMode::Fill;
    }
    CullMode CullingMode() const {
        return static_cast<CullMode>((cull_back << 1) | cull_front);
    }
    bool NeedsBias() const {
        return enable_polygon_offset_para || enable_polygon_offset_front ||
               enable_polygon_offset_back;
    }
};

/// PA_CL_VS_OUT_CNTL.
struct VsOutputControl {
    GCN_FIELDS_VsOutputControl

    bool IsClipDistEnabled(u32 index) const {
        return ((clip_distance_enable >> index) & 1u) != 0;
    }
    bool IsCullDistEnabled(u32 index) const {
        return ((cull_distance_enable >> index) & 1u) != 0;
    }
};

/// PA_SU_LINE_CNTL: the width in 1/8 pixels.
struct LineControl {
    BB_X_PLAIN(u32, width_fixed_point)

    float Width() const {
        return static_cast<float>(width_fixed_point) * 0.125f;
    }
};

/// PA_SC_MODE_CNTL_0.
struct ModeControl {
    GCN_FIELDS_ModeControl
};

/// PA_SC_SCREEN_SCISSOR_TL/BR: signed corners.
struct Scissor {
    struct {
        BB_X_PLAIN(s16, top_left_x)
        BB_X_PLAIN(s16, top_left_y)
    };
    struct {
        BB_X_PLAIN(s16, bottom_right_x)
        BB_X_PLAIN(s16, bottom_right_y)
    };

    static u16 Clamp(s16 value) {
        return value > 0 ? static_cast<u16>(value) : u16{0};
    }
    u32 GetWidth() const {
        const u16 right = Clamp(bottom_right_x);
        const u16 left = Clamp(top_left_x);
        return u32(right) - u32(left);
    }
    u32 GetHeight() const {
        const u16 bottom = Clamp(bottom_right_y);
        const u16 top = Clamp(top_left_y);
        return u32(bottom) - u32(top);
    }
};

/// PA_SC_WINDOW_OFFSET.
struct WindowOffset {
    BB_X_FIELD(s32, window_x_offset, 16)
    BB_X_FIELD(s32, window_y_offset, 16)
};

/// PA_SC_WINDOW_SCISSOR, PA_SC_GENERIC_SCISSOR, PA_SC_VPORT_SCISSOR_n: TL and BR registers.
struct ViewportScissor {
    struct {
        BB_X_FIELD(u16, top_left_x, 15)
        BB_X_FIELD(u16, top_left_y, 15)
        BB_X_FIELD(u16, window_offset_disable, 1)
    };
    struct {
        BB_X_FIELD(u16, bottom_right_x, 15)
        BB_X_FIELD(u16, bottom_right_y, 15)
    };

    u32 GetWidth() const {
        return u32(bottom_right_x) - u32(top_left_x);
    }
    u32 GetHeight() const {
        return u32(bottom_right_y) - u32(top_left_y);
    }
};

/// PA_SC_VPORT_ZMIN/ZMAX_n.
struct ViewportDepth {
    BB_X_PLAIN(float, zmin)
    BB_X_PLAIN(float, zmax)
};

/// PA_CL_VPORT_XSCALE_n..ZOFFSET_n.
struct ViewportBounds {
    BB_X_PLAIN(float, xscale)
    BB_X_PLAIN(float, xoffset)
    BB_X_PLAIN(float, yscale)
    BB_X_PLAIN(float, yoffset)
    BB_X_PLAIN(float, zscale)
    BB_X_PLAIN(float, zoffset)
};

/// PA_CL_VTE_CNTL.
struct ViewportControl {
    GCN_FIELDS_ViewportControl
};

/// PA_CL_UCP_n_X..W.
struct ClipUserData {
    BB_X_PLAIN(u32, data_x)
    BB_X_PLAIN(u32, data_y)
    BB_X_PLAIN(u32, data_z)
    BB_X_PLAIN(u32, data_w)
};

[[nodiscard]] inline bool DynamicUserClipPlanes() {
    static const bool enabled = !bb_env_off("BB_V2_DYNAMIC_USER_CLIP_PLANES");
    return enabled;
}

/// PA_SC_AA_CONFIG.
struct AaConfig {
    GCN_FIELDS_AaConfig

    u32 NumSamples() const {
        return u32{1} << msaa_num_samples;
    }
};

} // namespace Gcn
