// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_FAST_PASS_TARGETS remembers the render targets PrepareRenderState resolved for the
// previous draw of an open render pass. While the target registers, the render-target extents,
// the image registry generation and the upscaler's state are unchanged, the same ImageIds and
// descriptions come back without the six FindTargetMemoized lookups; BeginRendering then skips
// MakeBeginSignature (the pass memo itself is unchanged). Nothing about buffer or image contents
// is cached.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>

#include "common/types.h"
#include "gcn/regs.h"
#include "shim/bb_env.h"
#include "textures/texture_cache.h"

namespace Vulkan::PassTargetFastPath {

enum class Mode : u8 {
    Off,
    On,
    Verify,
};

/// BB_FAST_PASS_TARGETS (default on): =0 the fast path is not used, =verify every hit is checked
/// against the full PrepareRenderState and BeginRendering.
inline Mode GetMode() {
    static const Mode mode = [] {
        const char* value = bb_env("BB_FAST_PASS_TARGETS");
        if (value == nullptr || value[0] == '\0') {
            return Mode::On;
        }
        if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0) {
            return Mode::Off;
        }
        if (std::strcmp(value, "verify") == 0) {
            return Mode::Verify;
        }
        return Mode::On;
    }();
    return mode;
}

struct Key {
    u32 mrt_mask = 0;
    u8 num_samples = 0;
    std::array<u8, Gcn::NUM_COLOR_BUFFERS> color_samples{};
    u32 motion_vectors = 0;

    std::array<Gcn::ColorBuffer, Gcn::NUM_COLOR_BUFFERS> color_buffers{};
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> cb_extent{};
    Gcn::CbDbExtent db_extent{};
    Gcn::ColorControl color_control{};
    Gcn::ColorBufferMask color_target_mask{};
    Gcn::DepthRenderControl depth_render_control{};
    Gcn::DepthControl depth_control{};
    Gcn::DepthBuffer depth_buffer{};
    Gcn::DepthView depth_view{};
    VAddr depth_htile = 0;
    Gcn::ViewportBounds viewport{};
    Gcn::ViewportControl viewport_control{};
    Gcn::ClipperControl clipper_control{};

    u64 generation = 0;
    bool scene_started = false;
    bool upscaler_enabled = false;
    bool raster_scaling = false;
    u8 camera_mode = 0;
    u64 upscaler_state = 0;
    u64 inf_taa_state = 0;
    /// Bumped whenever BeginRendering's memo state is replaced: a snapshot from an older pass
    /// memo must never satisfy the fast path.
    u64 memo_epoch = 0;
};

struct Snap {
    Key key;
    std::array<VideoCore::ImageId, Gcn::NUM_COLOR_BUFFERS> cb_ids{};
    std::array<VideoCore::TextureCache::ImageDesc, Gcn::NUM_COLOR_BUFFERS> cb_descs{};
    VideoCore::ImageId db_id{};
    VideoCore::TextureCache::ImageDesc db_desc{};
};

inline void CaptureKey(Key& bine_key, const Gcn::Regs& bine_regs, u32 bine_mrtMask,
                       u8 bine_numSamples,
                       const std::array<u8, Gcn::NUM_COLOR_BUFFERS>& bine_colorSamples,
                       u32 bine_motionVectors,
                       const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& bine_cbExtent,
                       Gcn::CbDbExtent bine_dbExtent, u64 bine_generation, bool bine_sceneStarted,
                       bool bine_upscalerEnabled, bool bine_rasterScaling, u64 bine_upscalerState,
                       u64 bine_infTaaState, u8 bine_cameraMode, u64 bine_memoEpoch) {
    bine_key = {};
    bine_key.mrt_mask = bine_mrtMask;
    bine_key.num_samples = bine_numSamples;
    bine_key.color_samples = bine_colorSamples;
    bine_key.motion_vectors = bine_motionVectors;
    const u32 bine_numColor = std::bit_width(bine_mrtMask);
    std::memcpy(bine_key.color_buffers.data(), bine_regs.color_buffers,
                bine_numColor * sizeof(Gcn::ColorBuffer));
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        bine_key.cb_extent[bine_cb] = bine_cbExtent[bine_cb];
    }
    bine_key.db_extent = bine_dbExtent;
    std::memcpy(&bine_key.color_control, &bine_regs.color_control, sizeof(bine_key.color_control));
    bine_key.color_target_mask = bine_regs.color_target_mask;
    std::memcpy(&bine_key.depth_render_control, &bine_regs.depth_render_control,
                sizeof(bine_key.depth_render_control));
    std::memcpy(&bine_key.depth_control, &bine_regs.depth_control, sizeof(bine_key.depth_control));
    bine_key.depth_buffer = bine_regs.depth_buffer;
    bine_key.depth_view = bine_regs.depth_view;
    bine_key.depth_htile = bine_regs.depth_htile_data_base.GetAddress();
    bine_key.viewport = bine_regs.viewports[0];
    std::memcpy(&bine_key.viewport_control, &bine_regs.viewport_control,
                sizeof(bine_key.viewport_control));
    std::memcpy(&bine_key.clipper_control, &bine_regs.clipper_control,
                sizeof(bine_key.clipper_control));
    bine_key.generation = bine_generation;
    bine_key.scene_started = bine_sceneStarted;
    bine_key.upscaler_enabled = bine_upscalerEnabled;
    bine_key.raster_scaling = bine_rasterScaling;
    bine_key.camera_mode = bine_cameraMode;
    bine_key.upscaler_state = bine_upscalerState;
    bine_key.inf_taa_state = bine_infTaaState;
    bine_key.memo_epoch = bine_memoEpoch;
}

inline bool Matches(const Key& bine_key, const Gcn::Regs& bine_regs, u32 bine_mrtMask,
                    u8 bine_numSamples,
                    const std::array<u8, Gcn::NUM_COLOR_BUFFERS>& bine_colorSamples,
                    u32 bine_motionVectors,
                    const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& bine_cbExtent,
                    Gcn::CbDbExtent bine_dbExtent, u64 bine_generation, bool bine_sceneStarted,
                    bool bine_upscalerEnabled, bool bine_rasterScaling, u64 bine_upscalerState,
                    u64 bine_infTaaState, u8 bine_cameraMode, u64 bine_memoEpoch,
                    bool bine_tmaskInPass = false) {
    if (bine_key.mrt_mask != bine_mrtMask || bine_key.num_samples != bine_numSamples ||
        bine_key.motion_vectors != bine_motionVectors ||
        bine_key.color_samples != bine_colorSamples) {
        return false;
    }
    const u32 bine_numColor = std::bit_width(bine_mrtMask);
    if (bine_numColor > Gcn::NUM_COLOR_BUFFERS) {
        return false;
    }
    if (std::memcmp(bine_key.color_buffers.data(), bine_regs.color_buffers,
                    bine_numColor * sizeof(Gcn::ColorBuffer)) != 0) {
        return false;
    }
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        if (bine_key.cb_extent[bine_cb].raw != bine_cbExtent[bine_cb].raw) {
            return false;
        }
    }
    if (bine_key.db_extent.raw != bine_dbExtent.raw ||
        std::memcmp(&bine_key.color_control, &bine_regs.color_control,
                    sizeof(bine_key.color_control)) != 0 ||
        (!bine_tmaskInPass &&
         bine_key.color_target_mask.raw != bine_regs.color_target_mask.raw) ||
        std::memcmp(&bine_key.depth_render_control, &bine_regs.depth_render_control,
                    sizeof(bine_key.depth_render_control)) != 0 ||
        std::memcmp(&bine_key.depth_control, &bine_regs.depth_control,
                    sizeof(bine_key.depth_control)) != 0 ||
        std::memcmp(&bine_key.depth_buffer, &bine_regs.depth_buffer,
                    sizeof(bine_key.depth_buffer)) != 0 ||
        std::memcmp(&bine_key.depth_view, &bine_regs.depth_view, sizeof(bine_key.depth_view)) != 0 ||
        bine_key.depth_htile != bine_regs.depth_htile_data_base.GetAddress() ||
        std::memcmp(&bine_key.viewport, &bine_regs.viewports[0], sizeof(bine_key.viewport)) != 0 ||
        std::memcmp(&bine_key.viewport_control, &bine_regs.viewport_control,
                    sizeof(bine_key.viewport_control)) != 0 ||
        std::memcmp(&bine_key.clipper_control, &bine_regs.clipper_control,
                    sizeof(bine_key.clipper_control)) != 0) {
        return false;
    }
    return bine_key.generation == bine_generation && bine_key.scene_started == bine_sceneStarted &&
           bine_key.upscaler_enabled == bine_upscalerEnabled &&
           bine_key.raster_scaling == bine_rasterScaling &&
           bine_key.camera_mode == bine_cameraMode &&
           bine_key.upscaler_state == bine_upscalerState &&
           bine_key.inf_taa_state == bine_infTaaState && bine_key.memo_epoch == bine_memoEpoch;
}

} // namespace Vulkan::PassTargetFastPath
