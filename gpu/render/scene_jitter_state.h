// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: the scene and camera state a game's own TAA needs from the draws (BB_INF_TAA_JITTER,
// BB_PASS_DUMP=scene-*): which draws are the scene, where the camera constants are, the frame's
// jitter phase and the last scene pass's targets. Stage A keeps it while it packs draws; stage B
// reads the per-packet copies (DrawWorker::packet_jitter_*). Kept apart from the rasterizer's
// own state so the core does not name a game (docs/PASS_POOL.ru.md, 3b.1).

#pragma once

#include <array>
#include <atomic>

#include "common/types.h"

namespace Vulkan {

struct SceneJitterState {
    /// The frame's camera-jitter phase. Stage A advances it after the display pass's packet (one
    /// phase per presented frame); every draw packet carries the phase it was packed with, so FSR
    /// and the scene's constant copies agree even when stage B runs later.
    u32 phase = 0;
    /// Scene draws stage A viewport-shifted since the last display pass (this frame). FSR gets
    /// the offset only when this is nonzero in mode 1: without the shift the scene is not
    /// jittered.
    u32 copies = 0;
    bool scene_draw = false; ///< stage A: this draw is the scene, its viewport is shifted
    /// BB_INF_TAA_JITTER=game: this scene draw's constants include the camera (read for its own
    /// projection jitter, not shifted).
    bool camera_draw = false;
    /// BB_INF_TAA_JITTER=game: the current frame's game offset (render pixels).
    std::array<float, 2> game_offset{};
    u32 game_frame = ~0u; ///< stage A: the frame game_offset was read for
    /// BB_INF_TAA_JITTER=game: the vertex stage and binding slot the camera constants were found
    /// at (`camera_index == ~0u`: scan the scene draws again). Once learned, a frame reads
    /// exactly that binding, not every 240-byte vertex constant.
    u64 camera_stage = 0;
    u32 camera_index = ~0u;
    u32 scene_width = 0, scene_height = 0; ///< the main G-buffer's extent
    /// BB_PASS_DUMP=scene-color0,scene-depth: the last scene pass's targets, recorded on stage A.
    /// The guest allocator gives different addresses from run to run, so a fixed dump address is
    /// not the pass's image (the same address can name another view or allocation).
    std::atomic<u64> color0{0};
    std::atomic<u64> depth{0};
    std::atomic<u32> record_width{0};
    std::atomic<u32> record_height{0};
    /// The same targets as image ids: one guest address can name several views (a cleared copy
    /// and the pass's depth); the id is the image the draw bound.
    std::atomic<u32> color0_id{0xFFFFFFFFu};
    std::atomic<u32> depth_id{0xFFFFFFFFu};
    std::atomic<u64> color0_uid{0};
    std::atomic<u64> depth_uid{0};
};

} // namespace Vulkan
