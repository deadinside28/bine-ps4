// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: object motion vectors for temporal upscaling (docs/ROADMAP.md, step 1).
//
// G-buffer shaders preserve clip positions for the exact indexed range of each draw.
// Matching includes vertex streams, index contents and base offsets. A missing match falls
// back to camera motion. See motion_history.h for CPU bookkeeping and its regression test.

#pragma once

#include <mutex>
#include <array>
#include <span>
#include <vector>
#include "shader/runtime_info.h"
#include "upscale/motion_history.h"

#include <bine/gpu_upscale_abi.h>
#include "common/types.h"
#include "vulkan/vk_common.h"
#include "textures/image.h"

namespace Vulkan {

class Instance;
class Scheduler;
struct RenderState;

class ObjectMotion {
public:
    /// Pass workers record draws at once: the history and the motion targets are guarded.
    std::recursive_mutex mutex;
    ObjectMotion(const Instance& instance, Scheduler& scheduler);
    ~ObjectMotion();

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }

    using DrawInfo = Motion::Draw;
    u32 PrepareDraw(const DrawInfo& draw, Motion::Anchor anchor = {});
    /// BB_V2_INSTANCE_MOTION: an instanced draw whose instances find their history by the hash
    /// of their world matrices (Motion::History::PrepareInstanced); `static_world`: no bones and
    /// no procedural offset in the vertex program.
    u32 PrepareInstancedDraw(const DrawInfo& draw, std::span<const u64> hashes, bool static_world);
    /// Small skeletons: whether the bone palette changed (Motion::History::Moving).
    bool Moving(const Motion::History::GateKey& key, u64 palette, Motion::Anchor anchor = {});
    /// Index range and topology hash of an indexed draw, reused across frames.
    template <class Scan>
    Motion::IndexRangeCache::Result IndexRange(const Motion::IndexRangeCache::Key& key,
                                               Scan&& scan) {
        std::scoped_lock lock{mutex};
        return index_ranges.Get(key, frame, scan);
    }

    /// Rendering of a motion pipeline: the motion attachment (render-target size).
    void Attach(RenderState& state, u32 width, u32 height);
    /// Undo a pending first-frame clear when a D1 span rejects after BeginRendering().
    void RestoreClear(u32 width, u32 height);

    /// Start of a frame (display pass).
    void OnFrameStart();
    /// BB_MOTION_TRACE=<file> (diagnostics): the frame after the file appears prints its motion draws.
    [[nodiscard]] bool Tracing() const noexcept { return tracing; }
    void InvalidateHistory();

    /// The motion image for the compose pass (layout General after this call) and whether it
    /// holds this frame's vectors at `width` x `height`.
    vk::ImageView PrepareRead(u32 width, u32 height, bool& valid);
    /// The image of the last PrepareRead (layout General), or null.
    [[nodiscard]] vk::ImageView View() const noexcept;
    [[nodiscard]] vk::Image Image(u32 width, u32 height) const noexcept;

private:
    const Instance& instance;
    Scheduler& scheduler;
    BineObjectMotionHandle backend_ = nullptr;
    bool enabled = false;
    bool tracing = false;
    u64 frame = 0;
    Motion::IndexRangeCache index_ranges;
};

} // namespace Vulkan
