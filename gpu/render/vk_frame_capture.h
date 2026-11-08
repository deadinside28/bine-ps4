// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: frame analyzer. Creating the file named by BB_CAPTURE_TRIGGER records the next full
// frame: every render pass (targets, depth, draw count, shaders, sampled textures) and compute
// dispatch, in order, plus the buffer that was presented. Input for placing a temporal
// upscaler (scene color, depth, motion vectors, UI) in Bloodborne's frame.
//
// The in-game frame debugger (shim/bbport_frame_debugger) records the same frame on demand and
// reads it back: the passes with their targets, and every draw with its pipeline, shader hashes,
// counts and sampled textures (with a content hash). Hiding or isolating one draw skips the
// matching draws in later frames, until it is turned off.
#pragma once

#include <atomic>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
struct ImageInfo;
}

namespace Vulkan {

class FrameCapture {
public:
    /// A render target or a sampled image of the captured frame. `content_hash`: XXH3 of the
    /// guest bytes at `address` (0 when they cannot be read), computed only during a capture.
    struct Target {
        VAddr address{};
        u32 size{};
        vk::Format format{};
        u32 width{};
        u32 height{};
        u64 content_hash{};
    };

    /// One recorded draw: what a mod would match it by.
    struct DrawInfo {
        u64 key{};
        u64 pipeline{};
        u64 vs_hash{};
        u64 ps_hash{};
        u32 num_indices{};
        u32 num_instances{};
        u32 first_vertex{};
        u32 first_instance{};
        /// Frame picker: the ID this draw wrote into the pick target (0: not picked).
        u32 pick_id{};
        std::vector<Target> textures; ///< sampled images, in binding order (no duplicates)
    };

    struct Pass {
        bool compute{};
        bool display{}; ///< writes a display buffer: the presenter's pass
        std::vector<Target> colors;
        Target depth;
        u32 dispatch_count{}; ///< compute: dispatches in the pass (draws is empty)
        std::vector<DrawInfo> draws;
    };

    struct Frame {
        u64 epoch{};
        std::vector<Pass> passes;
    };

    /// What hiding does with the selected draw's key.
    enum class Filter : u32 {
        Off,
        Hide,    ///< the selected draw is skipped
        Isolate, ///< every other draw is skipped (the selected draw is the mask)
    };

    /// VideoOut thread, per flip: frame boundary, presented buffer, trigger file check.
    static void OnFlip(VAddr presented_address);

    /// VideoOut: a display buffer the game registered. A pass drawing into one starts a frame
    /// in the GPU command stream (the flip itself runs a frame behind).
    static void AddDisplayBuffer(VAddr address);
    static bool IsDisplayBuffer(VAddr address);

    /// The overlay's "Capture frame": records the next full frame and publishes it as a Frame.
    /// Unlike BB_CAPTURE_TRIGGER, no text file is written.
    static void Arm();
    /// Whether a capture is armed or being recorded (the overlay shows progress).
    static bool IsArmed();

    /// The newest captured frame, or null before the first one. A shared snapshot: the recording
    /// thread never rewrites a published one. `epoch` changes with every new capture.
    static std::shared_ptr<const Frame> Snapshot();

    /// The hide/isolate filter (set from the overlay, read on the draw thread).
    static void SetFilter(Filter filter, u64 key);
    static Filter GetFilter(u64& key);
    /// True only while a capture is being recorded/armed or a filter is on: the draw path asks
    /// this (two relaxed loads when the debugger is closed) before computing a draw key.
    static bool WantsDraws();
    static bool ShouldSkip(u64 key);

    /// GPU thread: whether passes are being looked at (armed or recording; cheap).
    /// Flips seen so far (frame numbers in diagnostics).
    static u64 Flips() {
        return flips.load(std::memory_order_relaxed);
    }

    static bool Active() {
        return state.load(std::memory_order_relaxed) != Idle;
    }
    /// GPU thread, at every draw/dispatch: starts or ends a recording at frame boundaries.
    static void Poll();

    /// What a pass boundary did to the recording: the next frame's first pass starts it, a
    /// display pass publishes the captured frame and ends it.
    enum class PassEvent { None, Started, Ended };

    static PassEvent BeginPass(const VideoCore::ImageInfo* const* colors, u32 num_colors,
                               const VideoCore::ImageInfo* depth);
    /// Returns the draw's ID in the pick target, 0 when the pick is off or this draw is not
    /// picked. `pickable`: the draw is 1080p, single sampled, has a colour target and a depth
    /// buffer with the depth test on, and is not layered (the ID pass is one layer).
    static u32 Draw(u64 key, u64 pipeline, u64 vs_hash, u64 ps_hash, u32 num_indices,
                    u32 num_instances, u32 first_vertex, u32 first_instance, bool pickable);

    /// The pick's ID target size: clicks map the displayed frame onto it. A pass whose depth
    /// target is this size is replayed with the game's depth (see raster_frame_pick.cpp).
    static constexpr u32 PickTargetWidth = 1920;
    static constexpr u32 PickTargetHeight = 1080;

    /// bbport frame picker: the next capture also records a draw-ID target (R32_UINT). The pick
    /// is one-shot: the UI arms it, the capture's draws get IDs, and the readback fills the CPU
    /// copy below. Nothing runs while no capture is armed.
    static void ArmPick();
    static void CancelPick();
    /// Armed or recording (the window shows progress).
    static bool PickRequested();
    /// Recording a capture that records IDs (the draw path asks this once per draw).
    static bool PickRecording();
    /// The captured ID image on the CPU, when the readback has finished. `epoch` is the frame
    /// snapshot it belongs to. False until then and at the first capture.
    static bool PickPixel(u32 x, u32 y, u32& id);
    static u32 PickWidth();
    static u32 PickHeight();
    static u64 PickEpoch();
    /// The captured frame's aspect (its display target), for mapping a window click to a pixel.
    static float FrameAspect();
    /// The pick readback's frame (set when its recording ends); called on the GPU thread.
    static u64 PendingPickEpoch();
    /// The GPU readback finished: takes the pixels of the capture `epoch`.
    static void PublishPickPixels(std::vector<u32>&& pixels, u32 width, u32 height, u64 epoch);
    static void Dispatch(u64 cs_hash, u32 x, u32 y, u32 z);
    static void Sampled(const VideoCore::ImageInfo& info, bool storage);
    /// Contents of a bound buffer (first 1 KiB), kept for small passes and a pass's first draw.
    static void Buffer(u64 stage_hash, u32 slot, VAddr address, const void* data, u64 size);
    static void Note(const char* text);
    /// A line kept with the next draw or dispatch (like Buffer).
    static void Pending(std::string text);

private:
    enum : u32 { Idle, Armed, Recording };
    static inline std::atomic<u32> state{Idle};
    static inline std::atomic<u64> flips{0};
    static inline std::atomic<VAddr> last_presented{0};
};

} // namespace Vulkan
