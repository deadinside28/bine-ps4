// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport upscale: frame generation. Frames made between each two of the game's are shown between
// them, evenly spaced. Two providers (BbSettings::frame_generation):
//  - FSR 3.1 frame interpolation (the portable Vulkan interface of FSR-Vulkan, in
//    third_party/fsr-vulkan): any GPU, one frame (2x).
//  - DLSS Frame Generation (upscale/vk_dlss through the optional bridge gpu/dlss_bridge with
//    NVIDIA's libnvidia-ngx-dlssg.so): GeForce RTX 40 one frame (2x), RTX 50 up to three (4x).
//  - AMD's frame generation DLL (upscale/vk_fsr_amd FgAmd, Windows): FSR 4.0.2 on RDNA4, one frame.
//
// Where its inputs come from (all in the draw stream, on the recording thread):
//  - CaptureScene, at the end of the upscaler's scaled run: the frame's depth is copied (the game
//    reuses its depth buffer before the display pass) and its motion vectors and camera kept.
//  - CaptureHudless, at the first UI draw: a copy of the frame without its UI.
//  - Interpolate, at the game's display pass: the output-size image holds the finished frame,
//    UI and all. The generation is recorded there, before the next frame's work.
//  - The presenter encodes the generated frames like the real one (PrepareFrame) and shows them
//    first.
//  - Asynchronous (FSR 3.1 with a second compute queue, BB_FG_ASYNC=1; off by default: on the Deck
//    and the PC it was as fast as the synchronous one, 2026-10-20): Interpolate copies the
//    frame and its motion vectors, submits the frame, and a worker thread records the interpolation
//    on the compute queue, where it runs beside the next frame's graphics work. The inputs are
//    double-buffered; the presenter waits for the generated frame on the CPU, then encodes it in
//    its own submission (the graphics queue never waits for the compute one) and gives the target
//    back (ReleaseOutput).
// Settings: frame_generation and frame_generation_multiplier in bbport.ini, the in-game menu,
// BB_FRAME_GEN=fsr3|dlss (1: fsr3), BB_FRAME_GEN_MULTIPLIER=2..4.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include "common/types.h"
#include "textures/image.h"
#include "upscale/vk_dlss.h"
#include "vulkan/vk_common.h"
#include <bine/gpu_upscale_abi.h>


namespace Vulkan {

class Instance;
class Scheduler;
class FgAmd;

class FrameGeneration {
public:
    [[nodiscard]] BineFrameGenHandle RawAbiHandle() const noexcept { return backend_; }
    /// Frames generated per game frame at most (DLSS 4x).
    static constexpr u32 MaxGenerated = 3;

    FrameGeneration(const Instance& instance, Scheduler& scheduler);
    ~FrameGeneration();

    /// A provider is chosen in the settings and can run (its libraries, the GPU, no failure).
    bool Wanted() const;
    /// The provider that runs now (BbSettings::FrameGen), FrameGenOff when none can.
    int Provider() const;
    /// Frames generated per game frame: FSR 3.1 one; DLSS the multiplier less one, within what
    /// the GPU offers.
    u32 WantedCount() const;

    /// What the scene of this frame was rendered with (render size: depth and motion).
    struct Scene {
        vk::Image color;   ///< output size, the upscaled scene (UI not drawn yet), General
        vk::Format color_format;
        u32 width, height; ///< output size
        vk::Image depth;   ///< render size, General
        vk::Format depth_format;
        vk::Image motion;  ///< render size, RG16F pixels (previous - current), General
        vk::ImageView motion_view;
        u32 render_width, render_height;
        float jitter_x, jitter_y;
        float frame_ms;
        float camera_near, camera_far, vertical_fov;
        bool reset;
        /// The camera in the world (FSR's frame interpolation uses them).
        float camera_position[3], camera_up[3], camera_right[3], camera_forward[3];
        /// The camera as clip-space matrices (camera_matrices.h; DLSS separates the camera's
        /// motion from the objects' with them). has_matrices false before two cameras.
        bool has_matrices;
        std::array<float, 16> view_to_clip, clip_to_prev_clip, prev_clip_to_clip;
    };
    /// End of the upscaler's scaled run (recording thread): keeps the inputs and copies the depth.
    void CaptureScene(const Scene& scene);

    /// The first UI draw of the frame is about to run over `color` (the scene's image): what it
    /// holds now is the frame without its UI, post processing included (recording thread).
    void CaptureHudless(vk::Image color);

    /// The game's display pass of `display` (recording thread): `color` (the scene's image) now
    /// holds the frame with its UI. Records the generation if this frame's scene was captured.
    void Interpolate(vk::Image color, VAddr display);

    /// Presenter: the frames generated before the last real one of `display` (General layout,
    /// the scene's format and size), oldest first; how many (0 when none). They are used once.
    struct Output {
        vk::Image image;
        vk::ImageView view;
        vk::Format format;
        u32 width, height;
        u64 frame;
        /// Asynchronous: ready once `wait_semaphore` reaches `wait_value` (the presenter waits on
        /// the CPU, encodes it then with RecordDisplayLut and gives it back with ReleaseOutput).
        vk::Semaphore wait_semaphore{};
        u64 wait_value = 0;
        u32 target = 0;
        vk::ImageView lut_view{};
        vk::Sampler lut_sampler{};
        vk::ImageLayout lut_layout = vk::ImageLayout::eShaderReadOnlyOptimal;
    };
    u32 TakeOutputs(VAddr display, std::array<Output, MaxGenerated>& out);

    /// The game's display pass of this frame maps each byte of the finished frame through a LUT
    /// (Bloodborne: brightness and grading): its image view and sampler, noted as it binds them.
    void NoteDisplayLut(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout);
    /// Applies this frame's display LUT to a generated frame in place (General layout), so it
    /// matches the real frames on screen; nothing when no LUT was noted this frame.
    void ApplyDisplayLut(const Output& output);
    /// Asynchronous outputs (presenter thread): the LUT noted when the output was taken, recorded
    /// into the presenter's command buffer.
    void RecordDisplayLut(vk::CommandBuffer cmdbuf, const Output& output);
    /// The presenter is done with an asynchronous output: its last reader signals `semaphore` at
    /// `value` (a null semaphore: it was never read).
    void ReleaseOutput(u32 target, u64 frame, vk::Semaphore semaphore, u64 value);
    [[nodiscard]] bool Async() const noexcept {
        return async;
    }

private:
    void SyncSettingsFromMenu() const;
    const Instance& instance;
    Scheduler& scheduler;
    BineFrameGenHandle backend_ = nullptr;
    bool async = false;
};

} // namespace Vulkan
