// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: inFAMOUS Second Son's own TAA resolve (the RG16F motion vectors and LDR colour) replaced
// by FSR 3.1, for the upscale-on-the-game's-TAA experiment. BB_INF_TAA_FSR=1 (off by default).
//
// The game's resolve draws the tonemapped LDR frame into an RGBA8 target (its UI then draws into
// the same target, and the display pass scales it to the output). The module records FSR 3 in the
// place of that draw: the game's velocity is UV (current - previous) and goes to FSR as
// previous - current render pixels; the game's scene depth (D32S8, reversed-Z: 0 far) and the
// velocity's origin are inputs.
// The FSR output is an output-size host image, and the game's UI passes are redirected to it with
// their viewports scaled, so the display pass reads the upscaled frame at 1:1.

#pragma once

#include "render/scene_jitter_state.h"
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/types.h"
#include "vulkan/vk_common.h"
#include "textures/image.h"
#include "shader/info.h"
#include "upscale/vk_temporal_upscaler.h"
#include "upscale/fsr411/fsr411.h"

struct FfxVkPortableUpscaleContext;
namespace Fsr411 {
class Upscaler;
}

namespace VideoCore {
class TextureCache;
}

namespace Vulkan {

class Instance;
class Runtime;
class Scheduler;

class InfTaaFsr final : public SceneJitterSource {
public:
    InfTaaFsr(const Instance& instance, Scheduler& scheduler,
              VideoCore::TextureCache& texture_cache, Runtime& runtime);
    ~InfTaaFsr();
    InfTaaFsr(const InfTaaFsr&) = delete;
    InfTaaFsr& operator=(const InfTaaFsr&) = delete;

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled && !failed;
    }

    /// The G-buffer (5+ colour targets, the scene depth): ends the previous frame's UI redirect
    /// and remembers the depth the motion vectors were made with.
    void OnGBuffer(VideoCore::ImageId depth);

    /// A fragment pass whose pixel shader is the game's TAA resolve: records FSR 3 instead of the
    /// draw. `images` are the pass's sampled images in T-sharp order, `output` its colour target.
    /// `jitter_phase` is the phase the frame's draw packets carried (render/Rasterizer picks it
    /// on stage A), so FSR sees exactly the offset the scene geometry was shifted by.
    /// `scene_jitter_copies`: the scene draws stage A actually viewport-shifted this frame;
    /// zero means the scene is not shifted and FSR gets no offset (mode 1), even if the phase is
    /// nonzero.
    bool OnTaaDraw(u64 ps_hash, VideoCore::ImageId output,
                   std::span<const VideoCore::ImageId> images,
                   u32 jitter_phase, u32 scene_jitter_copies,
                   const std::array<float, 2>& game_jitter);

    /// The game's UI draws into the TAA output at the render size: redirect to the FSR output.
    bool RedirectColor(VideoCore::ImageId image, const VideoCore::ImageViewInfo& view,
                       TemporalUpscaler::Target& target);
    bool RedirectDepth(VideoCore::ImageId image, TemporalUpscaler::Target& target);
    bool RedirectSampled(VideoCore::ImageId image, const VideoCore::ImageViewInfo& info,
                         vk::ImageView& view, vk::ImageLayout& layout);
    [[nodiscard]] bool RedirectsSampled(VideoCore::ImageId image) const {
        return Enabled() && active && image == ui_color;
    }
    [[nodiscard]] bool IsUiColorAddress(VAddr address) const;
    [[nodiscard]] bool Active() const noexcept {
        return active;
    }

    /// RenderStateMemo: the redirect state that changes with the frame's phase. The layouts are
    /// part of it: a pass that samples the output moves it out of the attachment layout, and the
    /// next pass writing it must not reuse the cached begin state of the previous one.
    [[nodiscard]] u64 RedirectState() const noexcept {
        return active ? 1u | (u64(ui_color.index) << 1) | (u64(u32(ui_layout)) << 33) |
                            (u64(u32(ui_depth_layout)) << 40)
                      : 0u;
    }

    /// After the display pass's draw: the frame is over, its UI redirect must not touch the next
    /// frame's G-buffer (the game reuses the TAA output's address there).
    void OnDisplayPassDrawn();

    /// BB_INF_TAA_JITTER: subpixel jitter, in render pixels (x right, y down).
    /// 0: off. 1: Halton(2,3) viewport jitter of the scene + FSR. 2: FSR only (diagnostic A/B,
    /// the scene is not shifted; expected to corrupt the picture and show what the mismatch
    /// looks like). 3: a constant +0.5 px X viewport shift, native TAA (no FSR dispatch).
    /// 4: a constant +0.5 px Y viewport shift, native TAA. 5/"game": the game's own two-phase
    /// projection jitter, read from the 240-byte camera constant buffer; the port adds no shift
    /// and FSR gets the game's offset. The viewport shift of modes 1/3/4 moves every rasterized
    /// scene draw, including vertex shaders whose clip position never reads the camera constant
    /// buffer (an instanced MVP does not).
    [[nodiscard]] bool JitterEnabled() const noexcept {
        return enabled && !failed && (jitter_mode == 1 || jitter_mode == 2 || jitter_mode == 5);
    }
    [[nodiscard]] bool SceneJitterEnabled() const noexcept override {
        // Mode 1 is the FSR replacement: without FSR there is no jitter feedback, so the scene
        // must not move. Modes 3/4 are the constant viewport tests with the game's own TAA.
        return !failed && ((enabled && jitter_mode == 1) || jitter_mode == 3 || jitter_mode == 4);
    }
    /// BB_INF_TAA_JITTER=game: the game's own jitter is in its camera matrix; the port does not
    /// shift the scene, it only tells FSR where the game's projection put the frame.
    [[nodiscard]] bool GameJitterMode() const noexcept override {
        return enabled && !failed && jitter_mode == 5;
    }
    /// BB_INF_TAA_JITTER=game: the game alternates its two projection phases every frame. A new
    /// frame's sign is advanced here even when its camera constant buffer is not seen, so a
    /// missed observation does not leave FSR a frame behind. Returns the frame's offset (pixels).
    std::array<float, 2> AdvanceGameJitter(u32 frame) override;
    /// The offset of `phase` (the frame's packet phase) in render pixels; modes 3 and 4 return
    /// their constant test shift, the Halton phases start at zero.
    [[nodiscard]] std::array<float, 2> JitterForPhase(u32 phase) const;
    /// BB_INF_TAA_JITTER=game: one 240-byte camera constant buffer (its first 16 words are the
    /// combined view-projection matrix), once a frame. The game alternates two matrices that
    /// differ by a screen-space translation; this returns the current matrix's offset from the
    /// pair's midpoint in render pixels (x right, y down). Zero until both phases were seen.
    /// `false`: the buffer is not a combined view-projection (a per-object matrix of that size).
    bool ObserveCameraMatrix(const void* matrix, u32 width, u32 height, u32 frame,
                             std::array<float, 2>& out) override;
    /// Whether this fragment program is the game's TAA resolve (the frame's scene is still valid
    /// at that draw; the debug pass dump uses it instead of the display pass).
    [[nodiscard]] bool IsTaaResolve(u64 ps_hash) const noexcept;

private:
    struct ViewEntry {
        vk::Format format = vk::Format::eUndefined;
        vk::ComponentMapping mapping{};
        vk::UniqueImageView view;
    };

    bool CreateContext();
    void CreateOutputImage();
    vk::ImageView ViewFor(vk::Format format, vk::ComponentMapping mapping);
    vk::ImageView DepthView();
    void TransitionHost(vk::Image image, vk::ImageAspectFlags aspect, vk::ImageLayout old_layout,
                        vk::ImageLayout new_layout, vk::PipelineStageFlags2 src_stage,
                        vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                        vk::AccessFlags2 dst_access);

    // FSR 4.1.1 (BB_INF_TAA_FSR=4 / BB_INF_TAA_FSR_KIND=fsr4lite): the replay (fsr411/) writes
    // rgba16f; the game's LDR colour is decoded to linear light for it and the result encoded
    // back into the game's rgba8 UI/output image.
    struct GuestViewEntry {
        VideoCore::ImageId id{};
        u64 uid = 0;
        vk::Format format = vk::Format::eUndefined;
        vk::ImageAspectFlags aspect{};
        vk::UniqueImageView view;
    };

    bool CreateFsr4();
    bool CreateFsr4Outputs(u32 width, u32 height);
    vk::ImageView GuestView(GuestViewEntry& entry, VideoCore::ImageId id,
                            const VideoCore::Image& image, vk::Format format,
                            vk::ImageAspectFlags aspect);
    bool RecordFsr4(VideoCore::ImageId color_id, VideoCore::ImageId depth_id,
                    VideoCore::ImageId velocity_id, const VideoCore::Image& color,
                    const VideoCore::Image& depth, const VideoCore::Image& velocity,
                    u32 width, u32 height, bool reset, bool auto_exposure,
                    const std::array<float, 2>& jitter);

    const Instance& instance;
    Scheduler& scheduler;
    VideoCore::TextureCache& texture_cache;
    Runtime& runtime;

    bool enabled = false;
    std::atomic<bool> failed{false}; ///< written on recording threads, read by stage A
    bool logged = false;
    u32 jitter_mode = 0; ///< BB_INF_TAA_JITTER: 0 off, 1 scene+FSR, 2 FSR only, 3/4 test, 5 game
    bool depth_inverted = false;
    bool no_ui = false;
    bool trace = false;
    bool fsr4_requested = false;
    std::string fsr4_model;
    bool fsr4_linear = true;
    bool fsr4_auto_exposure = false;

    std::unique_ptr<Fsr411::Upscaler> fsr4;
    // Producer-order ring slots: a slot is recorded again only when its earlier submission is
    // done. Recording itself may run out of order on the scheduler's threads.
    std::array<u64, Fsr411::kFramesInFlight> fsr4_slot_tick{};
    std::array<bool, Fsr411::kFramesInFlight> fsr4_slot_used{};
    u32 fsr4_slot_next = 0;
    // The scheduler records segments on several threads; Fsr411::Upscaler::Record writes the
    // shared constant ring and one-time upload state, so only one frame may be recorded at a time.
    std::mutex fsr4_record_mutex;
    VideoCore::HostImage fsr4_color;
    vk::UniqueImageView fsr4_color_view;
    vk::ImageLayout fsr4_color_layout = vk::ImageLayout::eUndefined;
    VideoCore::HostImage fsr4_output;
    vk::UniqueImageView fsr4_output_view;
    vk::ImageLayout fsr4_output_layout = vk::ImageLayout::eUndefined;
    u32 fsr4_width = 0;
    u32 fsr4_height = 0;

    GuestViewEntry fsr4_color_in;
    GuestViewEntry fsr4_depth_in;
    GuestViewEntry fsr4_motion_in;

    vk::UniqueDescriptorSetLayout fsr4_decode_set_layout;
    vk::UniquePipelineLayout fsr4_decode_pipeline_layout;
    vk::UniquePipeline fsr4_decode_pipeline;
    vk::UniqueDescriptorSetLayout fsr4_store_set_layout;
    vk::UniquePipelineLayout fsr4_store_pipeline_layout;
    vk::UniquePipeline fsr4_store_pipeline;

    FfxVkPortableUpscaleContext* context{};
    u32 output_width = 1920;
    u32 output_height = 1080;

    VideoCore::HostImage ui_image;
    vk::ImageLayout ui_layout = vk::ImageLayout::eUndefined;
    std::vector<ViewEntry> ui_views;

    VideoCore::HostImage ui_depth;
    vk::ImageLayout ui_depth_layout = vk::ImageLayout::eUndefined;
    vk::Format ui_depth_format = vk::Format::eUndefined;
    vk::UniqueImageView ui_depth_view;
    vk::ImageAspectFlags ui_depth_aspect{};
    bool ui_depth_cleared = false;

    bool active = false;
    VideoCore::ImageId ui_color{};
    VAddr ui_color_address{};
    VideoCore::ImageId scene_depth{};
    VAddr scene_depth_address{};
    u64 scene_depth_uid{};
    u64 scene_depth_area{};
    bool first_gbuffer = true;
    u32 render_width{};
    u32 render_height{};
    std::atomic<bool> dispatch_failed{false};

    // BB_INF_TAA_JITTER=game: the game's two camera matrices, the screen shift between them and
    // the current frame's offset from their midpoint (render pixels, x right, y down).
    bool game_have_phase[2] = {false, false};
    std::array<float, 16> game_phase[2]{};
    std::array<float, 2> game_delta{};      ///< phase 0 - phase 1, render pixels
    std::array<float, 2> game_jitter{};     ///< the current frame's offset, render pixels
    u32 game_last_frame = ~0u;              ///< the last frame whose camera was observed
    u32 game_advance_frame = ~0u;           ///< the last frame whose sign was advanced

    u64 frame_id{};
    bool history_valid = false;
    u32 last_width{};
    u32 last_height{};
    VideoCore::ImageId last_history_mask{};
    VideoCore::ImageId last_history_color{};
    VAddr last_history_mask_address{};
    VAddr last_history_color_address{};
    std::chrono::steady_clock::time_point last_time{};
};

} // namespace Vulkan
