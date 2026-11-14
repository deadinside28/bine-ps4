// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: which draw is the game's scene and which carries its camera, for a game's own TAA
// (BB_INF_TAA_JITTER, BB_PASS_DUMP=scene-*). Stage A asks it for every draw it packs; the state
// lives in Rasterizer::scene_jitter (render/scene_jitter_state.h). (3b.1: out of raster_pipe.)

#include "render/raster_internal.h"
#include "render/v2_jitter_shader.h"
#include "shim/bb_env.h"

namespace Vulkan {

void Rasterizer::UpdateJitterPass(const GraphicsPipeline* pipeline) {
    scene_jitter.scene_draw = false;
    scene_jitter.camera_draw = false;
    if (V2JitterShader::Enabled() || !pipeline || !scene_jitter_source ||
        upscaler->Accumulating() || upscaler->RasterScaling()) {
        return;
    }
    const auto& regs = Regs();
    // Full-screen draws (UI, post) have clip disabled; their camera constant (if any) must not
    // shift the screen-space vertices.
    if (regs.IsClipDisabled()) {
        return;
    }
    const auto& key = pipeline->GetGraphicsKey();
    const u32 colors = std::bit_width(key.mrt_mask);
    // BB_INF_JITTER_LOG_TARGETS=1 (diagnostics): the scene pass's MRT and depth addresses and
    // view extents. BB_PASS_DUMP needs the address and (below, with @WxH) the extent: one guest
    // address can name several views of one allocation, and the largest is not always the pass's.
    static const bool log_targets = bb_env_on("BB_INF_JITTER_LOG_TARGETS");
    if (log_targets && std::popcount(key.mrt_mask) >= 5 && regs.depth_buffer.DepthValid()) {
        struct SeenTargets {
            VAddr color0;
            VAddr depth;
        };
        static std::array<SeenTargets, 16> seen{};
        static u32 seen_count = 0;
        const VAddr color0 = regs.color_buffers[0] ? regs.color_buffers[0].Address() : 0;
        const VAddr depth = regs.depth_buffer.DepthAddress();
        bool known = false;
        for (u32 i = 0; i < seen_count; ++i) {
            known |= seen[i].color0 == color0 && seen[i].depth == depth;
        }
        if (!known && seen_count < seen.size()) {
            seen[seen_count++] = {color0, depth};
            std::printf("Inf scene targets: depth %#llx", (unsigned long long)depth);
            for (u32 cb = 0; cb < colors; ++cb) {
                const auto& color = regs.color_buffers[cb];
                if (!color) {
                    continue;
                }
                const auto extent = CbExtent(cb);
                std::printf(" c%u %#llx %ux%u", cb, (unsigned long long)color.Address(),
                            extent.width, extent.height);
            }
            std::printf("\n");
        }
    }
    // The main G-buffer fixes the scene's size here, on stage A: the TAA resolve's size is known
    // only on stage B and reading it from this thread would race with the recording threads.
    // A 16:9 pass with 5+ colour targets and a depth is the scene; a smaller side view or a
    // square shadow pass does not replace it.
    if (std::popcount(key.mrt_mask) >= 5 && regs.depth_buffer.DepthValid()) {
        if (const auto extent = CbExtent(0); extent.Valid() &&
            u64(extent.width) * 9 == u64(extent.height) * 16 &&
            u64(extent.width) * extent.height >= u64(scene_jitter.scene_width) * scene_jitter.scene_height) {
            scene_jitter.scene_width = extent.width;
            scene_jitter.scene_height = extent.height;
            // BB_PASS_DUMP=scene-color0,scene-depth: the image this pass draws into. Recorded
            // here, before the jitter-enabled check, so the jitter-0 reference dumps its own
            // run's addresses too: the guest allocator gives different ones from launch to launch.
            if (regs.color_buffers[0] &&
                !FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
                scene_jitter.color0.store(regs.color_buffers[0].Address(), std::memory_order_relaxed);
                scene_jitter.depth.store(regs.depth_buffer.DepthAddress(), std::memory_order_relaxed);
                scene_jitter.record_width.store(extent.width, std::memory_order_relaxed);
                scene_jitter.record_height.store(extent.height, std::memory_order_relaxed);
            }
        }
    }
    const bool shift_scene = scene_jitter_source->SceneJitterEnabled();
    const bool game_jitter = scene_jitter_source->GameJitterMode();
    if (!shift_scene && !game_jitter) {
        return;
    }
    if (!scene_jitter.scene_width || !scene_jitter.scene_height) {
        return;
    }
    u32 width = 0, height = 0;
    if (colors && regs.color_control.mode != Gcn::ColorControl::OperationMode::Disable &&
        regs.color_buffers[0]) {
        if (const auto extent = CbExtent(0); extent.Valid()) {
            width = extent.width;
            height = extent.height;
        }
    }
    if ((!width || !height) && DbExtent().Valid()) {
        width = DbExtent().width;
        height = DbExtent().height;
    }
    if (width != scene_jitter.scene_width || height != scene_jitter.scene_height) {
        return;
    }
    // The final copy to the display buffer is not scene geometry: shifting it would move the
    // whole presented frame a second time.
    if (regs.color_buffers[0] &&
        FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        return;
    }
    for (u32 cb = 0; cb < colors; ++cb) {
        const auto& color = regs.color_buffers[cb];
        if (!color) {
            continue;
        }
        // The game's velocity pass (the TAA input) writes RG16F: its current camera matrix is
        // the unjittered one the upscaler needs (jitter cancellation is off).
        if (color.GetDataFmt() == Gcn::DataFormat::Format16_16 &&
            color.GetNumberFmt() == Gcn::NumberFormat::Float) {
            return;
        }
    }
    // BB_INF_TAA_JITTER=game: the scene drew with the game's own projection jitter; its camera
    // constant buffer (read in CollectRingBindings) carries the frame's offset for FSR.
    if (game_jitter) {
        scene_jitter.camera_draw = true;
    }
    if (!shift_scene) {
        return;
    }
    scene_jitter.scene_draw = true;
    // BB_PASS_DUMP=scene-color0,scene-depth: the image the scene pass actually draws into. The
    // colour target is absent in the depth prepass, so only the G-buffer pass records it.
    if (colors && regs.color_buffers[0]) {
        scene_jitter.color0.store(regs.color_buffers[0].Address(), std::memory_order_relaxed);
    }
    scene_jitter.depth.store(regs.depth_buffer.DepthAddress(), std::memory_order_relaxed);
    scene_jitter.record_width.store(width, std::memory_order_relaxed);
    scene_jitter.record_height.store(height, std::memory_order_relaxed);
    ++scene_jitter.copies;
}

bool Rasterizer::SceneCameraWanted(const Shader::Info& stage) const {
    if (V2JitterShader::Enabled()) {
        return false;
    }
    // BB_INF_TAA_JITTER=game: only one stage per frame can carry the scene camera the probe
    // looks for (a vertex stage, while this frame's phase has not been read yet, and either the
    // first camera candidate of the frame or the stage the probe already found).
    return scene_jitter.camera_draw && stage.sw_stage == Shader::SwStage::Vertex &&
           scene_jitter.game_frame != scene_jitter.phase &&
           (scene_jitter.camera_index == ~0u || stage.pgm_hash == scene_jitter.camera_stage);
}

void Rasterizer::ProbeSceneCamera(const Shader::Info& stage, u32 index, bool is_written,
                                  VAddr address, u64 size) {
    const bool camera_probe =
        scene_jitter.camera_draw && !is_written && stage.sw_stage == Shader::SwStage::Vertex &&
        scene_jitter.game_frame != scene_jitter.phase &&
        (scene_jitter.camera_index == ~0u ||
         (stage.pgm_hash == scene_jitter.camera_stage && index == scene_jitter.camera_index));
    if (!camera_probe || size != 240) {
        return;
    }
    std::array<u8, 240> camera{};
    memory->CopySparseMemory(address, camera.data(), camera.size());
    std::array<float, 2> game_jitter{};
    if (scene_jitter_source->ObserveCameraMatrix(camera.data(), scene_jitter.scene_width,
                                         scene_jitter.scene_height, scene_jitter.phase,
                                         game_jitter)) {
        scene_jitter.game_frame = scene_jitter.phase;
        scene_jitter.game_offset = game_jitter;
        scene_jitter.camera_stage = stage.pgm_hash;
        scene_jitter.camera_index = index;
    }
}

void Rasterizer::EndSceneJitterFrame() {
    if (V2JitterShader::Enabled()) {
        return;
    }
    const u32 finished_phase = scene_jitter.phase;
    ++scene_jitter.phase;
    scene_jitter.copies = 0;
    // BB_INF_TAA_JITTER=game: the game's next frame uses its other projection phase. Advance
    // the sign here even if that frame's camera constant buffer is not seen; a camera read
    // before the next display pass re-learns the exact value.
    if (scene_jitter_source && scene_jitter_source->GameJitterMode()) {
        if (scene_jitter.game_frame != finished_phase) {
            // The learned camera binding was not seen this frame (a cut, another scene pass):
            // scan the scene draws for it again next frame.
            scene_jitter.camera_index = ~0u;
        }
        scene_jitter.game_offset = scene_jitter_source->AdvanceGameJitter(scene_jitter.phase);
    }
}

void Rasterizer::UpdateStageBSceneJitter(const GraphicsPipeline* pipeline) {
    b_scene_jitter.scene_pass = false;
    b_scene_jitter.scene_draw = false;
    b_scene_jitter.camera_draw = false;
    if (!pipeline || !scene_jitter_source || upscaler->Accumulating() || upscaler->RasterScaling()) {
        return;
    }
    const auto& regs = Regs();
    const auto& key = pipeline->GetGraphicsKey();
    const u32 colors = std::bit_width(key.mrt_mask);
    if (!regs.IsClipDisabled() && std::popcount(key.mrt_mask) >= 5 &&
        regs.depth_buffer.DepthValid()) {
        if (const auto extent = CbExtent(0);
            extent.Valid() && u64(extent.width) * 9 == u64(extent.height) * 16 &&
            u64(extent.width) * extent.height >=
                u64(b_scene_jitter.scene_width) * b_scene_jitter.scene_height) {
            b_scene_jitter.scene_width = extent.width;
            b_scene_jitter.scene_height = extent.height;
            const auto& ctl = regs.viewport_control;
            const auto& vp = regs.viewports[0];
            if (ctl.xscale_enable && ctl.yscale_enable && vp.xscale != 0.0f && vp.yscale != 0.0f) {
                b_scene_jitter.gbuffer_vp_scale = {vp.xscale, vp.yscale};
            }
            if (regs.color_buffers[0] &&
                !FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
                scene_jitter.color0.store(regs.color_buffers[0].Address(),
                                          std::memory_order_relaxed);
                scene_jitter.depth.store(regs.depth_buffer.DepthAddress(),
                                         std::memory_order_relaxed);
                scene_jitter.record_width.store(extent.width, std::memory_order_relaxed);
                scene_jitter.record_height.store(extent.height, std::memory_order_relaxed);
            }
        }
    }
    const bool shift_scene = scene_jitter_source->SceneJitterEnabled();
    const bool game_jitter = scene_jitter_source->GameJitterMode();
    if (!shift_scene && !game_jitter) {
        return;
    }
    if (!b_scene_jitter.scene_width || !b_scene_jitter.scene_height) {
        return;
    }
    u32 width = 0, height = 0;
    if (colors && regs.color_control.mode != Gcn::ColorControl::OperationMode::Disable &&
        regs.color_buffers[0]) {
        if (const auto extent = CbExtent(0); extent.Valid()) {
            width = extent.width;
            height = extent.height;
        }
    }
    if ((!width || !height) && DbExtent().Valid()) {
        width = DbExtent().width;
        height = DbExtent().height;
    }
    if (width != b_scene_jitter.scene_width || height != b_scene_jitter.scene_height) {
        return;
    }
    if (regs.color_buffers[0] && FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        return;
    }
    for (u32 cb = 0; cb < colors; ++cb) {
        const auto& color = regs.color_buffers[cb];
        if (!color) {
            continue;
        }
        if (color.GetDataFmt() == Gcn::DataFormat::Format16_16 &&
            color.GetNumberFmt() == Gcn::NumberFormat::Float) {
            return;
        }
    }
    if (shift_scene) {
        b_scene_jitter.scene_pass = true;
    }
    if (regs.IsClipDisabled()) {
        return;
    }
    if (game_jitter) {
        b_scene_jitter.camera_draw = true;
    }
    if (!shift_scene) {
        return;
    }
    b_scene_jitter.scene_draw = true;
    if (colors && regs.color_buffers[0]) {
        scene_jitter.color0.store(regs.color_buffers[0].Address(), std::memory_order_relaxed);
    }
    scene_jitter.depth.store(regs.depth_buffer.DepthAddress(), std::memory_order_relaxed);
    scene_jitter.record_width.store(width, std::memory_order_relaxed);
    scene_jitter.record_height.store(height, std::memory_order_relaxed);
    ++b_scene_jitter.shifted_draws;
}

void Rasterizer::ProbeStageBSceneCamera(const Shader::Info& stage, u32 slot, VAddr address,
                                        u64 size, const void* staged_bytes) {
    if (!b_scene_jitter.camera_draw || stage.sw_stage != Shader::SwStage::Vertex ||
        b_scene_jitter.game_frame == b_scene_jitter.phase || size != 240 ||
        (b_scene_jitter.camera_slot != ~0u &&
         (stage.pgm_hash != b_scene_jitter.camera_stage || slot != b_scene_jitter.camera_slot))) {
        return;
    }
    std::array<u8, 240> camera{};
    if (staged_bytes != nullptr) {
        std::memcpy(camera.data(), staged_bytes, camera.size());
    } else {
        if (!address || !memory->IsValidGpuMapping(address, 0)) {
            return;
        }
        memory->CopySparseMemory(address, camera.data(), camera.size());
    }
    std::array<float, 2> game_jitter{};
    if (scene_jitter_source &&
        scene_jitter_source->ObserveCameraMatrix(camera.data(), b_scene_jitter.scene_width,
                                                 b_scene_jitter.scene_height, b_scene_jitter.phase,
                                                 game_jitter)) {
        b_scene_jitter.game_frame = b_scene_jitter.phase;
        b_scene_jitter.game_offset = game_jitter;
        b_scene_jitter.camera_stage = stage.pgm_hash;
        b_scene_jitter.camera_slot = slot;
    }
}

void Rasterizer::EndStageBSceneJitterFrame() {
    const u32 finished_phase = b_scene_jitter.phase;
    ++b_scene_jitter.phase;
    b_scene_jitter.shifted_draws = 0;
    if (scene_jitter_source && scene_jitter_source->GameJitterMode()) {
        if (b_scene_jitter.game_frame != finished_phase) {
            b_scene_jitter.camera_slot = ~0u;
        }
        b_scene_jitter.game_offset = scene_jitter_source->AdvanceGameJitter(b_scene_jitter.phase);
    }
}

} // namespace Vulkan
