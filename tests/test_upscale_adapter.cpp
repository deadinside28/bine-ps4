// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "bbport_settings.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/worker_command_stream.h"
#include "shader/runtime_info.h"
#include "textures/image.h"
#include "textures/texture_cache.h"
#include "upscale/ui_composition.h"
#include "upscale/vk_camera_motion.h"
#include "upscale/vk_object_motion.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/vk_temporal_upscaler.h"
#include "vulkan/instance.h"

namespace {

void TestSceneTargetsNullGuards() {
    alignas(Vulkan::Instance) std::array<std::uint8_t, sizeof(Vulkan::Instance)> dummy_inst{};
    alignas(Vulkan::Scheduler) std::array<std::uint8_t, sizeof(Vulkan::Scheduler)> dummy_sched{};
    alignas(Vulkan::Runtime) std::array<std::uint8_t, sizeof(Vulkan::Runtime)> dummy_rt{};
    const auto& inst = *reinterpret_cast<const Vulkan::Instance*>(dummy_inst.data());
    auto& sched = *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched.data());
    auto& rt = *reinterpret_cast<Vulkan::Runtime*>(dummy_rt.data());

    bool lookup_called = false;
    Vulkan::SceneTargets targets(
        inst, sched, rt,
        [&](VideoCore::ImageId id, u64 uid) -> VideoCore::Image* {
            lookup_called = true;
            (void)id;
            (void)uid;
            return nullptr;
        });

    VideoCore::ImageViewInfo view_info{};
    view_info.format = vk::Format::eR8G8B8A8Unorm;

    // Must not SIGSEGV when backend_ is null or lookup returns nullptr.
    const auto att = targets.Attachment(VideoCore::ImageId{1}, view_info);
    assert(!att.image && !att.view);
    const auto rd = targets.Read(VideoCore::ImageId{1}, view_info);
    assert(!rd.image && !rd.view);
    assert(!targets.CopyProxy(VideoCore::ImageId{1}, VideoCore::ImageId{2}));
    assert(!targets.SetSize({1280, 720}));
    targets.ResolveAll();
    targets.CleanupStaleEntries();
    (void)lookup_called;
}

void TestUpscalerModeSettingsAndPresets() {
    auto& s = BbSettings::Get();
    const int saved_upscaler = s.upscaler.load();
    const int saved_preset = s.preset.load();

    // Verify mode transitions Off -> TAA -> FSR 3.1 -> FSR 4 -> Off and preset scaling.
    s.upscaler = BbSettings::UpscalerOff;
    assert(s.upscaler.load() == BbSettings::UpscalerOff);
    assert(!BbSettings::IsFsr4(s.upscaler.load()));

    s.upscaler = BbSettings::UpscalerTaa;
    assert(s.upscaler.load() == BbSettings::UpscalerTaa);

    s.upscaler = BbSettings::UpscalerFsr3;
    s.preset = 3; // Performance
    const auto perf_sz = Vulkan::SceneResolution::ForPreset(3, {1920, 1080});
    assert(perf_sz.width == 960 && perf_sz.height == 540);

    const auto qual_sz = Vulkan::SceneResolution::ForPreset(1, {1920, 1080});
    assert(qual_sz.width == 1280 && qual_sz.height == 720);

    s.upscaler = BbSettings::UpscalerFsr4;
    assert(BbSettings::IsFsr4(s.upscaler.load()));

    s.upscaler = saved_upscaler;
    s.preset = saved_preset;
}

void TestSceneTargetsWithLiveVulkanIfAvailable() {
    std::unique_ptr<Vulkan::Instance> instance;
    try {
        instance = std::make_unique<Vulkan::Instance>(0, false);
    } catch (...) {
        std::printf("test_upscale_adapter: skipping live Vulkan SceneTargets test (no GPU)\n");
        return;
    }
    if (!instance || !instance->RawAbiHandle()) {
        return;
    }

    Vulkan::Scheduler scheduler{*instance};
    // Note: Runtime requires PageManager/MemoryManager; test SceneTargets lookup + SetSize
    // with a minimal aligned Runtime reference since SetSize/Lookup do not touch Runtime.
    alignas(Vulkan::Runtime) std::array<std::uint8_t, sizeof(Vulkan::Runtime)> dummy_rt{};
    auto& rt = *reinterpret_cast<Vulkan::Runtime*>(dummy_rt.data());

    u64 last_uid_queried = 0xDEADBEEFull;
    u32 lookup_calls = 0;
    Vulkan::SceneTargets targets(
        *instance, scheduler, rt,
        [&](VideoCore::ImageId id, u64 uid) -> VideoCore::Image* {
            ++lookup_calls;
            last_uid_queried = uid;
            (void)id;
            return nullptr;
        });

    targets.SetNative({1920, 1080});
    assert(targets.Native().width == 1920 && targets.Native().height == 1080);

    const u64 gen0 = targets.Generation();
    const u64 epoch0 = VideoCore::ImageStateEpoch();
    const u64 rebind0 = Vulkan::V2Ready::ImageRebindGeneration();

    assert(targets.SetSize({960, 540}));
    assert(targets.Reduced());
    assert(targets.Generation() > gen0);
    assert(VideoCore::ImageStateEpoch() > epoch0);
    if (Vulkan::V2Ready::Available()) {
        assert(Vulkan::V2Ready::ImageRebindGeneration() > rebind0);
    }

    VideoCore::ImageViewInfo view_info{};
    view_info.format = vk::Format::eR8G8B8A8Unorm;

    // Attachment/Read/CopyProxy pass uid=0 wildcard and must return empty without SIGSEGV when
    // lookup returns nullptr.
    const auto att = targets.Attachment(VideoCore::ImageId{7}, view_info);
    assert(!att.image && !att.view);
    assert(lookup_calls >= 1 && last_uid_queried == 0);

    const auto rd = targets.Read(VideoCore::ImageId{7}, view_info);
    assert(!rd.image && !rd.view);
    assert(last_uid_queried == 0);

    assert(!targets.CopyProxy(VideoCore::ImageId{7}, VideoCore::ImageId{8}));

    // Reset back to native.
    assert(targets.SetSize({1920, 1080}));
    assert(!targets.Reduced());

    // ObjectMotion + CameraMotion::PrepareObjectMotion round-trip.
    auto& s = BbSettings::Get();
    const int saved_upscaler = s.upscaler.load();
    const bool saved_obj = s.object_motion.load();
    s.upscaler = BbSettings::UpscalerFsr3;
    s.object_motion = true;

    alignas(VideoCore::TextureCache)
        std::array<std::uint8_t, sizeof(VideoCore::TextureCache)> dummy_tc{};
    auto& tc = *reinterpret_cast<VideoCore::TextureCache*>(dummy_tc.data());

    Vulkan::ObjectMotion obj_motion{*instance, scheduler};
    Vulkan::CameraMotion cam_motion{*instance, scheduler, tc, rt};
    cam_motion.SetObjectMotion(&obj_motion);

    if (obj_motion.Enabled()) {
        assert(Shader::MotionVectors::params_address != 0);
        assert(Shader::MotionVectors::positions_address != 0);

        obj_motion.OnFrameStart();

        Vulkan::ObjectMotion::DrawInfo draw{};
        draw.shader = 0x1111222233334444ull;
        draw.geometry = 0x5555666677778888ull;
        draw.indices = 0x90001000ull;
        draw.topology = 0x1234ull;
        draw.instance_data = 0x5678ull;
        draw.index_count = 36;
        draw.instances = 1;
        draw.vertices = {10, 24};
        const u32 param_idx = obj_motion.PrepareDraw(draw, {1.0f, 2.0f, 3.0f, true});
        assert(param_idx > 0);

        Vulkan::RenderState state{};
        obj_motion.Attach(state, 1280, 720);
        constexpr u32 slot = Shader::MotionVectors::Output;
        assert(state.num_color_attachments > slot);
        assert(state.color_attachments[slot].image_view);
        assert(state.color_attachments[slot].is_clear == 1u);

        obj_motion.RestoreClear(1280, 720);
        Vulkan::RenderState state2{};
        obj_motion.Attach(state2, 1280, 720);
        assert(state2.color_attachments[slot].is_clear == 1u);

        // Wrong size must return false with null handles.
        vk::Image bad_img{};
        vk::ImageView bad_view{};
        assert(!cam_motion.PrepareObjectMotion(640, 360, bad_img, bad_view));
        assert(!bad_img && !bad_view);

        // Matching size must return true with valid handles.
        vk::Image ok_img{};
        vk::ImageView ok_view{};
        assert(cam_motion.PrepareObjectMotion(1280, 720, ok_img, ok_view));
        assert(ok_img && ok_view);
    }

    s.upscaler = saved_upscaler;
    s.object_motion = saved_obj;
}

void TestUiKeepDisplayRedirect() {
    Vulkan::UiComposition::PersistentRedirect state{};

    // Frame K: UI-only draw updates off-screen ui_image.
    assert(!state.CanPreserveUiImage(true, true, false, true));
    state.OnUiPhase();
    assert(state.CanPreserveUiImage(true, true, false, true));

    // Frame K+1: display pass uses redirect; OnDisplayPassEnd clears display_redirect afterwards.
    assert(state.OnFrameStart(true, true, true, false, true));

    // Frame K+2..N: idle title/menu loop only re-presents display buffer without UI redraws.
    // display_redirect must stay active so DisplayPass reads ui_image instead of stale gray ui_color.
    assert(state.OnFrameStart(true, false, true, false, true));
    assert(state.OnFrameStart(true, false, true, false, true));

    // Rollback (BB_UI_KEEP_DISPLAY_REDIRECT=0) clears display_redirect when ui_phase is false.
    assert(!state.OnFrameStart(false, false, true, false, true));

    // Subsequent UI-only overlay/text redraw on the same ui_color preserves existing background.
    state.OnNonDisplayTarget(/*same_ui_color=*/true);
    assert(state.CanPreserveUiImage(true, true, false, true));
    state.OnUiPhase();
    assert(state.OnFrameStart(true, true, true, false, true));

    // Guest drawing into ui_color without entering UI phase invalidates ui_image at next frame.
    state.OnNonDisplayTarget(/*same_ui_color=*/true);
    assert(!state.OnFrameStart(true, false, true, false, true));

    // Guest drawing into another non-display buffer or starting a 3D scene invalidates immediately.
    state.OnUiPhase();
    state.OnNonDisplayTarget(/*same_ui_color=*/false);
    assert(!state.OnFrameStart(true, false, true, false, true));

    state.OnUiPhase();
    state.OnSceneStart();
    assert(!state.OnFrameStart(true, false, true, false, true));

    // Leaving scaled mode or changing output resolution also invalidates.
    state.OnUiPhase();
    assert(!state.OnFrameStart(true, false, /*scaled=*/false, false, true));
    state.OnUiPhase();
    assert(!state.OnFrameStart(true, false, true, /*output_changed=*/true, true));
}

void TestUiDrawEdgeParam() {
    using namespace Vulkan::UiComposition;

    // 21:9 untextured fullscreen fade/dim quad stretches to output edges.
    EdgeStretchInput fade{};
    fade.output_width = 2560;
    fade.output_height = 1080;
    fade.native_ui = true;
    fade.native_viewport = true;
    fade.y_down = true;
    const uint32_t expected_21_9 = EdgeParam(0.75f, 1.0f, true);
    assert(DrawEdgeParam(fade) == expected_21_9);

    // 16:10 (e.g. Steam Deck 1280x800) untextured fullscreen fade stretches vertically.
    EdgeStretchInput deck = fade;
    deck.output_width = 1280;
    deck.output_height = 800;
    const auto deck_edges = ScreenEdges(1280, 800);
    assert(deck_edges[1] < 1.0f);
    assert(DrawEdgeParam(deck) == EdgeParam(deck_edges[0], deck_edges[1], true));

    // 16:9 output needs no edge stretch.
    EdgeStretchInput w16_9 = fade;
    w16_9.output_width = 1920;
    w16_9.output_height = 1080;
    assert(DrawEdgeParam(w16_9) == 0u);

    // Full-screen title art (2048x1024) and glyph atlases (2048x2048) MUST NOT stretch on 21:9.
    EdgeStretchInput title_art = fade;
    title_art.has_primary_texture = true;
    title_art.primary_texture_known = true;
    title_art.primary_tex_width = 2048;
    title_art.primary_tex_height = 1024;
    assert(DrawEdgeParam(title_art) == 0u);

    EdgeStretchInput glyphs = title_art;
    glyphs.primary_tex_width = 2048;
    glyphs.primary_tex_height = 2048;
    assert(DrawEdgeParam(glyphs) == 0u);

    // Unknown primary texture on a textured PS stays unstretched conservatively.
    EdgeStretchInput unknown_tex = title_art;
    unknown_tex.primary_texture_known = false;
    unknown_tex.primary_tex_width = 0;
    unknown_tex.primary_tex_height = 0;
    assert(DrawEdgeParam(unknown_tex) == 0u);

    // Small texture (e.g. 64x64 fade gradient) without stencil still stretches.
    EdgeStretchInput small_tex = title_art;
    small_tex.primary_tex_width = 64;
    small_tex.primary_tex_height = 64;
    assert(DrawEdgeParam(small_tex) == expected_21_9);

    // Stencil-masked UI, clip-disabled draws, and motion-vector draws MUST NOT stretch.
    EdgeStretchInput stenciled = fade;
    stenciled.stencil_active = true;
    assert(DrawEdgeParam(stenciled) == 0u);

    EdgeStretchInput unclipped = fade;
    unclipped.clip_disabled = true;
    assert(DrawEdgeParam(unclipped) == 0u);

    EdgeStretchInput motion = fade;
    motion.motion_vectors = true;
    assert(DrawEdgeParam(motion) == 0u);
}

} // namespace

int main() {
    TestSceneTargetsNullGuards();
    TestUpscalerModeSettingsAndPresets();
    TestSceneTargetsWithLiveVulkanIfAvailable();
    TestUiKeepDisplayRedirect();
    TestUiDrawEdgeParam();
    std::printf("test_upscale_adapter: all tests passed\n");
    return 0;
}
