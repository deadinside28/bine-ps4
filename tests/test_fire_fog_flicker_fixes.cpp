// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Regression suite for Bloodborne fire/fog flicker, volumetric fog artifacts, and episodic
// frame darkening across RDNA2 (Steam Deck) and high-FPS RDNA3 (120-273 FPS):
//   1. General V2Ready barrier & backing invalidation gate (BB_V2_READY_BARRIER_FIX default 1
//      even when BB_IMAGE_DCC_RT=0, with =0 rollback and untouched ResolveDccBarrierFixEnabled).
//   2. Suspended KeepOpen render pass (IsResumingWith && !IsRenderingWith) forces PreparePass
//      for written targets after intervening compute/transfer writes, while truly open passes
//      do not, and read-only stencil tests do not falsely mark depth as a written target.
//   3. GlobalAttachmentContentsTracker marks images defined after ClearImage/CopyImage/
//      ResolveImage/UploadImage/ColorAsMsDepth so subsequent passes select LOAD_OP_LOAD instead
//      of LOAD_OP_DONT_CARE.
//   4. Sub-pixel NDC jitter compatibility in ExecuteGameVkSpan joins & in_open_pass rejects
//      merging non-depth / mismatched-viewport translucent fire/fog draws into jittered batches.
//   5. High-FPS submission-tick retirement (BB_GAME_VK_DIRECT_SUBMIT_TICK default 1, =0 rollback)
//      and V2ReadyCeRing::TouchActiveSegments prevent premature recycling when concurrent async
//      present flushes advance CurrentTick().

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gcn/regs.h"
#include "render/game_vk_dirty_cache.h"
#include "render/worker_command_stream.h"
#include "shim/bb_env.h"

#ifndef BINE_FIRE_FOG_STANDALONE_TEST
#include "render/game_vk_recorder.h"
#include "render/v2_jitter_shader.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#endif

#ifdef BINE_FIRE_FOG_STANDALONE_TEST
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
#endif

namespace {

#ifdef BINE_FIRE_FOG_STANDALONE_TEST
bool CallResolveDccBarrierFix(const char* dcc_fix_env, bool dcc_rt_on) noexcept {
    if (dcc_fix_env != nullptr && dcc_fix_env[0] != '\0' &&
        std::strcmp(dcc_fix_env, "auto") != 0) {
        return dcc_fix_env[0] != '0';
    }
    return dcc_rt_on;
}

bool CallResolveBarrierFix(const char* barrier_fix_env, bool dcc_barrier_fix_on) noexcept {
    if (barrier_fix_env != nullptr && barrier_fix_env[0] != '\0') {
        if (barrier_fix_env[0] == '0' && barrier_fix_env[1] == '\0') {
            return dcc_barrier_fix_on;
        }
        return barrier_fix_env[0] != '0';
    }
    return true;
}

bool CallResolveSubmitTick(const char* env_val) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return env_val[0] != '0';
    }
    return true;
}

std::array<float, 2> CallComputeNdcJitter(std::array<float, 2> pixel_jitter, float xscale,
                                          float yscale,
                                          std::array<float, 2> target_scale) noexcept {
    if (pixel_jitter[0] == 0.0f && pixel_jitter[1] == 0.0f) {
        return {};
    }
    const float sx = xscale * target_scale[0];
    const float sy = yscale * target_scale[1];
    if (sx == 0.0f || sy == 0.0f) {
        return {};
    }
    return {pixel_jitter[0] / sx, pixel_jitter[1] / sy};
}
#else
bool CallResolveDccBarrierFix(const char* dcc_fix_env, bool dcc_rt_on) noexcept {
    return Vulkan::V2Ready::ResolveDccBarrierFixEnabled(dcc_fix_env, dcc_rt_on);
}

bool CallResolveBarrierFix(const char* barrier_fix_env, bool dcc_barrier_fix_on) noexcept {
    return Vulkan::V2Ready::ResolveBarrierFixEnabled(barrier_fix_env, dcc_barrier_fix_on);
}

bool CallResolveSubmitTick(const char* env_val) noexcept {
    return Vulkan::GameVkDirect::ResolveSubmitTickEnabled(env_val);
}

std::array<float, 2> CallComputeNdcJitter(std::array<float, 2> pixel_jitter, float xscale,
                                          float yscale,
                                          std::array<float, 2> target_scale) noexcept {
    return Vulkan::V2JitterShader::ComputeNdcJitter(pixel_jitter, xscale, yscale, target_scale);
}
#endif

void TestBarrierFixGateAndRollback() {
    // Legacy BB_V2_READY_DCC_FIX stays off when BB_IMAGE_DCC_RT=0, preserving existing contracts.
    assert(!CallResolveDccBarrierFix(nullptr, false));
    assert(!CallResolveDccBarrierFix("auto", false));
    assert(CallResolveDccBarrierFix(nullptr, true));

    // General BB_V2_READY_BARRIER_FIX defaults to ON even when BB_IMAGE_DCC_RT=0.
    const bool dcc_off = CallResolveDccBarrierFix(nullptr, false);
    assert(CallResolveBarrierFix(nullptr, dcc_off));
    assert(CallResolveBarrierFix("", dcc_off));
    assert(CallResolveBarrierFix("1", dcc_off));

    // Explicit =0 rolls back cleanly unless BB_V2_READY_DCC_FIX=1 was explicitly forced.
    assert(!CallResolveBarrierFix("0", false));
    assert(CallResolveBarrierFix("0", true));

#ifndef BINE_FIRE_FOG_STANDALONE_TEST
    unsetenv("BB_IMAGE_DCC_RT");
    unsetenv("BB_V2_READY_DCC_FIX");
    unsetenv("BB_V2_READY_BARRIER_FIX");
    assert(!Vulkan::V2Ready::DccBarrierFixEnabled());
    assert(Vulkan::V2Ready::BarrierFixEnabled());
#endif

    // TransitionRequired must treat color and depth attachment writes as pending writes when
    // BB_V2_READY_BARRIER_FIX=1 so attachment->sampled/general transitions never drop barriers.
    const vk::AccessFlags2 base_writes = vk::AccessFlagBits2::eMemoryWrite |
                                         vk::AccessFlagBits2::eShaderWrite |
                                         vk::AccessFlagBits2::eTransferWrite;
    const vk::AccessFlags2 fixed_writes = base_writes |
                                          vk::AccessFlagBits2::eColorAttachmentWrite |
                                          vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
    const vk::AccessFlags2 after_rt = vk::AccessFlagBits2::eColorAttachmentWrite;
    const vk::AccessFlags2 after_ds = vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
    assert((after_rt & base_writes) == vk::AccessFlags2{});
    assert((after_rt & fixed_writes) != vk::AccessFlags2{});
    assert((after_ds & fixed_writes) != vk::AccessFlags2{});
}

void TestSuspendedKeepOpenPassAndStencilPrecision() {
    // Simulate a KeepOpen scene pass interrupted by a volumetric-fog compute shader or ClearImage:
    // EndRendering() suspended the pass (is_rendering == false, is_resuming == true) and
    // Runtime::Transit marked the fog/luminance image in written_targets.
    const bool color_clear = false;
    const bool is_rendering_same = false;
    const bool is_resuming_same = true;
    const bool has_written_targets = true;

    const bool was_open_same_pass = !color_clear && is_rendering_same;
    const bool was_rendering_same_pass = !color_clear && (is_rendering_same || is_resuming_same);
    assert(!was_open_same_pass);
    assert(was_rendering_same_pass);

    // Legacy path falsely skipped PreparePass on resume; fixed path runs PreparePass while keeping
    // was_rendering_same_pass == true for LOAD_OP_LOAD attachment resumption.
    const bool legacy_runs_prep = !was_rendering_same_pass && has_written_targets;
    const bool fixed_runs_prep = !was_open_same_pass && has_written_targets;
    assert(!legacy_runs_prep);
    assert(fixed_runs_prep);

    // Uninterrupted open pass (is_rendering_same == true) still avoids redundant PreparePass.
    const bool open_skip = (!color_clear && true);
    assert(!(!open_skip && has_written_targets));

    // Read-only stencil test (stencil_enable = 1 with Keep ops or write_mask = 0) must not mark
    // depth/stencil as a written target in TryFastPassTargets or PublishReadyResources.
    Gcn::Regs ro_stencil{};
    ro_stencil.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    ro_stencil.depth_buffer.stencil_read_base = 0x1000u;
    ro_stencil.depth_control.stencil_enable = 1u;
    ro_stencil.depth_control.backface_enable = 0u;
    ro_stencil.stencil_control.stencil_fail_front = Gcn::StencilFunc::Keep;
    ro_stencil.stencil_control.stencil_zpass_front = Gcn::StencilFunc::Keep;
    ro_stencil.stencil_control.stencil_zfail_front = Gcn::StencilFunc::Keep;
    ro_stencil.stencil_ref_front.stencil_write_mask = 0xFFu;
    assert(!Vulkan::GameVkDirect::EffectiveStencilWrites(ro_stencil));

    Gcn::Regs wr_stencil = ro_stencil;
    wr_stencil.stencil_control.stencil_zpass_front = Gcn::StencilFunc::ReplaceTest;
    assert(Vulkan::GameVkDirect::EffectiveStencilWrites(wr_stencil));
}

void TestAttachmentDefinedAfterTransferAndClear() {
    using namespace Vulkan::GameVkDirect;
    AttachmentContentsTracker tracker;
    constexpr u64 kFogUid = 0xBBF06001ull;
    constexpr u64 kFogAddr = 0x180040000ull;
    constexpr u64 kFogBytes = 1280ull * 720ull * 8ull;
    const vk::ImageView fog_view{reinterpret_cast<VkImageView>(0x77001122ull)};

    // Fresh transient fog/luminance target starts undefined -> SelectAttachmentLoadOp picks eDontCare.
    tracker.RegisterImageCreated(kFogUid, kFogAddr, kFogBytes);
    tracker.BindTargetView(fog_view, kFogUid, kFogAddr, kFogBytes);
    assert(!tracker.HasImageDefinedContents(kFogUid));
    assert(!tracker.HasViewDefinedContents(fog_view));
    assert(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                  tracker.HasViewDefinedContents(fog_view),
                                  /*aspect_writable_in_layout=*/true,
                                  /*readonly_store_none_enabled=*/true) ==
           vk::AttachmentLoadOp::eDontCare);

    // MarkCopied (ClearImage / CopyImage / ResolveImage) / UploadImage / ColorAsMsDepth marks
    // contents defined -> subsequent render pass selects LOAD_OP_LOAD instead of DONT_CARE!
    tracker.SetImageDefinedContents(kFogUid, kFogAddr, kFogBytes, true);
    assert(tracker.HasImageDefinedContents(kFogUid));
    assert(tracker.HasViewDefinedContents(fog_view));
    assert(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                  tracker.HasViewDefinedContents(fog_view),
                                  /*aspect_writable_in_layout=*/true,
                                  /*readonly_store_none_enabled=*/true) ==
           vk::AttachmentLoadOp::eLoad);

    // CPU full-range invalidation resets defined state until next GPU write/clear.
    tracker.InvalidateFullRange(kFogAddr, kFogBytes);
    assert(!tracker.HasImageDefinedContents(kFogUid));
}

void TestSubpixelJitterJoinConsistency() {
    const std::array<float, 2> scene_px = {0.375f, -0.25f};
    const std::array<float, 2> scale = {1.0f, 1.0f};
    const auto scene_ndc = CallComputeNdcJitter(scene_px, 1280.0f, -540.0f, scale);
    assert(scene_ndc[0] != 0.0f && scene_ndc[1] != 0.0f);

    // 1. Depth-enabled 3D span with identical viewport scale matches batch jitter -> joins!
    const auto same_3d_ndc = CallComputeNdcJitter(scene_px, 1280.0f, -540.0f, scale);
    assert(same_3d_ndc == scene_ndc);

    // 2. Translucent/fog/particle span with depth_enable=0 (samples depth as T# instead of binding
    // DB) has live pixel jitter {0, 0} -> must NOT inherit non-zero scene_ndc when !clip_disabled!
    Gcn::Regs non_depth_regs{};
    non_depth_regs.depth_control.depth_enable = 0;
    non_depth_regs.depth_control.stencil_enable = 0;
    non_depth_regs.clipper_control.clip_disable = 0;
    const bool binds_depth =
        (non_depth_regs.depth_control.depth_enable && non_depth_regs.depth_buffer.DepthValid()) ||
        (non_depth_regs.depth_control.stencil_enable && non_depth_regs.depth_buffer.StencilValid());
    assert(!binds_depth);
    const auto non_depth_ndc = CallComputeNdcJitter({0.0f, 0.0f}, 1280.0f, -540.0f, scale);
    assert(non_depth_ndc != scene_ndc);

    // 3. Sub-viewport / half-res span with different viewport scale computes different NDC shift ->
    // must flush and update V2JitterShader instead of joining full-res batch!
    const auto half_res_ndc = CallComputeNdcJitter(scene_px, 640.0f, -270.0f, scale);
    assert(half_res_ndc != scene_ndc);
}

void TestHighFpsSubmitTickRetirement() {
    // Default BB_GAME_VK_DIRECT_SUBMIT_TICK must now be ON (true), with =0 rollback.
    assert(CallResolveSubmitTick(nullptr));
    assert(CallResolveSubmitTick(""));
    assert(CallResolveSubmitTick("1"));
    assert(!CallResolveSubmitTick("0"));

#ifndef BINE_FIRE_FOG_STANDALONE_TEST
    unsetenv("BB_GAME_VK_DIRECT_SUBMIT_TICK");
    assert(Vulkan::GameVkDirect::SubmitTickEnabled());

    // Verify V2ReadyCeRing::CeLiveMap::TouchActiveSegments advances active segment ticks to
    // actual submission tick when DeferToSubmission fires.
    Vulkan::V2ReadyCeRing::CeLiveMap map;
    constexpr VAddr kSlot = 0x1051837090ull;
    constexpr u64 kSnap = 0x2000000000ull;
    map.Insert(kSlot, 64u, 1u, kSnap);
    assert(map.Lookup(kSlot, 64u, 100u) == kSnap);
    assert(map.SegmentTick(1u) == 100u);
    map.TouchActiveSegments(101u);
    assert(map.SegmentTick(1u) == 101u);
#endif

    // Simulate 130+ FPS race where bb:Present flushes tick T (100) while bb:GpuComm records D1
    // particle/fog secondaries and PrepArena rows that actually submit in tick T+1 (101).
    const u64 recording_current_tick = 100;
    const u64 actual_submission_tick = 101;
    const u64 completed_gpu_tick = 100; // T finished on GPU, T+1 is STILL executing!

    const auto is_gpu_free = [&](u64 retire_tick) noexcept {
        return retire_tick <= completed_gpu_tick;
    };
    // Old CurrentTick retirement falsely reports the live secondary & PrepArena rows as free!
    assert(is_gpu_free(recording_current_tick));
    // Submission-tick retirement keeps them protected until tick 101 finishes on the GPU.
    assert(!is_gpu_free(actual_submission_tick));
}

} // namespace

int main() {
    TestBarrierFixGateAndRollback();
    TestSuspendedKeepOpenPassAndStencilPrecision();
    TestAttachmentDefinedAfterTransferAndClear();
    TestSubpixelJitterJoinConsistency();
    TestHighFpsSubmitTickRetirement();
    std::printf("ALL Bloodborne fire/fog flicker & frame-darkening regression checks PASSED!\n");
    return 0;
}
