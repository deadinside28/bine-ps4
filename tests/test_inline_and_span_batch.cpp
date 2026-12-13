// SPDX-License-Identifier: MPL-2.0
// Unit tests for inline-tail elimination and in-pass span batching:
//   1. EffectivePassScale (UI redirect rules, depth-only false positive, frame-boundary G-buffer)
//   2. Dual-slot clip_space Directory model (variants[0] = [-1,1], variants[1] = [0,1])
//   3. SnapshotMatchesWrittenStatics (cb_base_bound zero-mask & db_z_act unused_attachments)
//   4. SpanOcclusion edge handling without RangeSkip (preamble + uncovered-span split)
//   5. DEFER_PREPASS_DMA memory-ordering safety (non-conflicting vs WAR / target overlap)

#include "render/game_vk_pass_scale.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using namespace Vulkan::GameVkDirect;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

bool Near(float a, float b) noexcept {
    return std::fabs(a - b) < 1e-4f;
}

u32 PackSize(u32 w, u32 h) noexcept {
    return (w & 0xFFFFu) | ((h & 0xFFFFu) << 16);
}

// ============================================================================
// Test 1: EffectivePassScale (ResolveEffectivePassScale in game_vk_pass_scale.cpp)
// ============================================================================
void TestEffectivePassScale() {
    // 1a. Depth-only pass (ps=0, cb0_addr=0) with stale raw_cb0_addr == ui_color_addr
    //     and non-UI depth buffer MUST get scale={1,1}, scene_size=0 (NOT {2,2}).
    {
        PassScaleInput in{};
        in.cb0_addr = 0;
        in.raw_cb0_addr = 0x10000000ull; // stale CB_COLOR0_BASE from previous UI pass
        in.db_addr = 0x200000ull;        // shadow/depth prepass buffer != ui_depth_addr
        in.active_color_count = 0;
        in.target_width = 1024;
        in.target_height = 1024;
        in.ui_phase_active = true;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_depth_addr = 0x11000000ull;
        in.env_ui_guest_width = 960;
        in.env_ui_guest_height = 540;
        in.env_ui_output_width = 1920;
        in.env_ui_output_height = 1080;
        in.env_scene_size = 0;
        in.env_target_scale = {2.0f, 2.0f};
        in.env_configured_scene_size = PackSize(960, 540);
        in.env_configured_scene_scale = {1.0f, 1.0f};

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(Near(out.scale[0], 1.0f) && Near(out.scale[1], 1.0f),
              "1a: depth-only pass with stale raw_cb0_addr gets 1x1 scale");
        Check(out.scene_size == 0u, "1a: depth-only pass gets scene_size=0");

        // Verify legacy mode (ui_scale_fix_enabled=false, sliced_fix_enabled=false) reproduces the old 2x2 misprediction.
        PassScaleInput legacy = in;
        legacy.ui_scale_fix_enabled = false;
        legacy.sliced_fix_enabled = false;
        const PassScaleOutput legacy_out = ResolveEffectivePassScale(legacy);
        Check(Near(legacy_out.scale[0], 2.0f) && Near(legacy_out.scale[1], 2.0f),
              "1a: legacy rollback preserves pre-fix behaviour");
    }

    // 1b. Pass into ui_color_addr recorded ahead of bb:GpuComm (!ui_phase_active) resolves
    //     UI redirect scale when ui_phase_predicted is true, and 1x1 before UI phase begins.
    {
        PassScaleInput in{};
        in.cb0_addr = 0x10000000ull;
        in.raw_cb0_addr = 0x10000000ull;
        in.db_addr = 0;
        in.active_color_count = 1;
        in.target_width = 960;
        in.target_height = 540;
        in.ui_phase_active = false;
        in.ui_phase_predicted = false;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_depth_addr = 0x11000000ull;
        in.env_ui_guest_width = 960;
        in.env_ui_guest_height = 540;
        in.env_ui_output_width = 1920;
        in.env_ui_output_height = 1080;
        in.env_scene_size = PackSize(960, 540);
        in.env_target_scale = {1.0f, 1.0f};

        const PassScaleOutput pre_ui = ResolveEffectivePassScale(in);
        Check(Near(pre_ui.scale[0], 1.0f) && Near(pre_ui.scale[1], 1.0f),
              "1b: pre-UI pass into ui_color_addr before UI phase gets 1x1 scale");
        Check(pre_ui.scene_size == PackSize(960, 540),
              "1b: pre-UI pass matching scene size keeps scene_size");

        in.ui_phase_predicted = true;
        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(Near(out.scale[0], 2.0f) && Near(out.scale[1], 2.0f),
              "1b: UI pass recorded before bb:GpuComm ui_phase_active gets UI scale when predicted");
        Check(out.scene_size == 0u,
              "1b: UI pass clears scene_size");
    }

    // 1c. Pass into ui_color_addr WITH mismatched depth buffer or MRT cancels UI redirect.
    {
        PassScaleInput in{};
        in.cb0_addr = 0x10000000ull;
        in.raw_cb0_addr = 0x10000000ull;
        in.db_addr = 0x22000000ull; // != ui_depth_addr
        in.active_color_count = 1;
        in.target_width = 512;
        in.target_height = 512;
        in.ui_phase_active = true;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_depth_addr = 0x11000000ull;
        in.env_ui_guest_width = 960;
        in.env_ui_guest_height = 540;
        in.env_ui_output_width = 1920;
        in.env_ui_output_height = 1080;
        in.env_scene_size = 0;
        in.env_target_scale = {2.0f, 2.0f};

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(Near(out.scale[0], 1.0f) && Near(out.scale[1], 1.0f) && out.scene_size == 0u,
              "1c: mismatched depth cancels UI redirect");

        in.db_addr = 0x11000000ull;
        in.active_color_count = 2; // MRT cancels UI redirect
        const PassScaleOutput mrt_out = ResolveEffectivePassScale(in);
        Check(Near(mrt_out.scale[0], 1.0f) && Near(mrt_out.scale[1], 1.0f) &&
                  mrt_out.scene_size == 0u,
              "1c: MRT (>1 colour target) cancels UI redirect");
    }

    // 1d. Genuine UI pass in UI phase gets 2x2 scale (and 1x1 if native 1920x1080 viewport).
    {
        PassScaleInput in{};
        in.cb0_addr = 0x10000000ull;
        in.raw_cb0_addr = 0x10000000ull;
        in.db_addr = 0x11000000ull;
        in.active_color_count = 1;
        in.target_width = 960;
        in.target_height = 540;
        in.ui_phase_active = true;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_depth_addr = 0x11000000ull;
        in.env_ui_guest_width = 960;
        in.env_ui_guest_height = 540;
        in.env_ui_output_width = 1920;
        in.env_ui_output_height = 1080;
        in.env_ui_native_ui = true;
        in.native_viewport = false;

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(Near(out.scale[0], 2.0f) && Near(out.scale[1], 2.0f) && out.scene_size == 0u,
              "1d: valid UI pass gets 2x2 scale");

        in.native_viewport = true;
        const PassScaleOutput native_out = ResolveEffectivePassScale(in);
        Check(Near(native_out.scale[0], 1.0f) && Near(native_out.scale[1], 1.0f) &&
                  native_out.scene_size == 0u,
              "1d: native-viewport UI pass gets 1x1 scale");
    }

    // 1e. G-buffer pass of frame N+1 recorded while live env_scene_size == 0 (end of frame N UI)
    //     resolves configured_scene_size and configured_scene_scale.
    {
        PassScaleInput in{};
        in.cb0_addr = 0x30000000ull;
        in.raw_cb0_addr = 0x30000000ull;
        in.db_addr = 0x31000000ull;
        in.active_color_count = 5; // G-buffer MRT
        in.target_width = 960;
        in.target_height = 544; // within kTilePadSlack (128) of 960x540
        in.ui_phase_active = true;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_output_width = 1920;
        in.env_ui_output_height = 1080;
        in.env_scene_size = 0; // frame N ended in UI phase
        in.env_target_scale = {2.0f, 2.0f};
        in.env_configured_scene_size = PackSize(960, 540);
        in.env_configured_scene_scale = {1.0f, 1.0f};

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(out.scene_size == PackSize(960, 540),
              "1e: frame-boundary G-buffer gets configured_scene_size");
        Check(Near(out.scale[0], 1.0f) && Near(out.scale[1], 1.0f),
              "1e: frame-boundary G-buffer gets configured_scene_scale");

        // Shadow map (2048x2048) in the same window must NOT get scene_size.
        in.target_width = 2048;
        in.target_height = 2048;
        const PassScaleOutput shadow_out = ResolveEffectivePassScale(in);
        Check(shadow_out.scene_size == 0u && Near(shadow_out.scale[0], 1.0f),
              "1e: shadow map outside kTilePadSlack stays scene_size=0, scale=1x1");
    }

    // 1f. Double-buffered UI colour target (cb0_addr != env_ui_color_addr) during predicted UI
    //     phase resolves UI scale while bb:GpuComm still reports non-zero env_scene_size, unless
    //     the target matches a known scene RT address or mismatches guest UI dimensions.
    {
        PassScaleInput in{};
        in.cb0_addr = 0x10800000ull; // alternate double-buffered UI target
        in.raw_cb0_addr = 0x10800000ull;
        in.active_color_count = 1;
        in.target_width = 896;  // 64-px tile-padded pitch for 856x536
        in.target_height = 544; // tile-padded height for 856x536
        in.ui_phase_active = false;
        in.ui_phase_predicted = true;
        in.env_ui_color_addr = 0x10000000ull;
        in.env_ui_guest_width = 856;
        in.env_ui_guest_height = 536;
        in.env_ui_output_width = 1280;
        in.env_ui_output_height = 800;
        in.env_ui_native_ui = true;
        in.native_viewport = false;
        in.env_scene_size = PackSize(1280, 720);
        in.env_target_scale = {0.75f, 0.75f};

        const PassScaleOutput ui_out = ResolveEffectivePassScale(in);
        Check(Near(ui_out.scale[0], 1280.0f / 856.0f) &&
                  Near(ui_out.scale[1], 800.0f / 536.0f) && ui_out.scene_size == 0u,
              "1f: double-buffered UI target in predicted UI phase gets UI scale");

        in.matches_scene_rt_addr = true;
        in.scene_guest_width = 856;
        in.scene_guest_height = 536;
        const PassScaleOutput scene_rt_out = ResolveEffectivePassScale(in);
        Check(Near(scene_rt_out.scale[0], 0.75f) && Near(scene_rt_out.scale[1], 0.75f) &&
                  scene_rt_out.scene_size == PackSize(1280, 720),
              "1f: known scene RT address is not treated as double-buffered UI target");
    }
}

// ============================================================================
// Test 2: Dual-slot clip_space Directory semantics (mirrors game_vk_directory.cpp)
// ============================================================================
struct MockPublishedPipeline {
    u64 vs = 0;
    u64 ps = 0;
    u64 static_hash = 0;
    u64 dynamic_base_hash = 0;
    u32 clip_cntl_word = 0; // 0xA204: bit 19 = clip_space
    u64 vk_pipeline = 0;
    bool eligible = true;

    [[nodiscard]] u8 ClipSpace() const noexcept {
        return static_cast<u8>((clip_cntl_word >> 19) & 1u);
    }
};

struct MockEntrySlot {
    u64 vs = 0;
    u64 ps = 0;
    u64 statics = 0;
    bool used = false;
    const MockPublishedPipeline* value = nullptr;
    std::array<const MockPublishedPipeline*, 2> clip_variants{nullptr, nullptr};
};

class MockDualClipDirectory {
public:
    void Publish(std::unique_ptr<MockPublishedPipeline> entry) {
        const MockPublishedPipeline* raw = entry.get();
        const u8 cs = raw->ClipSpace();
        if (!slot_.used) {
            slot_.used = true;
            slot_.vs = raw->vs;
            slot_.ps = raw->ps;
            slot_.statics = raw->static_hash;
            slot_.value = raw;
            slot_.clip_variants[cs] = raw;
            slot_.clip_variants[cs ^ 1u] = nullptr;
            storage_.push_back(std::move(entry));
            return;
        }
        if (slot_.vs == raw->vs && slot_.ps == raw->ps && slot_.statics == raw->static_hash) {
            if (slot_.value != nullptr && slot_.value->eligible && raw->eligible &&
                slot_.clip_variants[cs] == nullptr) {
                storage_.push_back(std::move(entry));
                slot_.clip_variants[cs] = raw;
                return;
            }
        }
    }

    [[nodiscard]] bool HasStableEntry(u64 vs, u64 ps, u64 statics, u64 dyn_hash) const noexcept {
        if (!slot_.used || slot_.vs != vs || slot_.ps != ps || slot_.statics != statics) {
            return false;
        }
        for (u32 i = 0; i < 2; ++i) {
            if (slot_.clip_variants[i] != nullptr && slot_.clip_variants[i]->eligible &&
                slot_.clip_variants[i]->dynamic_base_hash == dyn_hash) {
                return true;
            }
        }
        if (slot_.clip_variants[0] == nullptr || slot_.clip_variants[1] == nullptr) {
            return false;
        }
        return false;
    }

    [[nodiscard]] const MockPublishedPipeline* FindPipeline(u64 vs, u64 ps, u64 statics,
                                                            int preferred_clip_space = -1) const
        noexcept {
        if (!slot_.used || slot_.vs != vs || slot_.ps != ps || slot_.statics != statics) {
            return nullptr;
        }
        if (preferred_clip_space == 0 || preferred_clip_space == 1) {
            if (slot_.clip_variants[u32(preferred_clip_space)] != nullptr) {
                return slot_.clip_variants[u32(preferred_clip_space)];
            }
        }
        return slot_.value;
    }

private:
    MockEntrySlot slot_{};
    std::vector<std::unique_ptr<MockPublishedPipeline>> storage_;
};

void TestDualClipSpaceDirectory() {
    MockDualClipDirectory dir;
    constexpr u64 kVs = 0x100100ull;
    constexpr u64 kPs = 0x200200ull;
    constexpr u64 kStatics = 0xABCDEF01ull;
    constexpr u64 kPipeHandle = 0x7777ull;
    constexpr u64 kDynMinusOne = 0x11111111ull;
    constexpr u64 kDynZeroToOne = 0x22222222ull;

    // Publish clip_space = 0 ([-1, 1]) first.
    auto p0 = std::make_unique<MockPublishedPipeline>();
    p0->vs = kVs;
    p0->ps = kPs;
    p0->static_hash = kStatics;
    p0->dynamic_base_hash = kDynMinusOne;
    p0->clip_cntl_word = 0x00010000u; // bit 19 = 0
    p0->vk_pipeline = kPipeHandle;
    dir.Publish(std::move(p0));

    Check(dir.HasStableEntry(kVs, kPs, kStatics, kDynMinusOne),
          "2: clip_space=0 is stable after first publish");
    Check(!dir.HasStableEntry(kVs, kPs, kStatics, kDynZeroToOne),
          "2: clip_space=1 is NOT stable yet so publisher populates second slot");

    // Publish clip_space = 1 ([0, 1]) sharing the same VkPipeline.
    auto p1 = std::make_unique<MockPublishedPipeline>();
    p1->vs = kVs;
    p1->ps = kPs;
    p1->static_hash = kStatics;
    p1->dynamic_base_hash = kDynZeroToOne;
    p1->clip_cntl_word = 0x00090000u; // bit 19 = 1
    p1->vk_pipeline = kPipeHandle;
    dir.Publish(std::move(p1));

    Check(dir.HasStableEntry(kVs, kPs, kStatics, kDynMinusOne),
          "2: clip_space=0 remains stable after clip_space=1 publish");
    Check(dir.HasStableEntry(kVs, kPs, kStatics, kDynZeroToOne),
          "2: clip_space=1 is stable after second publish");

    const MockPublishedPipeline* f0 = dir.FindPipeline(kVs, kPs, kStatics, 0);
    const MockPublishedPipeline* f1 = dir.FindPipeline(kVs, kPs, kStatics, 1);
    Check(f0 != nullptr && f1 != nullptr && f0 != f1,
          "2: both clip_space variants coexist in the directory");
    Check(f0->ClipSpace() == 0 && f0->dynamic_base_hash == kDynMinusOne,
          "2: preferred_clip_space=0 returns [-1,1] snapshot with matching dynamic hash");
    Check(f1->ClipSpace() == 1 && f1->dynamic_base_hash == kDynZeroToOne,
          "2: preferred_clip_space=1 returns [0,1] snapshot with matching dynamic hash");
    Check(f0->vk_pipeline == f1->vk_pipeline,
          "2: both variants share the same compiled pipeline handle");
}

// ============================================================================
// Test 3: SnapshotMatchesWrittenStatics (cb_base_bound & db_z_act)
// ============================================================================
enum class MockStaticsResult { Ok, ColorBaseBound, DbZInfoActive, DbZBaseBound };

struct MockStaticsState {
    u32 snap_target_mask = 0;
    u32 shadow_target_mask = 0;
    bool writes_tmask = false;
    u32 snap_cb1_base = 0;
    u32 shadow_cb1_base = 0;
    bool writes_cb1_base = false;
    bool keep_tmask_zero = true;

    u32 snap_z_info = 0;
    u32 shadow_z_info = 0;
    bool writes_z_info = false;
    u32 snap_z_base = 0;
    u32 shadow_z_base = 0;
    bool writes_z_base = false;
    u32 snap_s_info = 0;
    u32 shadow_s_info = 0;
    u32 snap_s_base = 0;
    u32 shadow_s_base = 0;
    u32 snap_depth_ctl = 0;
    u32 shadow_depth_ctl = 0;
    bool writes_depth_ctl = false;

    bool unused_attachments_cap = true;
    bool unused_depth_match_flag = true;
};

MockStaticsResult EvalMockStatics(const MockStaticsState& st) noexcept {
    const u32 eff_tmask = st.writes_tmask ? st.shadow_target_mask : st.snap_target_mask;
    const bool snap_cb1_enabled =
        st.keep_tmask_zero || (((st.snap_target_mask >> 4) & 0xFu) != 0);
    const bool both_tmask_zero =
        (((st.snap_target_mask >> 4) & 0xFu) == 0) && (((eff_tmask >> 4) & 0xFu) == 0);
    if (st.writes_cb1_base && snap_cb1_enabled && !both_tmask_zero) {
        if ((st.shadow_cb1_base != 0) != (st.snap_cb1_base != 0)) {
            return MockStaticsResult::ColorBaseBound;
        }
    }

    const u32 eff_z_base = st.writes_z_base ? st.shadow_z_base : st.snap_z_base;
    const bool snap_z_on = (st.snap_z_info & 0x3u) != 0 && st.snap_z_base != 0;
    const bool eff_z_on = (st.shadow_z_info & 0x3u) != 0 && eff_z_base != 0;
    const bool snap_s_on = (st.snap_s_info & 0x1u) != 0 && st.snap_s_base != 0;
    const bool eff_s_on = (st.shadow_s_info & 0x1u) != 0 && st.shadow_s_base != 0;
    const u32 eff_depth_ctl = st.writes_depth_ctl ? st.shadow_depth_ctl : st.snap_depth_ctl;
    const bool eff_stencil_en = eff_s_on && ((eff_depth_ctl & 0x1u) != 0);
    const bool eff_depth_en = eff_z_on && ((eff_depth_ctl & 0x2u) != 0);
    const bool eff_bounds_en = (eff_z_on || eff_s_on) && ((eff_depth_ctl & 0x8u) != 0);
    const bool unused_depth_ok = st.unused_depth_match_flag && st.unused_attachments_cap &&
                                 ((snap_z_on && !eff_z_on && !eff_s_on) ||
                                  (!snap_z_on && !snap_s_on && eff_z_on)) &&
                                 !eff_depth_en && !eff_stencil_en && !eff_bounds_en;
    if (st.writes_z_info && ((st.shadow_z_info & 0xFu) != (st.snap_z_info & 0xFu))) {
        const bool samples_matter =
            (snap_s_on || eff_s_on) && ((st.shadow_z_info & 0xCu) != (st.snap_z_info & 0xCu));
        if (snap_z_on || eff_z_on || samples_matter) {
            if (samples_matter || !unused_depth_ok) {
                return MockStaticsResult::DbZInfoActive;
            }
        }
    }
    if (st.writes_z_base && (st.shadow_z_base != 0) != (st.snap_z_base != 0) &&
        !unused_depth_ok) {
        return MockStaticsResult::DbZBaseBound;
    }
    return MockStaticsResult::Ok;
}

void TestStaticsRelaxation() {
    // 3a. CB_COLOR1_BASE changes from 0 to non-zero when slot 1 target_mask == 0 in both states.
    {
        MockStaticsState st{};
        st.snap_target_mask = 0x0000000Fu; // only slot 0 enabled; slot 1 == 0
        st.shadow_target_mask = 0x0000000Fu;
        st.writes_tmask = true;
        st.snap_cb1_base = 0;
        st.shadow_cb1_base = 0x400000u;
        st.writes_cb1_base = true;
        Check(EvalMockStatics(st) == MockStaticsResult::Ok,
              "3a: CB_COLOR1_BASE change with slot 1 mask=0 in both states passes");

        // When slot 1 mask is non-zero, it MUST still reject with ColorBaseBound.
        st.shadow_target_mask = 0x000000FFu;
        Check(EvalMockStatics(st) == MockStaticsResult::ColorBaseBound,
              "3a: CB_COLOR1_BASE change with slot 1 mask!=0 rejects ColorBaseBound");
    }

    // 3b. DB_Z_INFO=0 against snap_z_on=true with depth/stencil/bounds disabled + unused_attachments.
    {
        MockStaticsState st{};
        st.snap_z_info = 0x3u; // Z_32_FLOAT
        st.snap_z_base = 0x500000u;
        st.shadow_z_info = 0u; // format = INVALID
        st.writes_z_info = true;
        st.writes_depth_ctl = true;
        st.shadow_depth_ctl = 0u; // depth_enable=0, stencil_enable=0, depth_bounds_enable=0
        st.unused_attachments_cap = true;
        st.unused_depth_match_flag = true;
        Check(EvalMockStatics(st) == MockStaticsResult::Ok,
              "3b: DB_Z_INFO=0 with tests off and unused_attachments passes");

        // Stale depth_enable=1 when DB_Z_INFO=0 (!eff_z_on) still passes because depth test is inactive.
        st.shadow_depth_ctl = 0x2u;
        Check(EvalMockStatics(st) == MockStaticsResult::Ok,
              "3b: DB_Z_INFO=0 with stale depth_enable=1 still passes");

        // Symmetric case: !snap_z_on with live eff_z_on=true and depth_enable=0 passes, depth_enable=1 rejects.
        MockStaticsState sym{};
        sym.snap_z_info = 0u;
        sym.snap_z_base = 0u;
        sym.shadow_z_info = 0x3u;
        sym.shadow_z_base = 0x500000u;
        sym.writes_z_info = true;
        sym.writes_z_base = true;
        sym.writes_depth_ctl = true;
        sym.shadow_depth_ctl = 0u;
        sym.unused_attachments_cap = true;
        sym.unused_depth_match_flag = true;
        Check(EvalMockStatics(sym) == MockStaticsResult::Ok,
              "3b: !snap_z_on with live depth and tests off passes");
        sym.shadow_depth_ctl = 0x2u;
        Check(EvalMockStatics(sym) == MockStaticsResult::DbZInfoActive,
              "3b: !snap_z_on with live depth and depth_enable=1 rejects DbZInfoActive");

        // Disabling unused_attachments capability MUST reject with DbZInfoActive.
        st.shadow_depth_ctl = 0u;
        st.unused_attachments_cap = false;
        Check(EvalMockStatics(st) == MockStaticsResult::DbZInfoActive,
              "3b: DB_Z_INFO=0 without unused_attachments rejects DbZInfoActive");
    }
}

// ============================================================================
// Test 4: SpanOcclusion edge case without RangeSkip
// ============================================================================
struct RecordedMockSpan {
    u32 draws = 0;
    u32 occ_events = 0;
    bool covers_all_draws = true;
};

void TestSpanOcclusionWithoutRangeSkip() {
    // 4a. Sequence ZPASS_DONE(a0) -> Draw1 -> ZPASS_DONE(a1) -> Draw2 -> ZPASS_DONE(a2)
    //     with RangeSkip=false and occ_edge_fix=true: leading ZPASS_DONE enters preamble,
    //     so the span covers all draws (covers_all_draws == true).
    {
        const bool range_skip = false;
        const bool occ_edge_fix = true;
        const bool span_occ_active = true;

        std::vector<u64> preamble_occ;
        bool open = false;
        RecordedMockSpan cur{};
        std::vector<RecordedMockSpan> closed;

        auto on_zpass = [&](u64 addr) {
            const bool uncovered_reject =
                occ_edge_fix && open && cur.draws != 0 && !cur.covers_all_draws;
            if (uncovered_reject) {
                closed.push_back(cur);
                open = false;
                cur = {};
            }
            if (open) {
                ++cur.occ_events;
            } else {
                const bool occ_preamble_wanted =
                    occ_edge_fix && span_occ_active && (true || !preamble_occ.empty());
                if (range_skip || occ_preamble_wanted) {
                    preamble_occ.push_back(addr);
                }
            }
        };
        auto on_draw = [&]() {
            if (!open) {
                open = true;
                cur = {};
                if (!preamble_occ.empty()) {
                    cur.occ_events += u32(preamble_occ.size());
                    cur.covers_all_draws = true;
                    preamble_occ.clear();
                } else {
                    cur.covers_all_draws = false;
                }
            }
            ++cur.draws;
        };

        on_zpass(0x1000ull);
        on_draw();
        on_zpass(0x1008ull);
        on_draw();
        on_zpass(0x1010ull);
        closed.push_back(cur);

        Check(closed.size() == 1u, "4a: single covered occlusion span formed without RangeSkip");
        Check(closed[0].draws == 2u && closed[0].occ_events == 3u && closed[0].covers_all_draws,
              "4a: span has covers_all_draws==true so execute does not reject under open query");
    }

    // 4b. Ironclad guard: if Draw0 opened an uncovered span before ZPASS_DONE(a1),
    //     ZPASS_DONE(a1) closes the 1-draw prefix (0 occ events) and starts a covered span for
    //     Draw1..Draw2 instead of producing an uncovered multi-draw occlusion span.
    {
        const bool occ_edge_fix = true;
        std::vector<u64> preamble_occ;
        bool open = false;
        RecordedMockSpan cur{};
        std::vector<RecordedMockSpan> closed;

        auto on_zpass = [&](u64 addr) {
            if (occ_edge_fix && open && cur.draws != 0 && !cur.covers_all_draws) {
                closed.push_back(cur);
                open = false;
                cur = {};
            }
            if (open) {
                ++cur.occ_events;
            } else {
                preamble_occ.push_back(addr);
            }
        };
        auto on_draw = [&]() {
            if (!open) {
                open = true;
                cur = {};
                if (!preamble_occ.empty()) {
                    cur.occ_events += u32(preamble_occ.size());
                    cur.covers_all_draws = true;
                    preamble_occ.clear();
                } else {
                    cur.covers_all_draws = false;
                }
            }
            ++cur.draws;
        };

        on_draw(); // Draw0 without leading ZPASS_DONE -> uncovered
        on_zpass(0x2000ull);
        on_draw(); // Draw1
        on_zpass(0x2008ull);
        on_draw(); // Draw2
        on_zpass(0x2010ull);
        closed.push_back(cur);

        Check(closed.size() == 2u, "4b: uncovered prefix split from covered occlusion span");
        Check(closed[0].draws == 1u && closed[0].occ_events == 0u,
              "4b: 1-draw prefix has 0 occlusion events (runs via inherited_queries)");
        Check(closed[1].draws == 2u && closed[1].occ_events == 3u && closed[1].covers_all_draws,
              "4b: remaining draws form a covered occlusion span");
    }
}

// ============================================================================
// Test 5: DEFER_PREPASS_DMA memory-ordering safety (CanDeferDmaBeforeBatch)
// ============================================================================
void TestDeferPrepassDmaSafety() {
    const std::array<DmaAddressRange, 2> targets{{
        {0x10000000ull, 0x10400000ull}, // RT0
        {0x20000000ull, 0x20200000ull}, // DB
    }};
    const std::array<DmaAddressRange, 2> span1_reads{{
        {0x30000000ull, 0x30010000ull}, // Buffer B1 (VB/IB read by S1)
        {0x30020000ull, 0x30024000ull},
    }};

    // 5a. DMA_DATA to unrelated buffer B2 keeps pending_game_vk open (S1 + S2 coalesce).
    Check(CanDeferDmaBeforeBatch(true, true, false, false, 0x40000000ull, 0x41000000ull, 4096u,
                                 false, false, targets, span1_reads, false),
          "5a: non-conflicting DMA to B2 keeps pending batch open");

    // 5b. DMA_DATA to buffer B1 read by S1 (WAR hazard) MUST flush batch S1!
    Check(!CanDeferDmaBeforeBatch(true, true, false, false, 0x30008000ull, 0x41000000ull, 1024u,
                                  false, false, targets, span1_reads, false),
          "5b: WAR hazard against S1 exact_read_ranges forces flush");

    // 5c. DMA_DATA overlapping ReadyDrawReads of S1 (WAR hazard) MUST flush batch S1!
    Check(!CanDeferDmaBeforeBatch(true, true, false, false, 0x40000000ull, 0x41000000ull, 1024u,
                                  false, false, targets, span1_reads, true),
          "5c: WAR hazard against S1 ReadyDrawReads forces flush");

    // 5d. DMA_DATA writing to target_images (WAW) or reading from target_images (RAW) MUST flush!
    Check(!CanDeferDmaBeforeBatch(true, true, false, false, 0x10100000ull, 0x41000000ull, 4096u,
                                  false, false, targets, span1_reads, false),
          "5d: DMA dst overlapping RT0 forces flush");
    Check(!CanDeferDmaBeforeBatch(true, true, false, false, 0x40000000ull, 0x20100000ull, 4096u,
                                  false, false, targets, span1_reads, false),
          "5d: DMA src overlapping DB (RAW) forces flush");

    // 5e. Open render pass on scheduler or batch_in_open_pass MUST flush!
    Check(!CanDeferDmaBeforeBatch(true, true, true, false, 0x40000000ull, 0, 4096u, false, false,
                                  targets, span1_reads, false),
          "5e: batch_in_open_pass forces flush");
    Check(!CanDeferDmaBeforeBatch(true, true, false, true, 0x40000000ull, 0, 4096u, false, false,
                                  targets, span1_reads, false),
          "5e: scheduler_is_rendering forces flush");

    // 5f. Feature flag off (BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA=0) MUST flush!
    Check(!CanDeferDmaBeforeBatch(false, true, false, false, 0x40000000ull, 0, 4096u, false, false,
                                  targets, span1_reads, false),
          "5f: defer_enabled=false forces flush");
}

void TestExecOptContracts() {
    const std::array<DmaAddressRange, 1> targets{{{0x10000000ull, 0x10200000ull}}};
    const std::array<DmaAddressRange, 1> reads{{{0x30000000ull, 0x30010000ull}}};
    // CPU-only DMA passes open-pass flags as false to CanDeferDmaBeforeBatch, while still
    // rejecting any overlap with active targets or read ranges.
    Check(CanDeferDmaBeforeBatch(true, true, false, false, 0x40000000ull, 0x41000000ull, 4096u,
                                 false, false, targets, reads, false),
          "6a: non-conflicting CPU-only DMA defers without flushing");
    Check(!CanDeferDmaBeforeBatch(true, true, false, false, 0x10100000ull, 0x41000000ull, 4096u,
                                  false, false, targets, reads, false),
          "6b: CPU-only DMA overlapping target still flushes");
}

void TestProxyGtGuestPassScale() {
    // 7a. NativeAA / TAA on 2560x1080 with 1920x1080 guest targets:
    //     proxy (2560x1080) > guest (1920x1080). With true guest dimensions published
    //     (scene_guest_width=1920, scene_guest_height=1080), TargetMatchesSceneDimensions
    //     accepts the 1920x1080 render target and preserves the proxy scene_size + scale.
    {
        PassScaleInput in{};
        in.cb0_addr = 0x20000000ull;
        in.target_width = 1920;
        in.target_height = 1080;
        in.env_scene_size = PackSize(2560, 1080);
        in.env_target_scale = {2560.0f / 1920.0f, 1.0f};
        in.scene_guest_width = 1920;
        in.scene_guest_height = 1080;

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(out.scene_size == PackSize(2560, 1080),
              "7a: 1920x1080 guest with 2560x1080 proxy keeps proxy scene_size");
        Check(Near(out.scale[0], 2560.0f / 1920.0f) && Near(out.scale[1], 1.0f),
              "7a: 1920x1080 guest with 2560x1080 proxy keeps target_scale");

        // Legacy bug: when proxy size (2560x1080) leaked into scene_guest_width/height,
        // 1920 < 2560 caused TargetMatchesSceneDimensions to reject 100% of scene spans.
        PassScaleInput legacy = in;
        legacy.scene_guest_width = 2560;
        legacy.scene_guest_height = 1080;
        const PassScaleOutput legacy_out = ResolveEffectivePassScale(legacy);
        Check(legacy_out.scene_size == 0u && Near(legacy_out.scale[0], 1.0f),
              "7a: legacy proxy-as-guest rejects 1920x1080 scene target");
    }

    // 7b. Half-res / 1280x544 guest targets with 2560x1080 proxy (e.g. preset change):
    {
        PassScaleInput in{};
        in.cb0_addr = 0x20000000ull;
        in.target_width = 1280;
        in.target_height = 544;
        in.env_scene_size = PackSize(2560, 1080);
        in.env_target_scale = {2.0f, 1080.0f / 544.0f};
        in.scene_guest_width = 1280;
        in.scene_guest_height = 544;

        const PassScaleOutput out = ResolveEffectivePassScale(in);
        Check(out.scene_size == PackSize(2560, 1080),
              "7b: 1280x544 guest with 2560x1080 proxy keeps proxy scene_size");
        Check(Near(out.scale[0], 2.0f) && Near(out.scale[1], 1080.0f / 544.0f),
              "7b: 1280x544 guest with 2560x1080 proxy keeps target_scale");
    }
}

} // namespace

int main() {
    TestEffectivePassScale();
    TestDualClipSpaceDirectory();
    TestStaticsRelaxation();
    TestSpanOcclusionWithoutRangeSkip();
    TestDeferPrepassDmaSafety();
    TestExecOptContracts();
    TestProxyGtGuestPassScale();
    std::printf("PASS: test_inline_and_span_batch (all 7 suites)\n");
    return 0;
}
