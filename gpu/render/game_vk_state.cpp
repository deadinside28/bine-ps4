// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_state.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <utility>

#include "gcn/regs_targets.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_directory.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_rendering_formats.h"
#include "shader/frontend/fetch_shader.h"
#include "vulkan/instance.h"

namespace Vulkan::GameVkDirect {
namespace {

constexpr u64 kMix = 0x9E3779B97F4A7C15ull;
std::atomic<bool> g_tmask_in_pass_supported{false};
std::atomic<int> g_dynamic_topology_override{-1};
std::atomic<int> g_depth_mask_override{-1};

[[nodiscard]] u32 BoundColorTargetCountForMotion(const Gcn::Regs& regs) noexcept {
    if (regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable) {
        return 0u;
    }
    u32 count = 0u;
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb) != 0u) {
            ++count;
        }
    }
    return count;
}

DynamicDeviceCaps g_dynamic_caps{};

inline u64 Mix(u64 hash, u64 value) noexcept {
    hash ^= value + kMix + (hash << 6) + (hash >> 2);
    hash *= 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 32;
    return hash;
}

/// CB_COLOR*_INFO.format occupies bits 2..6 (after the two endian bits): ColorBuffer's
/// `operator bool` requires both an address and a non-zero format.
constexpr u32 kColorInfoFormatShift = 2;
constexpr u32 kColorInfoFormatMask = 0x1F;

u32 SnapshotWord(const PipelineRegSnapshot& snap, u32 word) noexcept {
    const s32 slot = SnapshotSlotForWord(word);
    return slot >= 0 ? snap.words[std::size_t(slot)] : 0;
}


/// The register word a field lives in. The generator only gives bitfield structs, so the whole
/// word (what a pipeline key compares) comes from the raw file, not from a `.raw` member.
template <typename T>
u32 RegWord(const Gcn::Regs& regs, const T& field) noexcept {
    return u32((reinterpret_cast<const u8*>(&field) -
                reinterpret_cast<const u8*>(regs.reg_array.data())) /
               sizeof(u32));
}

inline u64 HashColorFormat(u64 hash, const Gcn::ColorBuffer& cb, bool bound) noexcept {
    if (!bound) {
        return Mix(hash, 0);
    }
    hash = Mix(hash, u64(cb.GetDataFmt()));
    hash = Mix(hash, u64(cb.GetNumberFmt()));
    hash = Mix(hash, u64(cb.GetNumberConversion()));
    hash = Mix(hash, std::bit_cast<u32>(cb.Swizzle()));
    hash = Mix(hash, cb.info.blend_bypass ? 1u : 0u);
    return hash;
}

u64 HashStatics(const Gcn::Regs& regs, u32 prim_topology, bool formats,
                bool mask_statics, bool statics_ext, bool exec_hash_ext) noexcept {
    u64 hash = Mix(kMix, 0x47414D45564B4449ull); // "GAMEVKDI"
    hash = Mix(hash, regs.stage_enable.raw);
    hash = Mix(hash, u64(regs.vs_program.Address<u64>()));
    hash = Mix(hash, u64(regs.ps_program.Address<u64>()));
    const bool has_aux_stages = regs.stage_enable.hs_en || regs.stage_enable.gs_en ||
                                regs.stage_enable.es_en || regs.stage_enable.ls_en;
    const u32 eff_prim = u32(CanonicalPipelinePrimType(
        Gcn::PrimitiveType(prim_topology), DynamicTopologyEnabled(), has_aux_stages));
    hash = Mix(hash, eff_prim);
    hash = Mix(hash, u64(regs.polygon_control.PolyMode()));
    hash = Mix(hash, u64(regs.polygon_control.provoking_vtx_last));
    if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_negative_one_to_one)) {
        hash = Mix(hash, u64(regs.clipper_control.clip_space));
    }
    if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_enable)) {
        hash = Mix(hash, regs.clipper_control.ZclipEnable() ? 1u : 0u);
    }
    if (!(statics_ext && g_dynamic_caps.dynamic_depth_clamp_enable)) {
        hash = Mix(hash, regs.depth_render_override.disable_viewport_clamp ? 1u : 0u);
    }
    const bool no_color_exports =
        statics_ext &&
        (regs.ps_program.Address<u64>() == 0 || regs.color_shader_mask.raw == 0);
    hash = Mix(hash, u64(regs.color_control.rop3));
    if (!statics_ext) {
        hash = Mix(hash, regs.color_control.degamma_enable ? 1u : 0u);
    }
    if (!no_color_exports) {
        hash = Mix(hash,
                   regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable ? 0u : 1u);
    }
    hash = Mix(hash,
               ((mask_statics || statics_ext) && !regs.stage_enable.hs_en)
                   ? 0ull
                   : u64(regs.ls_hs_config.hs_input_control_points));
    for (u32 i = 0; !no_color_exports && i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        hash = Mix(hash, regs.reg_array[RegWord(regs, regs.blend_control[i])]);
    }
    // The v2 stage modules are keyed by more than the fixed-function fields above (the fragment
    // inputs, the vertex exports and clip planes, the instance step rates). A directory entry
    // published for one module must not serve a draw whose live path selects another.
    hash = Mix(hash, HashModuleInputs(regs, mask_statics, statics_ext));
    if (!formats) {
        return hash;
    }
    const bool color_disabled =
        no_color_exports ||
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const bool keep_tmask_zero_hash = TmaskInPassActive();
    if (!no_color_exports && !(exec_hash_ext && statics_ext && color_disabled)) {
        if (keep_tmask_zero_hash) {
            // Under dynamic colorWriteMaskEXT + TMASK_IN_PASS, CB_TARGET_MASK only affects
            // PipelineStore::MotionPossibleFromRegs (`num_bound >= 5`), never the compiled VkPipeline.
            hash = Mix(hash, BoundColorTargetCountForMotion(regs) >= 5u ? 1ull : 0ull);
        } else {
            hash = Mix(hash, regs.color_target_mask.raw);
        }
    }
    if (!(statics_ext && regs.ps_program.Address<u64>() == 0)) {
        hash = Mix(hash, regs.color_shader_mask.raw);
    }
    if (!no_color_exports) {
        hash = Mix(hash, regs.color_export_format.raw);
    }
    if (!(statics_ext && regs.ps_program.Address<u64>() == 0)) {
        hash = Mix(hash, regs.reg_array[0xA1C4]); // SPI_SHADER_Z_FORMAT
    }
    hash = Mix(hash, regs.reg_array[0xA203]); // DB_SHADER_CONTROL
    const bool keep_tmask_zero = TmaskInPassActive();
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const bool bound = !color_disabled && regs.color_buffers[i] &&
                           (keep_tmask_zero || regs.color_target_mask.GetMask(i) != 0);
        hash = HashColorFormat(hash, regs.color_buffers[i], bound);
    }
    const Gcn::DepthBuffer& db = regs.depth_buffer;
    const u32 z_mask = statics_ext ? 0xFu : ~0u;
    const u32 s_mask = statics_ext ? 0xFu : ~0u;
    hash = Mix(hash, db.DepthValid() ? u64(regs.reg_array[RegWord(regs, db.z_info)] & z_mask)
                                     : 0ull);
    hash = Mix(hash, db.StencilValid()
                         ? u64(regs.reg_array[RegWord(regs, db.stencil_info)] & s_mask)
                         : 0ull);
    hash = Mix(hash, db.DepthValid() || db.StencilValid() ? u64(db.NumSamples()) : 1ull);
    if (!statics_ext) {
        hash = Mix(hash, u64(regs.color_control.mode));
    }
    return hash;
}

/// The viewport range of one PA_CL_VPORT (raster_state.cpp's DepthRange).
std::pair<float, float> DepthRange(const Gcn::Regs& regs, const Gcn::ViewportBounds& vp,
                                   bool unrestricted) {
    const auto& ctl = regs.viewport_control;
    const float zoffset = ctl.zoffset_enable ? vp.zoffset : 0.f;
    const float zscale = ctl.zscale_enable ? vp.zscale : 1.f;
    float min_depth = regs.clipper_control.clip_space == Gcn::ClipSpace::MinusWToW
                          ? zoffset - zscale
                          : zoffset;
    float max_depth = zoffset + zscale;
    if (!unrestricted) {
        min_depth = std::max(min_depth, 0.f);
        max_depth = std::min(max_depth, 1.f);
    }
    return {min_depth, max_depth};
}

Gcn::Scissor CombinedScissor(const Gcn::Regs& regs) {
    const bool offset = !regs.window_scissor.window_offset_disable;
    const s16 offset_x = offset ? regs.window_offset.window_x_offset : 0;
    const s16 offset_y = offset ? regs.window_offset.window_y_offset : 0;
    const auto top_left = [](s16 screen, s16 window, s16 generic, s16 window_offset) {
        return std::max({screen, s16(window + window_offset), s16(generic + window_offset)});
    };
    const auto bottom_right = [](s16 screen, s16 window, s16 generic, s16 window_offset) {
        return std::min({screen, s16(window + window_offset), s16(generic + window_offset)});
    };
    Gcn::Scissor scissor{};
    scissor.top_left_x = top_left(regs.screen_scissor.top_left_x,
                                  s16(regs.window_scissor.top_left_x),
                                  s16(regs.generic_scissor.top_left_x), offset_x);
    scissor.top_left_y = top_left(regs.screen_scissor.top_left_y,
                                  s16(regs.window_scissor.top_left_y),
                                  s16(regs.generic_scissor.top_left_y), offset_y);
    scissor.bottom_right_x =
        bottom_right(regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
                     regs.generic_scissor.bottom_right_x, offset_x);
    scissor.bottom_right_y =
        bottom_right(regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
                     regs.generic_scissor.bottom_right_y, offset_y);
    return scissor;
}

bool IsListTopology(Gcn::PrimitiveType type) {
    switch (GcnToVk::PrimitiveType(type)) {
    case vk::PrimitiveTopology::ePointList:
    case vk::PrimitiveTopology::eLineList:
    case vk::PrimitiveTopology::eTriangleList:
    case vk::PrimitiveTopology::eLineListWithAdjacency:
    case vk::PrimitiveTopology::eTriangleListWithAdjacency:
        return true;
    default:
        return false;
    }
}

bool IsPatchListTopology(Gcn::PrimitiveType type) {
    return type == Gcn::PrimitiveType::PatchPrimitive || type == Gcn::PrimitiveType::QuadList ||
           type == Gcn::PrimitiveType::RectList;
}

bool UsesOpValue(Gcn::StencilFunc fail, Gcn::StencilFunc zpass, Gcn::StencilFunc zfail) {
    return fail == Gcn::StencilFunc::ReplaceOp || zpass == Gcn::StencilFunc::ReplaceOp ||
           zfail == Gcn::StencilFunc::ReplaceOp;
}

/// The test reference of a face (raster_state.cpp's heuristic: only a real conflict uses the
/// op value for the test).
u32 StencilReference(bool op, Gcn::CompareFunc func, const Gcn::StencilRefMask& ref) {
    const u32 test = ref.stencil_test_val, value = ref.stencil_op_val;
    if (!op || func == Gcn::CompareFunc::Always || func == Gcn::CompareFunc::Never ||
        test == value) {
        return op ? value : test;
    }
    const u32 compare = ref.stencil_mask, write = ref.stencil_write_mask;
    if (((test ^ value) & compare & write) == 0) {
        return (test & compare) | (value & write & ~compare);
    }
    return value;
}

} // namespace

namespace {

struct MergedSnapshotSpan {
    u32 reg_offset;
    u32 slot_offset;
    u32 word_count;
};

consteval std::size_t CountMergedSnapshotSpans() noexcept {
    std::size_t count = 0;
    u32 prev_compact = ~0u;
    for (const SnapshotRange& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            const u32 ci = Gcn::CompactRegIndex(w);
            if (count == 0 || ci != prev_compact + 1u) {
                ++count;
            }
            prev_compact = ci;
        }
    }
    return count;
}

inline constexpr std::size_t kMergedSnapshotSpanCount = CountMergedSnapshotSpans();

consteval std::array<MergedSnapshotSpan, kMergedSnapshotSpanCount>
BuildMergedSnapshotSpans() noexcept {
    std::array<MergedSnapshotSpan, kMergedSnapshotSpanCount> out{};
    std::size_t idx = 0;
    u32 slot = 0;
    for (const SnapshotRange& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            const u32 ci = Gcn::CompactRegIndex(w);
            if (idx > 0 && out[idx - 1].reg_offset + out[idx - 1].word_count == ci) {
                ++out[idx - 1].word_count;
            } else {
                out[idx++] = MergedSnapshotSpan{ci, slot, 1u};
            }
            ++slot;
        }
    }
    return out;
}

inline constexpr auto kMergedSnapshotSpans = BuildMergedSnapshotSpans();

[[nodiscard]] inline bool SnapshotSpanFastEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_SPAN_FAST");
    return on;
}

} // namespace

void CaptureRegSnapshot(const Gcn::Regs& regs, PipelineRegSnapshot& out) noexcept {
    if (SnapshotSpanFastEnabled()) {
        const u32* const __restrict src = regs.reg_array.data();
        u32* const __restrict dst = out.words.data();
        [&]<std::size_t... Is>(std::index_sequence<Is...>) noexcept {
            (std::memcpy(dst + kMergedSnapshotSpans[Is].slot_offset,
                         src + kMergedSnapshotSpans[Is].reg_offset,
                         kMergedSnapshotSpans[Is].word_count * sizeof(u32)),
             ...);
        }(std::make_index_sequence<kMergedSnapshotSpanCount>{});
        return;
    }
    u32 slot = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            out.words[slot++] = regs.reg_array[word];
        }
    }
}

void ApplyRegSnapshot(const PipelineRegSnapshot& snap, Gcn::Regs& dst) noexcept {
    if (SnapshotSpanFastEnabled()) {
        const u32* const __restrict src = snap.words.data();
        u32* const __restrict out = dst.reg_array.data();
        [&]<std::size_t... Is>(std::index_sequence<Is...>) noexcept {
            (std::memcpy(out + kMergedSnapshotSpans[Is].reg_offset,
                         src + kMergedSnapshotSpans[Is].slot_offset,
                         kMergedSnapshotSpans[Is].word_count * sizeof(u32)),
             ...);
        }(std::make_index_sequence<kMergedSnapshotSpanCount>{});
        return;
    }
    u32 slot = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            dst.reg_array[word] = snap.words[slot++];
        }
    }
}

namespace {

template <bool IsCompact>
bool SnapshotMatchesWrittenStaticsImpl(const PipelineRegSnapshot& snap, const Gcn::Regs& shadow,
                                       std::span<const u64> written, u32 written_words,
                                       bool mask_statics, bool statics_ext,
                                       StaticsMismatchKind* out_mismatch) noexcept {
    const bool eff_mask = mask_statics || statics_ext;
    if (out_mismatch != nullptr) {
        *out_mismatch = StaticsMismatchKind::None;
    }
    if (written.empty()) {
        return true;
    }
    const auto fail = [out_mismatch](StaticsMismatchKind kind) noexcept {
        if (out_mismatch != nullptr) {
            *out_mismatch = kind;
        }
        return false;
    };
    const auto writes = [&](u32 word) noexcept -> bool {
        if (word >= written_words) {
            return false;
        }
        if constexpr (IsCompact) {
            const u32 ci = Gcn::CompactRegIndex(word);
            const u32 page = ci >> 6;
            return page < written.size() && (written[page] & (u64{1} << (ci & 63u))) != 0ull;
        } else {
            const u32 page = word >> 6;
            return page < written.size() && (written[page] & (u64{1} << (word & 63u))) != 0ull;
        }
    };
    const auto subpage_word = [&](u32 aligned_base) noexcept -> u64 {
        if constexpr (IsCompact) {
            const u32 page = Gcn::CompactRegIndex(aligned_base) >> 6;
            return page < written.size() ? written[page] : 0ull;
        } else {
            const u32 page = aligned_base >> 6;
            return page < written.size() ? written[page] : 0ull;
        }
    };
    const auto same = [&](u32 word) noexcept {
        return !writes(word) || shadow.reg_array[word] == SnapshotWord(snap, word);
    };
    const bool hotpath_opt = GameVkHotpathOptEnabled();
    static const bool fast_eq = !bb_env_off("BB_SNAPSHOT_MATCH_FAST");
    if (!same(0xA2D5)) { // VGT_SHADER_STAGES_EN
        return fail(StaticsMismatchKind::VgtShaderStages);
    }
    if (writes(0xC242) && (!fast_eq || shadow.reg_array[0xC242] != SnapshotWord(snap, 0xC242))) { // VGT_PRIMITIVE_TYPE
        const u32 snap_stages_w = SnapshotWord(snap, 0xA2D5);
        Gcn::ShaderStageEnable snap_st{};
        std::memcpy(&snap_st, &snap_stages_w, sizeof(snap_stages_w));
        const bool aux_st = snap_st.hs_en || snap_st.gs_en || snap_st.es_en || snap_st.ls_en;
        const bool dyn_topo = DynamicTopologyEnabled();
        if (CanonicalPipelinePrimType(Gcn::PrimitiveType(shadow.reg_array[0xC242]), dyn_topo,
                                      aux_st) !=
            CanonicalPipelinePrimType(Gcn::PrimitiveType(SnapshotWord(snap, 0xC242)), dyn_topo,
                                      aux_st)) {
            return fail(StaticsMismatchKind::VgtPrimitiveType);
        }
    }
    if (writes(0xA205) && (!fast_eq || shadow.reg_array[0xA205] != SnapshotWord(snap, 0xA205))) { // PA_SU_SC_MODE_CNTL
        const u32 snap_poly_word = SnapshotWord(snap, 0xA205);
        Gcn::PolygonControl snap_poly{};
        std::memcpy(&snap_poly, &snap_poly_word, sizeof(snap_poly_word));
        if (snap_poly.PolyMode() != shadow.polygon_control.PolyMode() ||
            snap_poly.provoking_vtx_last != shadow.polygon_control.provoking_vtx_last) {
            return fail(StaticsMismatchKind::PolygonStatic);
        }
        if (!eff_mask && shadow.reg_array[0xA205] != snap_poly_word) {
            return fail(StaticsMismatchKind::PolygonDynamic);
        }
    }
    if (writes(0xA204) && (!fast_eq || shadow.reg_array[0xA204] != SnapshotWord(snap, 0xA204))) { // PA_CL_CLIP_CNTL
        const u32 clip_word = SnapshotWord(snap, 0xA204);
        Gcn::ClipperControl snap_clip{};
        std::memcpy(&snap_clip, &clip_word, sizeof(clip_word));
        const bool dyn_clip_space =
            statics_ext && g_dynamic_caps.dynamic_depth_clip_negative_one_to_one;
        const bool dyn_depth_clip = statics_ext && g_dynamic_caps.dynamic_depth_clip_enable;
        if (snap_clip.user_clip_plane_enable != shadow.clipper_control.user_clip_plane_enable ||
            (!dyn_clip_space && snap_clip.clip_space != shadow.clipper_control.clip_space) ||
            (!dyn_depth_clip && snap_clip.ZclipEnable() != shadow.clipper_control.ZclipEnable())) {
            return fail(StaticsMismatchKind::ClipperStatic);
        }
        if (!eff_mask && shadow.reg_array[0xA204] != clip_word) {
            return fail(StaticsMismatchKind::ClipperDynamic);
        }
    }
    if (!same(0xA203)) { // DB_SHADER_CONTROL
        return fail(StaticsMismatchKind::DbShaderControl);
    }
    if (writes(0xA003) && (!fast_eq || shadow.reg_array[0xA003] != SnapshotWord(snap, 0xA003))) { // DB_RENDER_OVERRIDE
        const u32 snap_ovr_word = SnapshotWord(snap, 0xA003);
        Gcn::DepthRenderOverride snap_ovr{};
        std::memcpy(&snap_ovr, &snap_ovr_word, sizeof(snap_ovr_word));
        const bool dyn_depth_clamp = statics_ext && g_dynamic_caps.dynamic_depth_clamp_enable;
        if (!dyn_depth_clamp &&
            snap_ovr.disable_viewport_clamp !=
                shadow.depth_render_override.disable_viewport_clamp) {
            return fail(StaticsMismatchKind::DbRenderOverrideStatic);
        }
        if (!eff_mask && shadow.reg_array[0xA003] != snap_ovr_word) {
            return fail(StaticsMismatchKind::DbRenderOverrideOther);
        }
    }
    const u32 snap_color_control = SnapshotWord(snap, 0xA202);
    const bool no_color_exports =
        statics_ext &&
        (shadow.ps_program.Address<u64>() == 0 || SnapshotWord(snap, 0xA08F) == 0);
    if (writes(0xA202) && (!fast_eq || shadow.reg_array[0xA202] != snap_color_control)) { // CB_COLOR_CONTROL
        Gcn::ColorControl snap_cc{};
        std::memcpy(&snap_cc, &snap_color_control, sizeof(snap_color_control));
        if (statics_ext) {
            const bool snap_dis = snap_cc.mode == Gcn::ColorControl::OperationMode::Disable;
            const bool shadow_dis =
                shadow.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
            if (snap_cc.rop3 != shadow.color_control.rop3 ||
                (!no_color_exports && snap_dis != shadow_dis)) {
                return fail(StaticsMismatchKind::ColorControlStatic);
            }
        } else {
            if (snap_cc.rop3 != shadow.color_control.rop3 ||
                snap_cc.degamma_enable != shadow.color_control.degamma_enable ||
                snap_cc.mode != shadow.color_control.mode) {
                return fail(StaticsMismatchKind::ColorControlStatic);
            }
            if (!mask_statics && shadow.reg_array[0xA202] != snap_color_control) {
                return fail(StaticsMismatchKind::ColorControlOther);
            }
        }
    }
    if (writes(0xA2D6) && (!fast_eq || shadow.reg_array[0xA2D6] != SnapshotWord(snap, 0xA2D6))) { // VGT_LS_HS_CONFIG
        const u32 snap_stages_word = SnapshotWord(snap, 0xA2D5);
        Gcn::ShaderStageEnable snap_stages{};
        std::memcpy(&snap_stages, &snap_stages_word, sizeof(snap_stages_word));
        if (!eff_mask) {
            if (!same(0xA2D6)) {
                return fail(StaticsMismatchKind::LsHsConfig);
            }
        } else if (snap_stages.hs_en) {
            // When HS is active, num_patches + hs_input_cp + hs_output_cp (bits 0..19) are
            // pipeline/module content; bits 20..31 are reserved padding. When !hs_en, VGT_LS_HS_CONFIG
            // is not read by any shader or Vulkan state.
            constexpr u32 kLsHsUsedMask = 0xFFFFFu;
            const u32 snap_ls_hs = SnapshotWord(snap, 0xA2D6);
            if ((shadow.reg_array[0xA2D6] & kLsHsUsedMask) != (snap_ls_hs & kLsHsUsedMask)) {
                return fail(StaticsMismatchKind::LsHsConfig);
            }
        }
    }
    const bool no_ps = statics_ext && shadow.ps_program.Address<u64>() == 0;
    const bool keep_tmask_zero = TmaskInPassActive();
    if (!no_color_exports && !same(0xA08E)) { // CB_TARGET_MASK
        if (!keep_tmask_zero) {
            return fail(StaticsMismatchKind::TargetMask);
        }
        // With dynamic colorWriteMaskEXT + TMASK_IN_PASS, CB_TARGET_MASK is emitted per draw via
        // vkCmdSetColorWriteMaskEXT; only the 5-target G-buffer motion threshold can select a
        // different pipeline variant.
        const u32 snap_tmask_raw = SnapshotWord(snap, 0xA08E);
        const bool snap_cc_dis = ((snap_color_control >> 4) & 0x7u) == 0u;
        const bool shad_cc_dis =
            shadow.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
        u32 snap_cnt = 0u;
        u32 shad_cnt = 0u;
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            const u32 base = 0xA318 + i * 15;
            const u32 sb = SnapshotWord(snap, base);
            const u32 si = SnapshotWord(snap, base + 4);
            const bool sb_valid =
                sb != 0u && ((si >> kColorInfoFormatShift) & kColorInfoFormatMask) != 0u;
            const bool sh_valid = writes(base) || writes(base + 4)
                                      ? static_cast<bool>(shadow.color_buffers[i])
                                      : sb_valid;
            if (!snap_cc_dis && sb_valid && ((snap_tmask_raw >> (i * 4)) & 0xFu) != 0u) {
                ++snap_cnt;
            }
            if (!shad_cc_dis && sh_valid && shadow.color_target_mask.GetMask(i) != 0u) {
                ++shad_cnt;
            }
        }
        if ((snap_cnt >= 5u) != (shad_cnt >= 5u)) {
            return fail(StaticsMismatchKind::TargetMask);
        }
    }
    if (!no_ps && !same(0xA08F)) { // CB_SHADER_MASK
        return fail(StaticsMismatchKind::ShaderMask);
    }
    if (!no_ps && !same(0xA1C4)) { // SPI_SHADER_Z_FORMAT
        return fail(StaticsMismatchKind::SpiZFormat);
    }
    if (!no_color_exports && !same(0xA1C5)) { // SPI_SHADER_COL_FORMAT
        return fail(StaticsMismatchKind::SpiColFormat);
    }
    // The v2 module state (HashModuleInputs): a written word that names another module than the
    // snapshot's excludes this candidate. Two publications of one (vs, ps, statics, fetch) key
    // with different SPI inputs are different pipelines and have different exact keys.
    if (!same(0xA207)) { // PA_CL_VS_OUT_CNTL
        return fail(StaticsMismatchKind::VsOutCntl);
    }
    if (!same(0xA1C3) || // SPI_SHADER_POS_FORMAT
        (!no_ps && (!same(0xA1B3) || !same(0xA1B4) || !same(0xA1B6) || !same(0xA1B8)))) {
        return fail(StaticsMismatchKind::SpiPsInputs);
    }
    if (!same(0xA2A8) || !same(0xA2A9)) { // VGT_INSTANCE_STEP_RATE_0/1
        return fail(StaticsMismatchKind::InstanceStepRate);
    }
    // SPI_PS_INPUT_CNTL_<i> names the module's inputs below SPI_PS_IN_CONTROL's count; the slots
    // above it are not module content and must not split an entry.
    if (!no_ps) {
        const u32 snap_num_interp = SnapshotWord(snap, 0xA1B6) & 0x3F;
        if (!hotpath_opt || snap_num_interp > 32u ||
            (snap_num_interp > 0u &&
             (subpage_word(0xA180u) &
              (((snap_num_interp == 32u ? 0xFFFFFFFFull : ((u64{1} << snap_num_interp) - 1ull))
                << 17))) != 0ull)) {
            for (u32 slot = 0; slot < snap_num_interp; ++slot) {
                if (!same(0xA191 + slot)) { // SPI_PS_INPUT_CNTL_<slot>
                    return fail(StaticsMismatchKind::SpiPsInputs);
                }
            }
        }
    }
    // The clip planes and the sample count are module content only when the module reads them:
    // a written plane of a draw without an enabled plane (or AA_CONFIG without sample coverage)
    // must not split an entry.
    const u32 clip_word_ucp = SnapshotWord(snap, 0xA204);
    Gcn::ClipperControl snap_clip_ucp{};
    std::memcpy(&snap_clip_ucp, &clip_word_ucp, sizeof(clip_word_ucp));
    if (!Gcn::DynamicUserClipPlanes() && snap_clip_ucp.user_clip_plane_enable != 0) {
        for (u32 word = 0xA16F; word < 0xA187; ++word) { // PA_CL_UCP_0_X..PA_CL_UCP_5_W
            if (!same(word)) {
                return fail(StaticsMismatchKind::ClipUserPlanes);
            }
        }
    }
    if (!no_ps) {
        Gcn::PsInput snap_ena{};
        Gcn::PsInput snap_addr{};
        const u32 ena_word = SnapshotWord(snap, 0xA1B3); // SPI_PS_INPUT_ENA
        const u32 addr_word = SnapshotWord(snap, 0xA1B4); // SPI_PS_INPUT_ADDR
        std::memcpy(&snap_ena, &ena_word, sizeof(ena_word));
        std::memcpy(&snap_addr, &addr_word, sizeof(addr_word));
        if (snap_ena.sample_coverage_ena && snap_addr.sample_coverage_ena && !same(0xA2F8)) {
            return fail(StaticsMismatchKind::AaConfig); // PA_SC_AA_CONFIG
        }
    }
    if (!no_color_exports &&
        (!hotpath_opt || (subpage_word(0xA1C0u) & (0xFFull << 32)) != 0ull)) {
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            if (!same(0xA1E0 + i)) { // CB_BLEND<i>_CONTROL
                return fail(StaticsMismatchKind::BlendControl);
            }
        }
    }
    if (!no_color_exports) {
        const bool snap_color_disabled = ((snap_color_control >> 4) & 0x7) == 0; // Disable
        const u32 snap_target_mask = SnapshotWord(snap, 0xA08E);
        const u32 eff_target_mask = writes(0xA08E) ? shadow.reg_array[0xA08E] : snap_target_mask;
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            const u32 base = 0xA318 + i * 15; // one CB_COLOR<i> block
            const bool w_base = writes(base);
            const bool w_info = writes(base + 4);
            const bool w_attr = writes(base + 5);
            if (hotpath_opt && !w_base && !w_info && !w_attr) {
                continue;
            }
            const u32 snap_base = SnapshotWord(snap, base);
            const u32 snap_info_word = SnapshotWord(snap, base + 4);
            const bool snap_bound =
                snap_base != 0 &&
                ((snap_info_word >> kColorInfoFormatShift) & kColorInfoFormatMask) != 0;
            const bool snap_target_enabled =
                !snap_color_disabled &&
                (keep_tmask_zero || ((snap_target_mask >> (i * 4)) & 0xF) != 0);
            const u32 eff_base = w_base ? shadow.color_buffers[i].base_address : snap_base;
            if (w_info) { // info: format, number type, swizzle, blend bypass
                const auto shadow_info = shadow.color_buffers[i].info;
                Gcn::ColorBuffer::Color0Info snap_info{};
                snap_info.raw = snap_info_word;
                if (!snap_target_enabled || (eff_base == 0 && snap_base == 0)) {
                    if (!eff_mask && shadow_info.raw != snap_info.raw) {
                        return fail(StaticsMismatchKind::ColorInfoUnbound);
                    }
                } else {
                    if (shadow_info.format != snap_info.format ||
                        shadow_info.number_type != snap_info.number_type ||
                        shadow_info.comp_swap != snap_info.comp_swap ||
                        shadow_info.blend_bypass != snap_info.blend_bypass) {
                        return fail(StaticsMismatchKind::ColorInfoBoundFormat);
                    }
                    if (!eff_mask && shadow_info.raw != snap_info.raw) {
                        return fail(StaticsMismatchKind::ColorInfoBoundDynamic);
                    }
                }
            }
            if (w_attr && snap_bound && static_cast<bool>(shadow.color_buffers[i])) {
                const u32 mask = statics_ext ? 0x0001F000u : ~0u;
                const u32 diff = shadow.reg_array[base + 5] ^ SnapshotWord(snap, base + 5);
                if ((diff & mask) != 0) {
                    return fail(StaticsMismatchKind::ColorAttrib);
                }
            }
            // When the live draw masks slot i off (eff_target_mask == 0 or CB_SHADER_MASK slot i == 0),
            // VK_EXT_dynamic_rendering_unused_attachments allows running a pipeline whose snapshot had
            // slot i bound, and when the snapshot had slot i unbound and CB_SHADER_MASK disables it
            // live, neither binds slot i.
            if (w_base && snap_target_enabled) {
                const bool eff_tmask_zero = ((eff_target_mask >> (i * 4)) & 0xFu) == 0;
                const bool eff_smask_zero =
                    CbSmaskBaseMatchEnabled() &&
                    ((shadow.color_shader_mask.raw >> (i * 4)) & 0xFu) == 0;
                const bool shadow_nonnull = shadow.color_buffers[i].base_address != 0;
                const bool snap_nonnull = snap_base != 0;
                if (shadow_nonnull != snap_nonnull &&
                    !(UnusedDepthMatchEnabled() && g_dynamic_caps.unused_attachments &&
                      (eff_tmask_zero || eff_smask_zero) && !shadow_nonnull) &&
                    !(eff_smask_zero && !snap_nonnull)) {
                    return fail(StaticsMismatchKind::ColorBaseBound);
                }
            }
        }
    }
    if (!hotpath_opt || (subpage_word(0xA000u) & (0xFull << 16)) != 0ull) {
        const u32 snap_z_info = SnapshotWord(snap, 0xA010);
        const u32 snap_s_info = SnapshotWord(snap, 0xA011);
        const u32 snap_z_base = SnapshotWord(snap, 0xA012);
        const u32 snap_s_base = SnapshotWord(snap, 0xA013);
        const u32 eff_z_base = writes(0xA012) ? shadow.depth_buffer.z_read_base : snap_z_base;
        const u32 eff_s_base = writes(0xA013) ? shadow.depth_buffer.stencil_read_base : snap_s_base;
        const bool snap_z_on = (snap_z_info & 0x3u) != 0 && snap_z_base != 0;
        const bool eff_z_on = (shadow.reg_array[0xA010] & 0x3u) != 0 && eff_z_base != 0;
        const bool snap_s_on = (snap_s_info & 0x1u) != 0 && snap_s_base != 0;
        const bool eff_s_on = (shadow.reg_array[0xA011] & 0x1u) != 0 && eff_s_base != 0;
        const u32 eff_depth_ctl =
            writes(0xA200) ? shadow.reg_array[0xA200] : SnapshotWord(snap, 0xA200);
        const bool eff_stencil_en = eff_s_on && ((eff_depth_ctl & 0x1u) != 0);
        const bool eff_depth_en = eff_z_on && ((eff_depth_ctl & 0x2u) != 0);
        const bool eff_bounds_en = (eff_z_on || eff_s_on) && ((eff_depth_ctl & 0x8u) != 0);
        const bool unused_depth_ok = UnusedDepthMatchEnabled() && g_dynamic_caps.unused_attachments &&
                                     ((snap_z_on && !eff_z_on && !eff_s_on) ||
                                      (!snap_z_on && !snap_s_on && eff_z_on)) &&
                                     !eff_depth_en && !eff_stencil_en && !eff_bounds_en;
        if (writes(0xA010)) { // DB_Z_INFO
            const u32 z_mask = statics_ext ? 0xFu : ~0u;
            if ((shadow.reg_array[0xA010] & z_mask) != (snap_z_info & z_mask)) {
                const bool samples_matter = (snap_s_on || eff_s_on) &&
                                            ((shadow.reg_array[0xA010] & 0xC) != (snap_z_info & 0xC));
                if (snap_z_on || eff_z_on || samples_matter) {
                    if (samples_matter || !unused_depth_ok) {
                        return fail(StaticsMismatchKind::DbZInfoActive);
                    }
                } else if (!eff_mask) {
                    return fail(StaticsMismatchKind::DbZInfoInactive);
                }
            }
        }
        if (writes(0xA011)) { // DB_STENCIL_INFO
            const u32 s_mask = statics_ext ? 0xFu : ~0u;
            if ((shadow.reg_array[0xA011] & s_mask) != (snap_s_info & s_mask)) {
                if (snap_s_on || eff_s_on) {
                    return fail(StaticsMismatchKind::DbStencilInfoActive);
                }
                if (!eff_mask) {
                    return fail(StaticsMismatchKind::DbStencilInfoInactive);
                }
            }
        }
        // DepthValid/StencilValid require a non-zero read base; the address is inherited state.
        if (writes(0xA012) && (shadow.depth_buffer.z_read_base != 0) != (snap_z_base != 0) &&
            !unused_depth_ok) {
            return fail(StaticsMismatchKind::DbZBaseBound);
        }
        if (writes(0xA013) && (shadow.depth_buffer.stencil_read_base != 0) != (snap_s_base != 0)) {
            return fail(StaticsMismatchKind::DbStencilBaseBound);
        }
    }
    return true;
}

} // namespace

const char* StaticsMismatchName(StaticsMismatchKind kind) noexcept {
    switch (kind) {
    case StaticsMismatchKind::None:
        return "none";
    case StaticsMismatchKind::VgtShaderStages:
        return "vgt_stages";
    case StaticsMismatchKind::VgtPrimitiveType:
        return "vgt_prim";
    case StaticsMismatchKind::PolygonStatic:
        return "poly_static";
    case StaticsMismatchKind::PolygonDynamic:
        return "poly_dyn";
    case StaticsMismatchKind::ClipperStatic:
        return "clip_static";
    case StaticsMismatchKind::ClipperDynamic:
        return "clip_dyn";
    case StaticsMismatchKind::DbShaderControl:
        return "db_shader_ctl";
    case StaticsMismatchKind::DbRenderOverrideStatic:
        return "db_ovr_static";
    case StaticsMismatchKind::DbRenderOverrideOther:
        return "db_ovr_other";
    case StaticsMismatchKind::ColorControlStatic:
        return "cb_ctl_static";
    case StaticsMismatchKind::ColorControlOther:
        return "cb_ctl_other";
    case StaticsMismatchKind::LsHsConfig:
        return "ls_hs";
    case StaticsMismatchKind::TargetMask:
        return "cb_tmask";
    case StaticsMismatchKind::ShaderMask:
        return "cb_smask";
    case StaticsMismatchKind::SpiZFormat:
        return "spi_z_fmt";
    case StaticsMismatchKind::SpiColFormat:
        return "spi_col_fmt";
    case StaticsMismatchKind::VsOutCntl:
        return "vs_out_cntl";
    case StaticsMismatchKind::SpiPsInputs:
        return "spi_ps_in";
    case StaticsMismatchKind::InstanceStepRate:
        return "step_rate";
    case StaticsMismatchKind::ClipUserPlanes:
        return "clip_ucp";
    case StaticsMismatchKind::AaConfig:
        return "aa_config";
    case StaticsMismatchKind::BlendControl:
        return "cb_blend";
    case StaticsMismatchKind::ColorInfoUnbound:
        return "cb_info_unbound";
    case StaticsMismatchKind::ColorInfoBoundDynamic:
        return "cb_info_dyn";
    case StaticsMismatchKind::ColorInfoBoundFormat:
        return "cb_info_fmt";
    case StaticsMismatchKind::ColorAttrib:
        return "cb_attrib";
    case StaticsMismatchKind::ColorBaseBound:
        return "cb_base_bound";
    case StaticsMismatchKind::DbZInfoInactive:
        return "db_z_inact";
    case StaticsMismatchKind::DbZInfoActive:
        return "db_z_act";
    case StaticsMismatchKind::DbStencilInfoInactive:
        return "db_s_inact";
    case StaticsMismatchKind::DbStencilInfoActive:
        return "db_s_act";
    case StaticsMismatchKind::DbZBaseBound:
        return "db_z_base";
    case StaticsMismatchKind::DbStencilBaseBound:
        return "db_s_base";
    case StaticsMismatchKind::Count:
        break;
    }
    return "unknown";
}

void SetDynamicDeviceCaps(const DynamicDeviceCaps& caps) noexcept {
    g_dynamic_caps = caps;
}

const DynamicDeviceCaps& GetDynamicDeviceCaps() noexcept {
    return g_dynamic_caps;
}

u8 SnapshotClipSpace(const PipelineRegSnapshot& snap) noexcept {
    return static_cast<u8>((SnapshotWord(snap, 0xA204) >> 19) & 1u);
}

bool SnapshotMatchesWrittenStatics(const PipelineRegSnapshot& snap, const Gcn::Regs& shadow,
                                   std::span<const u64> written, u32 written_words,
                                   bool mask_statics, bool statics_ext) noexcept {
    return SnapshotMatchesWrittenStaticsImpl<false>(snap, shadow, written, written_words,
                                                    mask_statics, statics_ext, nullptr);
}

bool SnapshotMatchesWrittenStaticsCompact(const PipelineRegSnapshot& snap, const Gcn::Regs& shadow,
                                          std::span<const u64> compact_pages, u32 written_words,
                                          bool mask_statics, bool statics_ext) noexcept {
    return SnapshotMatchesWrittenStaticsImpl<true>(snap, shadow, compact_pages, written_words,
                                                   mask_statics, statics_ext, nullptr);
}

StaticsMismatchKind DiagnoseSnapshotStaticsMismatch(const PipelineRegSnapshot& snap,
                                                   const Gcn::Regs& shadow,
                                                   std::span<const u64> written, u32 written_words,
                                                   bool mask_statics, bool statics_ext) noexcept {
    StaticsMismatchKind kind = StaticsMismatchKind::None;
    SnapshotMatchesWrittenStaticsImpl<false>(snap, shadow, written, written_words, mask_statics,
                                             statics_ext, &kind);
    return kind;
}

StaticsMismatchKind DiagnoseSnapshotStaticsMismatchCompact(const PipelineRegSnapshot& snap,
                                                          const Gcn::Regs& shadow,
                                                          std::span<const u64> compact_pages,
                                                          u32 written_words, bool mask_statics,
                                                          bool statics_ext) noexcept {
    StaticsMismatchKind kind = StaticsMismatchKind::None;
    SnapshotMatchesWrittenStaticsImpl<true>(snap, shadow, compact_pages, written_words,
                                            mask_statics, statics_ext, &kind);
    return kind;
}

u64 HashGamePipelineStaticState(const Gcn::Regs& regs, u32 prim_topology,
                                bool mask_statics, bool statics_ext,
                                bool exec_hash_ext) noexcept {
    return HashStatics(regs, prim_topology, true, mask_statics, statics_ext, exec_hash_ext);
}

u64 HashGamePipelineStaticStateNoFormats(const Gcn::Regs& regs, u32 prim_topology,
                                         bool mask_statics, bool statics_ext,
                                         bool exec_hash_ext) noexcept {
    return HashStatics(regs, prim_topology, false, mask_statics, statics_ext, exec_hash_ext);
}

u64 HashModuleInputs(const Gcn::Regs& regs, bool mask_statics, bool statics_ext) noexcept {
    u64 hash = Mix(kMix, 0x4D4F44554C45494Eull); // "MODULEIN"
    // PA_CL_CLIP_CNTL: the user-plane enable and clip space/Z clip the vertex module/pipeline
    // read. Dynamic bits (dx_rasterization_kill, clip_disable) do not affect the module.
    if (mask_statics || statics_ext) {
        hash = Mix(hash, u64(regs.clipper_control.user_clip_plane_enable));
        if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_negative_one_to_one)) {
            hash = Mix(hash, u64(regs.clipper_control.clip_space));
        }
        if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_enable)) {
            hash = Mix(hash, regs.clipper_control.ZclipEnable() ? 1u : 0u);
        }
    } else {
        hash = Mix(hash, regs.reg_array[RegWord(regs, regs.clipper_control)]);
    }
    // PA_CL_VS_OUT_CNTL: every POS1..3 export map (point size, layer, viewport index, clip and
    // cull distances) is baked into the vertex module.
    hash = Mix(hash, regs.reg_array[RegWord(regs, regs.vs_output_control)]);
    // Only the literal-coefficient module depends on the plane equations.
    if (!Gcn::DynamicUserClipPlanes() && regs.clipper_control.user_clip_plane_enable != 0) {
        hash = Mix(hash, regs.clipper_control.user_clip_plane_enable);
        for (const Gcn::ClipUserData& plane : regs.clip_user_data) {
            const u32 first = RegWord(regs, plane);
            for (u32 word = 0; word < sizeof(plane) / sizeof(u32); ++word) {
                hash = Mix(hash, regs.reg_array[first + word]);
            }
        }
    }
    // VGT_INSTANCE_STEP_RATE_0/1: the per-instance attribute step the vertex module emits.
    hash = Mix(hash, regs.vgt_instance_step_rate_0);
    hash = Mix(hash, regs.vgt_instance_step_rate_1);
    // SPI_SHADER_POS_FORMAT: the export formats of the positions the vertex module writes.
    hash = Mix(hash, regs.reg_array[RegWord(regs, regs.shader_pos_format)]);
    if (statics_ext && regs.ps_program.Address<u64>() == 0) {
        return hash;
    }
    // SPI_PS_INPUT_ENA/ADDR: which interpolants the fragment module declares and how it reads
    // them (persp/linear, centre/sample/centroid, pull model, line stipple, front face, the
    // positioning exports and the sample-coverage bit).
    hash = Mix(hash, regs.reg_array[RegWord(regs, regs.ps_input_ena)]);
    hash = Mix(hash, regs.reg_array[RegWord(regs, regs.ps_input_addr)]);
    // SPI_PS_INPUT_CNTL_0..: each used interpolant's VGPR location, default value and flat bit.
    hash = Mix(hash, u64(regs.num_interp));
    for (u32 slot = 0; slot < regs.num_interp && slot < regs.ps_inputs.size(); ++slot) {
        hash = Mix(hash, regs.reg_array[RegWord(regs, regs.ps_inputs[slot])]);
    }
    // SPI_BARYC_CNTL: the front-face-all-bits mode the module reads.
    hash = Mix(hash, regs.reg_array[RegWord(regs, regs.barycentric_control)]);
    // PA_SC_AA_CONFIG: the sample count the fragment module interpolates for, only when the
    // coverage inputs actually select it (otherwise the module hardcodes one sample and a
    // pass-level AA_CONFIG change must not split the entry).
    const u32 fs_samples =
        regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
            ? regs.aa_config.NumSamples()
            : 1u;
    hash = Mix(hash, fs_samples);
    return hash;
}

void SetDynamicTopologyOverrideForTest(int mode) noexcept {
    g_dynamic_topology_override.store(mode, std::memory_order_relaxed);
}

int DynamicTopologyOverrideForTest() noexcept {
    return g_dynamic_topology_override.load(std::memory_order_relaxed);
}

void SetDepthMaskOverrideForTest(int mode) noexcept {
    g_depth_mask_override.store(mode, std::memory_order_relaxed);
}

int DepthMaskOverrideForTest() noexcept {
    return g_depth_mask_override.load(std::memory_order_relaxed);
}

void SetTmaskInPassSupported(bool supported) noexcept {
    g_tmask_in_pass_supported.store(supported, std::memory_order_relaxed);
}

bool TmaskInPassActive() noexcept {
    return TmaskInPassEnabled() && g_tmask_in_pass_supported.load(std::memory_order_relaxed);
}

u64 HashInheritedPassState(const Gcn::Regs& regs) noexcept {
    u64 hash = Mix(kMix, 0x494E4845524954ull); // "INHERIT"
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const bool keep_tmask_zero = TmaskInPassActive();
    if (!keep_tmask_zero) {
        hash = Mix(hash, regs.color_target_mask.raw);
    }
    hash = Mix(hash, regs.color_shader_mask.raw);
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const Gcn::ColorBuffer& cb = regs.color_buffers[i];
        const bool bound =
            !color_disabled && cb && (keep_tmask_zero || regs.color_target_mask.GetMask(i) != 0);
        hash = Mix(hash, bound ? cb.Address() : 0ull);
        hash = Mix(hash, bound ? u64(cb.CmaskAddress()) : 0ull);
        hash = Mix(hash, bound ? u64(cb.FmaskAddress()) : 0ull);
        const u64 extent = bound && cb.Pitch() != 0 ? (u64(cb.Pitch()) << 32 | cb.Height()) : 0ull;
        hash = Mix(hash, extent);
    }
    const Gcn::DepthBuffer& db = regs.depth_buffer;
    hash = Mix(hash, db.DepthValid() ? db.DepthAddress() : 0ull);
    hash = Mix(hash, db.StencilValid() ? db.StencilAddress() : 0ull);
    hash = Mix(hash, db.DepthWriteValid() ? db.DepthWriteAddress() : 0ull);
    hash = Mix(hash, db.StencilWriteValid() ? db.StencilWriteAddress() : 0ull);
    hash = Mix(hash, (u64(db.Pitch()) << 32) | u64(db.Height()));
    hash = Mix(hash, u64(regs.screen_scissor.top_left_x) |
                         (u64(u16(regs.screen_scissor.top_left_y)) << 16) |
                         (u64(u16(regs.screen_scissor.bottom_right_x)) << 32) |
                         (u64(u16(regs.screen_scissor.bottom_right_y)) << 48));
    hash = Mix(hash, u64(regs.depth_view.slice_start) | (u64(regs.depth_view.slice_max) << 32));
    return hash;
}

namespace {
bool ClipSpaceAffectsDynamicState(const Gcn::Regs& regs, bool exec_hash_ext) noexcept {
    static const bool clip_space_opt = bb_env_on("BB_GAME_VK_DIRECT_CLIP_SPACE_OPT");
    if ((!clip_space_opt && !(exec_hash_ext && StaticsExtEnabled())) ||
        !g_dynamic_caps.dynamic_depth_clip_negative_one_to_one) {
        return true;
    }
    if (regs.clipper_control.dx_rasterization_kill) {
        return false;
    }
    if (regs.clipper_control.ZclipEnable()) {
        return true;
    }
    const auto& ctl = regs.viewport_control;
    for (u32 i = 0; i < Gcn::NUM_VIEWPORTS; ++i) {
        const auto& vp = regs.viewports[i];
        if (vp.xscale == 0) {
            continue;
        }
        const float zoffset = ctl.zoffset_enable ? vp.zoffset : 0.f;
        const float zscale = ctl.zscale_enable ? vp.zscale : 1.f;
        if (g_dynamic_caps.depth_range_unrestricted) {
            if (zscale != 0.f) {
                return true;
            }
        } else {
            const float min_zero = std::max(zoffset, 0.f);
            const float min_minus = std::max(zoffset - zscale, 0.f);
            if (std::bit_cast<u32>(min_zero) != std::bit_cast<u32>(min_minus)) {
                return true;
            }
        }
    }
    return false;
}
} // namespace

bool DynHashActiveOnlyEnabled() noexcept {
    static std::atomic<u64> cache{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = (u64(ep) << 1) | 1ull;
    const u64 cur = cache.load(std::memory_order_relaxed);
    if ((cur & ~0x8000000000000000ull) == tag) {
        return (cur & 0x8000000000000000ull) != 0;
    }
    const bool on = !bb_env_off("BB_DYN_HASH_ACTIVE_ONLY");
    cache.store(tag | (on ? 0x8000000000000000ull : 0ull), std::memory_order_relaxed);
    return on;
}

namespace {
[[nodiscard]] bool IsConstantBlendFactor(Gcn::BlendControl::BlendFactor f) noexcept {
    using BF = Gcn::BlendControl::BlendFactor;
    return f == BF::ConstantColor || f == BF::OneMinusConstantColor ||
           f == BF::ConstantAlpha || f == BF::OneMinusConstantAlpha;
}

[[nodiscard]] bool BlendControlUsesConstants(const Gcn::BlendControl& bc) noexcept {
    if (!bc.enable) {
        return false;
    }
    using Fn = Gcn::BlendControl::BlendFunc;
    if (bc.color_func != Fn::Min && bc.color_func != Fn::Max) {
        if (IsConstantBlendFactor(bc.color_src_factor) ||
            IsConstantBlendFactor(bc.color_dst_factor)) {
            return true;
        }
    }
    if (bc.separate_alpha_blend && bc.alpha_func != Fn::Min && bc.alpha_func != Fn::Max) {
        if (IsConstantBlendFactor(bc.alpha_src_factor) ||
            IsConstantBlendFactor(bc.alpha_dst_factor)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool AnyActiveTargetUsesConstantBlend(const Gcn::Regs& regs) noexcept {
    const bool any_rt_bound = bool(regs.color_buffers[0]) || regs.depth_buffer.DepthValid();
    const bool has_target_setup =
        any_rt_bound || regs.color_control.mode != Gcn::ColorControl::OperationMode::Disable ||
        regs.color_target_mask.raw != 0;
    if (has_target_setup &&
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable) {
        return false;
    }
    const bool tmask_dyn = TmaskInPassActive();
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        if (!BlendControlUsesConstants(regs.blend_control[i])) {
            continue;
        }
        if (has_target_setup) {
            if (!tmask_dyn && regs.color_target_mask.raw != 0 &&
                regs.color_target_mask.GetMask(i) == 0) {
                continue;
            }
            if (any_rt_bound && !regs.color_buffers[i]) {
                continue;
            }
            if (regs.color_buffers[i] && regs.color_buffers[i].info.blend_bypass) {
                continue;
            }
        }
        return true;
    }
    return false;
}
} // namespace

u64 HashDynamicBaseState(const Gcn::Regs& regs, bool exec_hash_ext) noexcept {
    u64 hash = Mix(kMix, 0x44594E414D4943ull); // "DYNamic"
    // Only the state EmitDynamicState and FillPassTransform actually read: disabled registers
    // and fields Vulkan ignores must not force a re-emit (or a span reject).
    const auto& ctl = regs.viewport_control;
    hash = Mix(hash, u64(ctl.xscale_enable ? 1u : 0u) | (ctl.xoffset_enable ? 2u : 0u) |
                         (ctl.yscale_enable ? 4u : 0u) | (ctl.yoffset_enable ? 8u : 0u) |
                         (ctl.zscale_enable ? 16u : 0u) | (ctl.zoffset_enable ? 32u : 0u));
    hash = Mix(hash, regs.clipper_control.dx_rasterization_kill ? 1u : 0u);
    hash = Mix(hash, ClipSpaceAffectsDynamicState(regs, exec_hash_ext)
                         ? u64(regs.clipper_control.clip_space)
                         : 0ull);
    hash = Mix(hash, regs.IsClipDisabled() ? 1u : 0u);
    // Recorded rows are immutable. Replaying a secondary requires the same draw data.
    if (Gcn::DynamicUserClipPlanes() && regs.clipper_control.user_clip_plane_enable != 0) {
        for (u32 i = 0; i < Gcn::NUM_CLIP_PLANES; ++i) {
            if ((regs.clipper_control.user_clip_plane_enable & (1u << i)) == 0) {
                continue;
            }
            const auto& plane = regs.clip_user_data[i];
            hash = Mix(hash, u64(plane.data_x) | (u64(plane.data_y) << 32));
            hash = Mix(hash, u64(plane.data_z) | (u64(plane.data_w) << 32));
        }
    }
    hash = Mix(hash, regs.mode_control.vport_scissor_enable ? 1u : 0u);
    // FillPassTransform always reads the first viewport's scale/offset (the enables decide
    // whether they replace the identity).
    hash = Mix(hash, u64(std::bit_cast<u32>(regs.viewports[0].xscale)) |
                         (u64(std::bit_cast<u32>(regs.viewports[0].xoffset)) << 32));
    hash = Mix(hash, u64(std::bit_cast<u32>(regs.viewports[0].yscale)) |
                         (u64(std::bit_cast<u32>(regs.viewports[0].yoffset)) << 32));
    const Gcn::Scissor combined = CombinedScissor(regs);
    hash = Mix(hash, u64(u16(combined.top_left_x)) | (u64(u16(combined.top_left_y)) << 16) |
                         (u64(u16(combined.bottom_right_x)) << 32) |
                         (u64(u16(combined.bottom_right_y)) << 48));
    for (u32 i = 0; i < Gcn::NUM_VIEWPORTS; ++i) {
        const auto& vp = regs.viewports[i];
        if (vp.xscale == 0) {
            continue;
        }
        hash = Mix(hash, u64(i));
        hash = Mix(hash, u64(std::bit_cast<u32>(vp.xscale)) |
                             (u64(std::bit_cast<u32>(vp.xoffset)) << 32));
        hash = Mix(hash, u64(std::bit_cast<u32>(vp.yscale)) |
                             (u64(std::bit_cast<u32>(vp.yoffset)) << 32));
        hash = Mix(hash, u64(std::bit_cast<u32>(vp.zscale)) |
                             (u64(std::bit_cast<u32>(vp.zoffset)) << 32));
        if (regs.mode_control.vport_scissor_enable) {
            const auto& s = regs.viewport_scissors[i];
            hash = Mix(hash, u64(s.top_left_x) | (u64(s.top_left_y) << 16) |
                                 (u64(s.bottom_right_x) << 32) |
                                 (u64(s.bottom_right_y) << 48));
        }
    }
    const auto& depth = regs.depth_control;
    const bool depth_test = depth.depth_enable && regs.depth_buffer.DepthValid();
    const bool depth_write =
        depth_test && depth.depth_write_enable && !regs.depth_render_control.depth_clear_enable;
    hash = Mix(hash, u64(depth_test ? 1u : 0u) | (depth_write ? 2u : 0u) |
                         (depth.depth_bounds_enable ? 4u : 0u));
    // Vulkan ignores depthCompareOp while depthTestEnable is false.
    hash = Mix(hash, depth_test ? u64(depth.depth_func) : 0ull);
    if (depth.depth_bounds_enable) {
        hash = Mix(hash, std::bit_cast<u32>(regs.depth_bounds_min));
        hash = Mix(hash, std::bit_cast<u32>(regs.depth_bounds_max));
    }
    const bool depth_bias = regs.polygon_control.NeedsBias();
    hash = Mix(hash, depth_bias ? 1u : 0u);
    if (depth_bias) {
        const auto& offset = regs.poly_offset;
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        hash = Mix(hash, front ? 1u : 0u);
        hash = Mix(hash, std::bit_cast<u32>(offset.depth_bias));
        hash = Mix(hash, std::bit_cast<u32>(front ? offset.front_offset : offset.back_offset));
        hash = Mix(hash, std::bit_cast<u32>(front ? offset.front_scale : offset.back_scale));
    }
    const bool stencil_test = depth.stencil_enable && regs.depth_buffer.StencilValid();
    hash = Mix(hash, stencil_test ? 1u : 0u);
    if (stencil_test) {
        const bool two_sided = depth.backface_enable;
        hash = Mix(hash, u64(two_sided ? 1u : 0u) |
                             (u64(regs.depth_render_control.stencil_clear_enable ? 2u : 0u)) |
                             (u64(u32(depth.stencil_ref_func)) << 8) |
                             (u64(two_sided ? u32(depth.stencil_bf_func) : 0u) << 16));
        hash = Mix(hash, regs.reg_array[RegWord(regs, regs.stencil_control)]);
        hash = Mix(hash, u64(regs.stencil_ref_front.stencil_test_val) |
                             (u64(regs.stencil_ref_front.stencil_mask) << 8) |
                             (u64(regs.stencil_ref_front.stencil_write_mask) << 16) |
                             (u64(regs.stencil_ref_front.stencil_op_val) << 24));
        if (two_sided) {
            hash = Mix(hash, u64(regs.stencil_ref_back.stencil_test_val) |
                                 (u64(regs.stencil_ref_back.stencil_mask) << 8) |
                                 (u64(regs.stencil_ref_back.stencil_write_mask) << 16) |
                                 (u64(regs.stencil_ref_back.stencil_op_val) << 24));
        }
    }
    if (DynHashActiveOnlyEnabled()) {
        const bool uses_blend_constants = AnyActiveTargetUsesConstantBlend(regs);
        hash = Mix(hash, uses_blend_constants ? 1u : 0u);
        if (uses_blend_constants) {
            for (const float c : regs.blend_constants) {
                hash = Mix(hash, std::bit_cast<u32>(c));
            }
        }
    } else {
        for (const float c : regs.blend_constants) {
            hash = Mix(hash, std::bit_cast<u32>(c));
        }
    }
    hash = Mix(hash, std::bit_cast<u32>(regs.line_control.Width()));
    hash = Mix(hash, (regs.enable_primitive_restart & 1) != 0 ? 1u : 0u);
    hash = Mix(hash, u64(regs.primitive_type));
    hash = Mix(hash, GcnToVk::IsPrimitiveCulled(regs.primitive_type)
                         ? u64(regs.polygon_control.CullingMode())
                         : ~0ull);
    hash = Mix(hash, u64(regs.polygon_control.front_face));
    if (StaticsExtEnabled()) {
        hash = Mix(hash, regs.clipper_control.ZclipEnable() ? 1u : 0u);
        hash = Mix(hash, regs.depth_render_override.disable_viewport_clamp ? 1u : 0u);
    }
    if (DynamicTopologyEnabled()) {
        hash = Mix(hash, u32(regs.primitive_type));
    }
    if (TmaskInPassActive()) {
        hash = Mix(hash, regs.color_target_mask.raw);
    }
    return hash;
}

void DescribeHashDiff(bool is_static, const Gcn::Regs& expected, const Gcn::Regs& live,
                      u32 expected_prim, u32 live_prim, char* out,
                      std::size_t out_size) noexcept {
    if (out == nullptr || out_size == 0) {
        return;
    }
    const auto differs = [out, out_size](const char* name, u64 expected_value, u64 live_value) {
        if (expected_value == live_value) {
            return false;
        }
        std::snprintf(out, out_size, "%s expected 0x%llx live 0x%llx", name,
                      (unsigned long long)expected_value, (unsigned long long)live_value);
        return true;
    };
    const auto differs_at = [&differs](const char* name, u32 index, u64 expected_value,
                                       u64 live_value) {
        char label[48];
        std::snprintf(label, sizeof(label), "%s[%u]", name, index);
        return differs(label, expected_value, live_value);
    };
    const auto pack_scissor = [](const Gcn::Scissor& scissor) {
        return u64(u16(scissor.top_left_x)) | (u64(u16(scissor.top_left_y)) << 16) |
               (u64(u16(scissor.bottom_right_x)) << 32) |
               (u64(u16(scissor.bottom_right_y)) << 48);
    };
    const auto pack_stencil_ref = [](const Gcn::StencilRefMask& ref) {
        return u64(ref.stencil_test_val) | (u64(ref.stencil_mask) << 8) |
               (u64(ref.stencil_write_mask) << 16) | (u64(ref.stencil_op_val) << 24);
    };

    if (is_static) {
        // Exactly HashStatics' inputs, field by field.
        if (differs("stage_enable.raw", expected.stage_enable.raw, live.stage_enable.raw)) {
            return;
        }
        if (differs("vs_program", expected.vs_program.Address<u64>(),
                    live.vs_program.Address<u64>())) {
            return;
        }
        if (differs("ps_program", expected.ps_program.Address<u64>(),
                    live.ps_program.Address<u64>())) {
            return;
        }
        if (differs("prim_topology", expected_prim, live_prim)) {
            return;
        }
        if (differs("polygon_mode", u64(expected.polygon_control.PolyMode()),
                    u64(live.polygon_control.PolyMode()))) {
            return;
        }
        if (differs("provoking_vtx_last",
                    u64(expected.polygon_control.provoking_vtx_last),
                    u64(live.polygon_control.provoking_vtx_last))) {
            return;
        }
        const bool statics_ext = StaticsExtEnabled();
        if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_negative_one_to_one) &&
            differs("clip_space", u64(expected.clipper_control.clip_space),
                    u64(live.clipper_control.clip_space))) {
            return;
        }
        if (!(statics_ext && g_dynamic_caps.dynamic_depth_clip_enable) &&
            differs("zclip_enable", expected.clipper_control.ZclipEnable(),
                    live.clipper_control.ZclipEnable())) {
            return;
        }
        if (!(statics_ext && g_dynamic_caps.dynamic_depth_clamp_enable) &&
            differs("disable_viewport_clamp",
                    u64(expected.depth_render_override.disable_viewport_clamp),
                    u64(live.depth_render_override.disable_viewport_clamp))) {
            return;
        }
        if (differs("rop3", u64(expected.color_control.rop3),
                    u64(live.color_control.rop3))) {
            return;
        }
        if (!statics_ext && differs("degamma_enable", u64(expected.color_control.degamma_enable),
                                    u64(live.color_control.degamma_enable))) {
            return;
        }
        if (statics_ext) {
            const bool exp_dis =
                expected.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
            const bool live_dis =
                live.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
            if (differs("color_control.disable", exp_dis ? 1u : 0u, live_dis ? 1u : 0u)) {
                return;
            }
        } else if (differs("color_control.mode", u64(expected.color_control.mode),
                           u64(live.color_control.mode))) {
            return;
        }
        if (differs("hs_input_control_points",
                    u64(expected.ls_hs_config.hs_input_control_points),
                    u64(live.ls_hs_config.hs_input_control_points))) {
            return;
        }
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            if (differs_at("blend_control", i,
                           expected.reg_array[RegWord(expected, expected.blend_control[i])],
                           live.reg_array[RegWord(live, live.blend_control[i])])) {
                return;
            }
        }
        const bool expected_no_color =
            statics_ext &&
            (expected.ps_program.Address<u64>() == 0 || expected.color_shader_mask.raw == 0);
        const bool live_no_color =
            statics_ext &&
            (live.ps_program.Address<u64>() == 0 || live.color_shader_mask.raw == 0);
        const bool expected_color_disabled =
            expected_no_color ||
            expected.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
        const bool live_color_disabled =
            live_no_color ||
            live.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
        const bool exec_hash_ext = ExecHashExtEnabled();
        const bool keep_tmask_zero_diff = TmaskInPassActive();
        if (!expected_no_color &&
            !(exec_hash_ext && statics_ext && expected_color_disabled)) {
            if (keep_tmask_zero_diff) {
                if (differs("color_target_motion_5plus",
                            BoundColorTargetCountForMotion(expected) >= 5u ? 1u : 0u,
                            BoundColorTargetCountForMotion(live) >= 5u ? 1u : 0u)) {
                    return;
                }
            } else if (differs("color_target_mask", expected.color_target_mask.raw,
                               live.color_target_mask.raw)) {
                return;
            }
        }
        if (differs("color_shader_mask", expected.color_shader_mask.raw,
                    live.color_shader_mask.raw)) {
            return;
        }
        if (differs("color_export_format", expected.color_export_format.raw,
                    live.color_export_format.raw)) {
            return;
        }
        if (differs("spi_shader_z_format", expected.reg_array[0xA1C4],
                    live.reg_array[0xA1C4])) {
            return;
        }
        if (differs("db_shader_control", expected.reg_array[0xA203], live.reg_array[0xA203])) {
            return;
        }
        const bool keep_tmask_zero = TmaskInPassActive();
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            const bool expected_bound =
                !expected_color_disabled && expected.color_buffers[i] &&
                (keep_tmask_zero || expected.color_target_mask.GetMask(i) != 0);
            const bool live_bound =
                !live_color_disabled && live.color_buffers[i] &&
                (keep_tmask_zero || live.color_target_mask.GetMask(i) != 0);
            if (differs_at("color_target_bound", i, expected_bound, live_bound)) {
                return;
            }
            if (!expected_bound) {
                continue; // the format fields are not hashed for an unbound target
            }
            const Gcn::ColorBuffer& expected_cb = expected.color_buffers[i];
            const Gcn::ColorBuffer& live_cb = live.color_buffers[i];
            if (differs_at("cb.data_fmt", i, u64(expected_cb.GetDataFmt()),
                           u64(live_cb.GetDataFmt()))) {
                return;
            }
            if (differs_at("cb.number_fmt", i, u64(expected_cb.GetNumberFmt()),
                           u64(live_cb.GetNumberFmt()))) {
                return;
            }
            if (differs_at("cb.number_conversion", i, u64(expected_cb.GetNumberConversion()),
                           u64(live_cb.GetNumberConversion()))) {
                return;
            }
            if (differs_at("cb.swizzle", i, u64(std::bit_cast<u32>(expected_cb.Swizzle())),
                           u64(std::bit_cast<u32>(live_cb.Swizzle())))) {
                return;
            }
            if (differs_at("cb.blend_bypass", i, u64(expected_cb.info.blend_bypass),
                           u64(live_cb.info.blend_bypass))) {
                return;
            }
        }
        const Gcn::DepthBuffer& expected_db = expected.depth_buffer;
        const Gcn::DepthBuffer& live_db = live.depth_buffer;
        if (differs("db.depth_valid", expected_db.DepthValid(), live_db.DepthValid())) {
            return;
        }
        if (expected_db.DepthValid() &&
            differs("db.z_info", expected.reg_array[RegWord(expected, expected_db.z_info)],
                    live.reg_array[RegWord(live, live_db.z_info)])) {
            return;
        }
        if (differs("db.stencil_valid", expected_db.StencilValid(), live_db.StencilValid())) {
            return;
        }
        if (expected_db.StencilValid() &&
            differs("db.stencil_info",
                    expected.reg_array[RegWord(expected, expected_db.stencil_info)],
                    live.reg_array[RegWord(live, live_db.stencil_info)])) {
            return;
        }
        const u64 expected_samples =
            expected_db.DepthValid() || expected_db.StencilValid() ? expected_db.NumSamples() : 1;
        const u64 live_samples =
            live_db.DepthValid() || live_db.StencilValid() ? live_db.NumSamples() : 1;
        if (differs("db.num_samples", expected_samples, live_samples)) {
            return;
        }
        std::snprintf(out, out_size, "seeded_slice_override (published snapshot matches live)");
        return;
    }

    // Exactly HashDynamicBaseState's inputs, field by field.
    const auto& expected_ctl = expected.viewport_control;
    const auto& live_ctl = live.viewport_control;
    const u64 expected_flags =
        u64(expected_ctl.xscale_enable ? 1u : 0u) | (expected_ctl.xoffset_enable ? 2u : 0u) |
        (expected_ctl.yscale_enable ? 4u : 0u) | (expected_ctl.yoffset_enable ? 8u : 0u) |
        (expected_ctl.zscale_enable ? 16u : 0u) | (expected_ctl.zoffset_enable ? 32u : 0u);
    const u64 live_flags = u64(live_ctl.xscale_enable ? 1u : 0u) |
                           (live_ctl.xoffset_enable ? 2u : 0u) |
                           (live_ctl.yscale_enable ? 4u : 0u) |
                           (live_ctl.yoffset_enable ? 8u : 0u) |
                           (live_ctl.zscale_enable ? 16u : 0u) |
                           (live_ctl.zoffset_enable ? 32u : 0u);
    if (differs("viewport_control.enables", expected_flags, live_flags)) {
        return;
    }
    if (differs("dx_rasterization_kill",
                u64(expected.clipper_control.dx_rasterization_kill),
                u64(live.clipper_control.dx_rasterization_kill))) {
        return;
    }
    const bool exec_hash_ext = ExecHashExtEnabled();
    const u64 expected_clip_space =
        ClipSpaceAffectsDynamicState(expected, exec_hash_ext)
            ? u64(expected.clipper_control.clip_space)
            : 0ull;
    const u64 live_clip_space =
        ClipSpaceAffectsDynamicState(live, exec_hash_ext)
            ? u64(live.clipper_control.clip_space)
            : 0ull;
    if (differs("clip_space", expected_clip_space, live_clip_space)) {
        return;
    }
    if (differs("clip_disabled", expected.IsClipDisabled(), live.IsClipDisabled())) {
        return;
    }
    if (differs("vport_scissor_enable", u64(expected.mode_control.vport_scissor_enable),
                u64(live.mode_control.vport_scissor_enable))) {
        return;
    }
    if (differs("viewport0.xscale", std::bit_cast<u32>(expected.viewports[0].xscale),
                std::bit_cast<u32>(live.viewports[0].xscale))) {
        return;
    }
    if (differs("viewport0.xoffset", std::bit_cast<u32>(expected.viewports[0].xoffset),
                std::bit_cast<u32>(live.viewports[0].xoffset))) {
        return;
    }
    if (differs("viewport0.yscale", std::bit_cast<u32>(expected.viewports[0].yscale),
                std::bit_cast<u32>(live.viewports[0].yscale))) {
        return;
    }
    if (differs("viewport0.yoffset", std::bit_cast<u32>(expected.viewports[0].yoffset),
                std::bit_cast<u32>(live.viewports[0].yoffset))) {
        return;
    }
    const Gcn::Scissor expected_scissor = CombinedScissor(expected);
    const Gcn::Scissor live_scissor = CombinedScissor(live);
    if (differs("combined_scissor", pack_scissor(expected_scissor),
                pack_scissor(live_scissor))) {
        return;
    }
    const auto pack_viewport_scissor = [](const Gcn::ViewportScissor& scissor) {
        return u64(scissor.top_left_x) | (u64(scissor.top_left_y) << 16) |
               (u64(scissor.bottom_right_x) << 32) | (u64(scissor.bottom_right_y) << 48);
    };
    for (u32 i = 0; i < Gcn::NUM_VIEWPORTS; ++i) {
        const Gcn::ViewportBounds& expected_vp = expected.viewports[i];
        const Gcn::ViewportBounds& live_vp = live.viewports[i];
        if (expected_vp.xscale == 0.0f && live_vp.xscale == 0.0f) {
            continue; // disabled on both sides: the hash skips it
        }
        if (differs_at("viewport.xscale", i, std::bit_cast<u32>(expected_vp.xscale),
                       std::bit_cast<u32>(live_vp.xscale))) {
            return;
        }
        if (differs_at("viewport.xoffset", i, std::bit_cast<u32>(expected_vp.xoffset),
                       std::bit_cast<u32>(live_vp.xoffset))) {
            return;
        }
        if (differs_at("viewport.yscale", i, std::bit_cast<u32>(expected_vp.yscale),
                       std::bit_cast<u32>(live_vp.yscale))) {
            return;
        }
        if (differs_at("viewport.yoffset", i, std::bit_cast<u32>(expected_vp.yoffset),
                       std::bit_cast<u32>(live_vp.yoffset))) {
            return;
        }
        if (differs_at("viewport.zscale", i, std::bit_cast<u32>(expected_vp.zscale),
                       std::bit_cast<u32>(live_vp.zscale))) {
            return;
        }
        if (differs_at("viewport.zoffset", i, std::bit_cast<u32>(expected_vp.zoffset),
                       std::bit_cast<u32>(live_vp.zoffset))) {
            return;
        }
        if (expected.mode_control.vport_scissor_enable &&
            differs_at("viewport_scissor", i,
                       pack_viewport_scissor(expected.viewport_scissors[i]),
                       pack_viewport_scissor(live.viewport_scissors[i]))) {
            return;
        }
    }
    const auto& expected_depth = expected.depth_control;
    const auto& live_depth = live.depth_control;
    const bool expected_depth_test =
        expected_depth.depth_enable && expected.depth_buffer.DepthValid();
    const bool live_depth_test = live_depth.depth_enable && live.depth_buffer.DepthValid();
    if (differs("depth_test", expected_depth_test, live_depth_test)) {
        return;
    }
    const bool expected_depth_write =
        expected_depth_test && expected_depth.depth_write_enable &&
        !expected.depth_render_control.depth_clear_enable;
    const bool live_depth_write = live_depth_test && live_depth.depth_write_enable &&
                                  !live.depth_render_control.depth_clear_enable;
    if (differs("depth_write", expected_depth_write, live_depth_write)) {
        return;
    }
    if (differs("depth_bounds_enable", u64(expected_depth.depth_bounds_enable),
                u64(live_depth.depth_bounds_enable))) {
        return;
    }
    if (expected_depth_test &&
        differs("depth_func", u64(expected_depth.depth_func), u64(live_depth.depth_func))) {
        return;
    }
    if (expected_depth.depth_bounds_enable) {
        if (differs("depth_bounds_min", std::bit_cast<u32>(expected.depth_bounds_min),
                    std::bit_cast<u32>(live.depth_bounds_min))) {
            return;
        }
        if (differs("depth_bounds_max", std::bit_cast<u32>(expected.depth_bounds_max),
                    std::bit_cast<u32>(live.depth_bounds_max))) {
            return;
        }
    }
    const bool expected_bias = expected.polygon_control.NeedsBias();
    const bool live_bias = live.polygon_control.NeedsBias();
    if (differs("depth_bias_enable", expected_bias, live_bias)) {
        return;
    }
    if (expected_bias) {
        const bool expected_front = expected.polygon_control.enable_polygon_offset_front;
        const bool live_front = live.polygon_control.enable_polygon_offset_front;
        if (differs("depth_bias_front", expected_front, live_front)) {
            return;
        }
        if (differs("depth_bias_constant", std::bit_cast<u32>(expected.poly_offset.depth_bias),
                    std::bit_cast<u32>(live.poly_offset.depth_bias))) {
            return;
        }
        if (differs("depth_bias_offset",
                    std::bit_cast<u32>(expected_front ? expected.poly_offset.front_offset
                                                     : expected.poly_offset.back_offset),
                    std::bit_cast<u32>(live_front ? live.poly_offset.front_offset
                                                  : live.poly_offset.back_offset))) {
            return;
        }
        if (differs("depth_bias_scale",
                    std::bit_cast<u32>(expected_front ? expected.poly_offset.front_scale
                                                     : expected.poly_offset.back_scale),
                    std::bit_cast<u32>(live_front ? live.poly_offset.front_scale
                                                  : live.poly_offset.back_scale))) {
            return;
        }
    }
    const bool expected_stencil_test =
        expected_depth.stencil_enable && expected.depth_buffer.StencilValid();
    const bool live_stencil_test = live_depth.stencil_enable && live.depth_buffer.StencilValid();
    if (differs("stencil_test", expected_stencil_test, live_stencil_test)) {
        return;
    }
    if (expected_stencil_test) {
        const bool expected_two_sided = expected_depth.backface_enable;
        const bool live_two_sided = live_depth.backface_enable;
        if (differs("stencil_two_sided", expected_two_sided, live_two_sided)) {
            return;
        }
        if (differs("stencil_clear_enable",
                    u64(expected.depth_render_control.stencil_clear_enable),
                    u64(live.depth_render_control.stencil_clear_enable))) {
            return;
        }
        if (differs("stencil_ref_func", u64(expected_depth.stencil_ref_func),
                    u64(live_depth.stencil_ref_func))) {
            return;
        }
        if (expected_two_sided &&
            differs("stencil_bf_func", u64(expected_depth.stencil_bf_func),
                    u64(live_depth.stencil_bf_func))) {
            return;
        }
        if (differs("stencil_control",
                    expected.reg_array[RegWord(expected, expected.stencil_control)],
                    live.reg_array[RegWord(live, live.stencil_control)])) {
            return;
        }
        if (differs("stencil_ref_front", pack_stencil_ref(expected.stencil_ref_front),
                    pack_stencil_ref(live.stencil_ref_front))) {
            return;
        }
        if (expected_two_sided &&
            differs("stencil_ref_back", pack_stencil_ref(expected.stencil_ref_back),
                    pack_stencil_ref(live.stencil_ref_back))) {
            return;
        }
    }
    if (!DynHashActiveOnlyEnabled() || AnyActiveTargetUsesConstantBlend(expected) ||
        AnyActiveTargetUsesConstantBlend(live)) {
        for (u32 i = 0; i < expected.blend_constants.size(); ++i) {
            if (differs_at("blend_constants", i,
                           std::bit_cast<u32>(expected.blend_constants[i]),
                           std::bit_cast<u32>(live.blend_constants[i]))) {
                return;
            }
        }
    }
    if (differs("line_width", std::bit_cast<u32>(expected.line_control.Width()),
                std::bit_cast<u32>(live.line_control.Width()))) {
        return;
    }
    if (differs("enable_primitive_restart", expected.enable_primitive_restart & 1,
                live.enable_primitive_restart & 1)) {
        return;
    }
    if (TmaskInPassActive() &&
        differs("color_target_mask", expected.color_target_mask.raw,
                live.color_target_mask.raw)) {
        return;
    }
    if (differs("primitive_type", u64(expected.primitive_type), u64(live.primitive_type))) {
        return;
    }
    const u64 expected_cull = GcnToVk::IsPrimitiveCulled(expected.primitive_type)
                                  ? u64(expected.polygon_control.CullingMode())
                                  : ~0ull;
    const u64 live_cull = GcnToVk::IsPrimitiveCulled(live.primitive_type)
                              ? u64(live.polygon_control.CullingMode())
                              : ~0ull;
    if (differs("cull_mode", expected_cull, live_cull)) {
        return;
    }
    if (differs("front_face", u64(expected.polygon_control.front_face),
                u64(live.polygon_control.front_face))) {
        return;
    }
    std::snprintf(out, out_size, "seeded_slice_override (published snapshot matches live)");
}

u64 HashRenderingFormats(const PipelineRenderingFormats& formats) noexcept {
    u64 hash = Mix(kMix, 0x464F524D4154ull); // "FORMAT"
    hash = Mix(hash, formats.num_color_attachments);
    hash = Mix(hash, u64(formats.depth_format));
    hash = Mix(hash, u64(formats.stencil_format));
    hash = Mix(hash, u64(formats.rasterization_samples));
    for (u32 i = 0; i < formats.num_color_attachments; ++i) {
        hash = Mix(hash, u64(formats.color_formats[i]));
        hash = Mix(hash, u64(formats.color_samples[i]));
    }
    return hash;
}

bool SameRenderingFormats(const PipelineRenderingFormats& a,
                          const PipelineRenderingFormats& b) noexcept {
    if (a.num_color_attachments != b.num_color_attachments ||
        a.rasterization_samples != b.rasterization_samples || a.depth_format != b.depth_format ||
        a.stencil_format != b.stencil_format) {
        return false;
    }
    for (u32 i = 0; i < a.num_color_attachments; ++i) {
        if (a.color_formats[i] != b.color_formats[i] ||
            a.color_samples[i] != b.color_samples[i]) {
            return false;
        }
    }
    return true;
}

bool BuildFormatsFromRegs(const Instance& instance, const Gcn::Regs& regs,
                          PipelineRenderingFormats& out, bool* out_invalid,
                          bool motion_vectors) noexcept {
    return BuildFormatsFromRegsImpl(instance, regs, out, out_invalid, motion_vectors);
}

bool DynamicStateKnown(std::span<const u64> known, u32 known_words) noexcept {
    if (known.empty()) {
        return false;
    }
    const auto has = [&](u32 word) {
        return word < known_words && (known[word / 64] & (u64{1} << (word % 64))) != 0;
    };
    const auto range = [&](u32 first, u32 count) {
        for (u32 w = first; w < first + count; ++w) {
            if (!has(w)) {
                return false;
            }
        }
        return true;
    };
    // Viewport/scissor and the rasterizer state every draw reads (exact populated ranges; no holes).
    if (!range(0xA000, 1) || !range(0xA008, 2) || !range(0xA00C, 2) || !range(0xA080, 3) ||
        !range(0xA090, 2) || !range(0xA094, 0x40) || !range(0xA105, 4) || !range(0xA10B, 3) ||
        !range(0xA10F, 0x60) || !range(0xA200, 1) || !range(0xA202, 5) || !range(0xA282, 1) ||
        !range(0xA292, 1) || !range(0xA2A5, 1) || !range(0xA2DF, 5)) {
        return false;
    }
    return true;
}

bool DrawStateKnown(std::span<const u64> known, u32 known_words, bool indexed) noexcept {
    if (known.empty()) {
        return false;
    }
    const auto has = [&](u32 word) {
        return word < known_words && (known[word / 64] & (u64{1} << (word % 64))) != 0;
    };
    // VGT_INDX_OFFSET and VGT_NUM_INSTANCES; an indexed draw also names its buffer and type.
    if (!has(0xA102) || !has(Gcn::Regs::UconfigRegWordOffset + 0x24D)) {
        return false;
    }
    if (indexed && (!has(0xA1F9) || !has(0xA1FA) || !has(0xA29F))) {
        return false;
    }
    return true;
}

namespace {

u32 ComputeViewportsAndScissors(const Gcn::Regs& regs, const float target_scale[2],
                                const DynamicDeviceCaps& caps,
                                std::array<vk::Viewport, Gcn::NUM_VIEWPORTS>& viewports,
                                std::array<vk::Rect2D, Gcn::NUM_VIEWPORTS>& scissors) noexcept {
    const Gcn::Scissor combined = CombinedScissor(regs);
    const auto& ctl = regs.viewport_control;
    u32 count = 0;
    for (u32 i = 0; i < Gcn::NUM_VIEWPORTS; ++i) {
        const auto& vp = regs.viewports[i];
        if (vp.xscale == 0) {
            continue;
        }
        vk::Viewport viewport{};
        std::tie(viewport.minDepth, viewport.maxDepth) =
            DepthRange(regs, vp, caps.depth_range_unrestricted);
        if (regs.IsClipDisabled()) {
            viewport.width = float(std::min<u32>(caps.max_viewport_width, 16_KB));
            viewport.height = float(std::min<u32>(caps.max_viewport_height, 16_KB));
        } else {
            const float xoffset = ctl.xoffset_enable ? vp.xoffset : 0.f;
            const float xscale = ctl.xscale_enable ? vp.xscale : 1.f;
            const float yoffset = ctl.yoffset_enable ? vp.yoffset : 0.f;
            const float yscale = ctl.yscale_enable ? vp.yscale : 1.f;
            viewport.x = (xoffset - xscale) * target_scale[0];
            viewport.y = (yoffset - yscale) * target_scale[1];
            viewport.width = xscale * 2.0f * target_scale[0];
            viewport.height = yscale * 2.0f * target_scale[1];
        }
        viewports[count] = viewport;
        Gcn::Scissor scissor = combined;
        if (regs.mode_control.vport_scissor_enable) {
            const auto& own = regs.viewport_scissors[i];
            scissor.top_left_x = std::max(scissor.top_left_x, s16(own.top_left_x));
            scissor.top_left_y = std::max(scissor.top_left_y, s16(own.top_left_y));
            scissor.bottom_right_x =
                std::min(Gcn::Scissor::Clamp(scissor.bottom_right_x), own.bottom_right_x);
            scissor.bottom_right_y =
                std::min(Gcn::Scissor::Clamp(scissor.bottom_right_y), own.bottom_right_y);
        }
        const ScissorRectBounds sb = ComputeClampedScissorBounds(
            scissor, target_scale, caps.max_framebuffer_width, caps.max_framebuffer_height,
            caps.max_viewport_width, caps.max_viewport_height);
        scissors[count] = vk::Rect2D{vk::Offset2D{sb.x, sb.y}, vk::Extent2D{sb.width, sb.height}};
        ++count;
    }
    if (!count) {
        viewports[0] = vk::Viewport{-1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
        scissors[0] = vk::Rect2D{vk::Offset2D{0, 0}, vk::Extent2D{1, 1}};
        count = 1;
    }
    return count;
}

} // namespace

void EmitDynamicState(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                      const float target_scale[2], const DynamicDeviceCaps& caps,
                      const vk::ColorComponentFlags* write_masks,
                      bool emit_empty_vertex_input) noexcept {
    std::array<vk::Viewport, Gcn::NUM_VIEWPORTS> viewports{};
    std::array<vk::Rect2D, Gcn::NUM_VIEWPORTS> scissors{};
    const u32 count = ComputeViewportsAndScissors(regs, target_scale, caps, viewports, scissors);
    cmd.setViewportWithCount(count, viewports.data());
    cmd.setScissorWithCount(count, scissors.data());

    const auto& depth = regs.depth_control;
    const bool depth_test = depth.depth_enable && regs.depth_buffer.DepthValid();
    cmd.setDepthTestEnable(depth_test);
    cmd.setDepthWriteEnable(depth_test && depth.depth_write_enable &&
                            !regs.depth_render_control.depth_clear_enable);
    cmd.setDepthCompareOp(GcnToVk::CompareOp(depth.depth_func));
    if (caps.depth_bounds) {
        cmd.setDepthBoundsTestEnable(depth.depth_bounds_enable);
        if (depth.depth_bounds_enable) {
            cmd.setDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
        }
    }
    const bool depth_bias = regs.polygon_control.NeedsBias();
    cmd.setDepthBiasEnable(depth_bias);
    if (depth_bias) {
        const auto& offset = regs.poly_offset;
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        cmd.setDepthBias(front ? offset.front_offset : offset.back_offset, offset.depth_bias,
                         (front ? offset.front_scale : offset.back_scale) / 16.f);
    }
    const bool stencil_test = depth.stencil_enable && regs.depth_buffer.StencilValid();
    cmd.setStencilTestEnable(stencil_test);
    if (stencil_test) {
        const auto& sc = regs.stencil_control;
        const bool two_sided = depth.backface_enable;
        const auto ops = [&](const Gcn::StencilRefMask& ref, Gcn::StencilFunc fail,
                             Gcn::StencilFunc zpass, Gcn::StencilFunc zfail,
                             Gcn::CompareFunc compare, auto face) {
            cmd.setStencilOp(face, GcnToVk::StencilOp(fail), GcnToVk::StencilOp(zpass),
                             GcnToVk::StencilOp(zfail), GcnToVk::CompareOp(compare));
            const bool op = UsesOpValue(fail, zpass, zfail);
            cmd.setStencilReference(face, StencilReference(op, compare, ref));
            cmd.setStencilWriteMask(face, regs.depth_render_control.stencil_clear_enable
                                              ? 0u
                                              : ref.stencil_write_mask);
            cmd.setStencilCompareMask(face, ref.stencil_mask);
        };
        ops(regs.stencil_ref_front, sc.stencil_fail_front, sc.stencil_zpass_front,
            sc.stencil_zfail_front, depth.stencil_ref_func, vk::StencilFaceFlagBits::eFront);
        ops(two_sided ? regs.stencil_ref_back : regs.stencil_ref_front,
            two_sided ? sc.stencil_fail_back : sc.stencil_fail_front,
            two_sided ? sc.stencil_zpass_back : sc.stencil_zpass_front,
            two_sided ? sc.stencil_zfail_back : sc.stencil_zfail_front,
            two_sided ? depth.stencil_bf_func : depth.stencil_ref_func,
            vk::StencilFaceFlagBits::eBack);
    }
    cmd.setBlendConstants(&regs.blend_constants[0]);
    cmd.setLineWidth(regs.line_control.Width());
    const auto type = regs.primitive_type;
    const bool restart = (regs.enable_primitive_restart & 1) != 0 &&
                         (caps.list_restart || !IsListTopology(type)) &&
                         (caps.patch_list_restart || !IsPatchListTopology(type));
    if (DynamicTopologyEnabled()) {
        cmd.setPrimitiveTopology(GcnToVk::PrimitiveType(type));
    }
    cmd.setPrimitiveRestartEnable(restart);
    cmd.setRasterizerDiscardEnable(regs.clipper_control.dx_rasterization_kill);
    cmd.setCullMode(GcnToVk::IsPrimitiveCulled(type)
                        ? GcnToVk::CullMode(regs.polygon_control.CullingMode())
                        : vk::CullModeFlagBits::eNone);
    cmd.setFrontFace(GcnToVk::FrontFace(regs.polygon_control.front_face));
    if (caps.color_write_mask && write_masks != nullptr) {
        cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, write_masks);
    }
    if (StaticsExtEnabled()) {
        const bool depth_clip = regs.clipper_control.ZclipEnable();
        if (caps.dynamic_depth_clip_enable) {
            cmd.setDepthClipEnableEXT(depth_clip);
        }
        if (caps.dynamic_depth_clip_negative_one_to_one) {
            cmd.setDepthClipNegativeOneToOneEXT(regs.clipper_control.clip_space ==
                                                Gcn::ClipSpace::MinusWToW);
        }
        if (caps.dynamic_depth_clamp_enable) {
            cmd.setDepthClampEnableEXT(!regs.depth_render_override.disable_viewport_clamp &&
                                       (!depth_clip || caps.depth_clip_enable));
        }
    }
    if (caps.dynamic_vertex_input && emit_empty_vertex_input) {
        // Every pipeline GameVkDirect records declares no fixed-function vertex input (it pulls
        // its attributes or has no fetch shader); dynamic state may not stay unset between a
        // pipeline bind and the draw (VUID-vkCmdDraw-None-04914 / -Input-07939).
        cmd.setVertexInputEXT({}, {});
    }
}

void EmitDynamicStateDiff(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                          const float target_scale[2], const DynamicDeviceCaps& caps,
                          const vk::ColorComponentFlags* write_masks,
                          bool emit_empty_vertex_input, EmittedDynamicState& state) noexcept {
    const bool valid = state.valid;

    std::array<vk::Viewport, Gcn::NUM_VIEWPORTS> viewports{};
    std::array<vk::Rect2D, Gcn::NUM_VIEWPORTS> scissors{};
    const u32 count = ComputeViewportsAndScissors(regs, target_scale, caps, viewports, scissors);
    if (!valid || state.viewport_count != count ||
        std::memcmp(state.viewports.data(), viewports.data(), count * sizeof(vk::Viewport)) != 0) {
        cmd.setViewportWithCount(count, viewports.data());
        state.viewport_count = count;
        std::memcpy(state.viewports.data(), viewports.data(), count * sizeof(vk::Viewport));
    }
    if (!valid || state.scissor_count != count ||
        std::memcmp(state.scissors.data(), scissors.data(), count * sizeof(vk::Rect2D)) != 0) {
        cmd.setScissorWithCount(count, scissors.data());
        state.scissor_count = count;
        std::memcpy(state.scissors.data(), scissors.data(), count * sizeof(vk::Rect2D));
    }

    const auto& depth = regs.depth_control;
    const bool depth_test = depth.depth_enable && regs.depth_buffer.DepthValid();
    const bool depth_write =
        depth_test && depth.depth_write_enable && !regs.depth_render_control.depth_clear_enable;
    const vk::CompareOp depth_compare_op = GcnToVk::CompareOp(depth.depth_func);
    if (!valid || depth_test != state.depth_test) {
        cmd.setDepthTestEnable(depth_test);
        state.depth_test = depth_test;
    }
    if (!valid || depth_write != state.depth_write) {
        cmd.setDepthWriteEnable(depth_write);
        state.depth_write = depth_write;
    }
    if (!valid || (depth_test && depth_compare_op != state.depth_compare_op)) {
        cmd.setDepthCompareOp(depth_compare_op);
        state.depth_compare_op = depth_compare_op;
    }

    if (caps.depth_bounds) {
        const bool depth_bounds_test = depth.depth_bounds_enable;
        if (!valid || depth_bounds_test != state.depth_bounds_test) {
            cmd.setDepthBoundsTestEnable(depth_bounds_test);
            state.depth_bounds_test = depth_bounds_test;
        }
        if (depth_bounds_test) {
            const float min_b = regs.depth_bounds_min;
            const float max_b = regs.depth_bounds_max;
            if (!state.has_depth_bounds_values ||
                std::bit_cast<u32>(min_b) != std::bit_cast<u32>(state.depth_bounds_min) ||
                std::bit_cast<u32>(max_b) != std::bit_cast<u32>(state.depth_bounds_max)) {
                cmd.setDepthBounds(min_b, max_b);
                state.depth_bounds_min = min_b;
                state.depth_bounds_max = max_b;
                state.has_depth_bounds_values = true;
            }
        }
    }

    const bool depth_bias = regs.polygon_control.NeedsBias();
    if (!valid || depth_bias != state.depth_bias_enable) {
        cmd.setDepthBiasEnable(depth_bias);
        state.depth_bias_enable = depth_bias;
    }
    if (depth_bias) {
        const auto& offset = regs.poly_offset;
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        const float bias_const = front ? offset.front_offset : offset.back_offset;
        const float bias_clamp = offset.depth_bias;
        const float bias_slope = (front ? offset.front_scale : offset.back_scale) / 16.f;
        if (!state.has_depth_bias_values ||
            std::bit_cast<u32>(bias_const) != std::bit_cast<u32>(state.depth_bias_constant) ||
            std::bit_cast<u32>(bias_clamp) != std::bit_cast<u32>(state.depth_bias_clamp) ||
            std::bit_cast<u32>(bias_slope) != std::bit_cast<u32>(state.depth_bias_slope)) {
            cmd.setDepthBias(bias_const, bias_clamp, bias_slope);
            state.depth_bias_constant = bias_const;
            state.depth_bias_clamp = bias_clamp;
            state.depth_bias_slope = bias_slope;
            state.has_depth_bias_values = true;
        }
    }

    const bool stencil_test = depth.stencil_enable && regs.depth_buffer.StencilValid();
    if (!valid || stencil_test != state.stencil_test) {
        cmd.setStencilTestEnable(stencil_test);
        state.stencil_test = stencil_test;
    }
    if (stencil_test) {
        const auto& sc = regs.stencil_control;
        const bool two_sided = depth.backface_enable;
        const auto emit_face = [&](u32 idx, const Gcn::StencilRefMask& ref, Gcn::StencilFunc fail_fn,
                                   Gcn::StencilFunc zpass_fn, Gcn::StencilFunc zfail_fn,
                                   Gcn::CompareFunc cmp_fn, vk::StencilFaceFlagBits face_flag) {
            auto& cached = state.stencil_faces[idx];
            const vk::StencilOp fail = GcnToVk::StencilOp(fail_fn);
            const vk::StencilOp zpass = GcnToVk::StencilOp(zpass_fn);
            const vk::StencilOp zfail = GcnToVk::StencilOp(zfail_fn);
            const vk::CompareOp cmp = GcnToVk::CompareOp(cmp_fn);
            if (!state.has_stencil_values || fail != cached.fail || zpass != cached.zpass ||
                zfail != cached.zfail || cmp != cached.compare) {
                cmd.setStencilOp(face_flag, fail, zpass, zfail, cmp);
                cached.fail = fail;
                cached.zpass = zpass;
                cached.zfail = zfail;
                cached.compare = cmp;
            }
            const bool op = UsesOpValue(fail_fn, zpass_fn, zfail_fn);
            const u32 ref_val = StencilReference(op, cmp_fn, ref);
            if (!state.has_stencil_values || ref_val != cached.reference) {
                cmd.setStencilReference(face_flag, ref_val);
                cached.reference = ref_val;
            }
            const u32 write_mask =
                regs.depth_render_control.stencil_clear_enable ? 0u : ref.stencil_write_mask;
            if (!state.has_stencil_values || write_mask != cached.write_mask) {
                cmd.setStencilWriteMask(face_flag, write_mask);
                cached.write_mask = write_mask;
            }
            const u32 cmp_mask = ref.stencil_mask;
            if (!state.has_stencil_values || cmp_mask != cached.compare_mask) {
                cmd.setStencilCompareMask(face_flag, cmp_mask);
                cached.compare_mask = cmp_mask;
            }
        };
        emit_face(0, regs.stencil_ref_front, sc.stencil_fail_front, sc.stencil_zpass_front,
                  sc.stencil_zfail_front, depth.stencil_ref_func, vk::StencilFaceFlagBits::eFront);
        emit_face(1, two_sided ? regs.stencil_ref_back : regs.stencil_ref_front,
                  two_sided ? sc.stencil_fail_back : sc.stencil_fail_front,
                  two_sided ? sc.stencil_zpass_back : sc.stencil_zpass_front,
                  two_sided ? sc.stencil_zfail_back : sc.stencil_zfail_front,
                  two_sided ? depth.stencil_bf_func : depth.stencil_ref_func,
                  vk::StencilFaceFlagBits::eBack);
        state.has_stencil_values = true;
    }

    if (!valid || std::memcmp(state.blend_constants.data(), &regs.blend_constants[0],
                              sizeof(state.blend_constants)) != 0) {
        cmd.setBlendConstants(&regs.blend_constants[0]);
        std::memcpy(state.blend_constants.data(), &regs.blend_constants[0],
                    sizeof(state.blend_constants));
    }

    const float lw = regs.line_control.Width();
    if (!valid || std::bit_cast<u32>(lw) != std::bit_cast<u32>(state.line_width)) {
        cmd.setLineWidth(lw);
        state.line_width = lw;
    }

    const auto type = regs.primitive_type;
    if (DynamicTopologyEnabled()) {
        const vk::PrimitiveTopology vk_topo = GcnToVk::PrimitiveType(type);
        if (!valid || vk_topo != state.primitive_topology) {
            cmd.setPrimitiveTopology(vk_topo);
            state.primitive_topology = vk_topo;
        }
    }
    const bool restart = (regs.enable_primitive_restart & 1) != 0 &&
                         (caps.list_restart || !IsListTopology(type)) &&
                         (caps.patch_list_restart || !IsPatchListTopology(type));
    if (!valid || restart != state.primitive_restart) {
        cmd.setPrimitiveRestartEnable(restart);
        state.primitive_restart = restart;
    }

    const bool discard = regs.clipper_control.dx_rasterization_kill;
    if (!valid || discard != state.rasterizer_discard) {
        cmd.setRasterizerDiscardEnable(discard);
        state.rasterizer_discard = discard;
    }

    const vk::CullModeFlags cull = GcnToVk::IsPrimitiveCulled(type)
                                       ? GcnToVk::CullMode(regs.polygon_control.CullingMode())
                                       : vk::CullModeFlagBits::eNone;
    if (!valid || cull != state.cull_mode) {
        cmd.setCullMode(cull);
        state.cull_mode = cull;
    }

    const vk::FrontFace front_face = GcnToVk::FrontFace(regs.polygon_control.front_face);
    if (!valid || front_face != state.front_face) {
        cmd.setFrontFace(front_face);
        state.front_face = front_face;
    }

    if (caps.color_write_mask && write_masks != nullptr) {
        if (!valid || !state.has_write_masks ||
            std::memcmp(state.write_masks.data(), write_masks, sizeof(state.write_masks)) != 0) {
            cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, write_masks);
            std::memcpy(state.write_masks.data(), write_masks, sizeof(state.write_masks));
            state.has_write_masks = true;
        }
    }

    if (StaticsExtEnabled()) {
        const bool depth_clip = regs.clipper_control.ZclipEnable();
        if (caps.dynamic_depth_clip_enable && (!valid || depth_clip != state.depth_clip_enable)) {
            cmd.setDepthClipEnableEXT(depth_clip);
            state.depth_clip_enable = depth_clip;
        }
        const bool neg_one_to_one =
            regs.clipper_control.clip_space == Gcn::ClipSpace::MinusWToW;
        if (caps.dynamic_depth_clip_negative_one_to_one &&
            (!valid || neg_one_to_one != state.depth_clip_negative_one_to_one)) {
            cmd.setDepthClipNegativeOneToOneEXT(neg_one_to_one);
            state.depth_clip_negative_one_to_one = neg_one_to_one;
        }
        const bool depth_clamp = !regs.depth_render_override.disable_viewport_clamp &&
                                 (!depth_clip || caps.depth_clip_enable);
        if (caps.dynamic_depth_clamp_enable && (!valid || depth_clamp != state.depth_clamp_enable)) {
            cmd.setDepthClampEnableEXT(depth_clamp);
            state.depth_clamp_enable = depth_clamp;
        }
    }

    if (caps.dynamic_vertex_input && emit_empty_vertex_input &&
        state.vertex_input_mode != EmittedDynamicState::VertexInputMode::Empty) {
        cmd.setVertexInputEXT({}, {});
        state.vertex_input_mode = EmittedDynamicState::VertexInputMode::Empty;
    }

    state.valid = true;
}

bool BuildHwVertexInput(std::span<const WitnessAttribute> attributes,
                        std::span<const Gcn::Buffer> sharps, u32 rate0, u32 rate1,
                        u32 max_vertex_stride, HwVertexInputDesc& out) noexcept {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    if (attributes.size() != sharps.size() || attributes.size() > kMaxHwVertexAttributes) {
        return false;
    }
    out.count = u32(attributes.size());
    for (u32 i = 0; i < out.count; ++i) {
        const WitnessAttribute& attr = attributes[i];
        const Gcn::Buffer& sharp = sharps[i];
        if (attr.semantic != i) {
            return false;
        }
        const vk::Format format =
            GcnToVk::TrySurfaceFormat(sharp.GetDataFmt(), sharp.GetNumberFmt());
        if (format == vk::Format::eUndefined) {
            return false;
        }
        const u32 stride = sharp.GetStride();
        if (stride > max_vertex_stride) {
            return false;
        }
        vk::VertexInputRate input_rate = vk::VertexInputRate::eVertex;
        u32 divisor = 1;
        switch (InstanceIdType(attr.instance_data)) {
        case InstanceIdType::None:
            input_rate = vk::VertexInputRate::eVertex;
            divisor = 1;
            break;
        case InstanceIdType::OverStepRate0:
            input_rate = vk::VertexInputRate::eInstance;
            divisor = rate0;
            break;
        case InstanceIdType::OverStepRate1:
            input_rate = vk::VertexInputRate::eInstance;
            divisor = rate1;
            break;
        case InstanceIdType::Plain:
            input_rate = vk::VertexInputRate::eInstance;
            divisor = 1;
            break;
        default:
            return false;
        }
        if (divisor == 0) {
            return false;
        }
        const u64 size =
            stride == 0 ? u64(sharp.num_records) : u64(stride) * u64(sharp.num_records);
        if (size > kMaxHwVertexBufferBytes) {
            return false;
        }
        const u64 va = sharp.base_address;
        if (va != 0 && size != 0 && size > ~u64{0} - va) {
            return false;
        }
        out.attrs[i] = vk::VertexInputAttributeDescription2EXT{
            .location = attr.semantic,
            .binding = attr.semantic,
            .format = format,
            .offset = 0,
        };
        out.bindings[i] = vk::VertexInputBindingDescription2EXT{
            .binding = attr.semantic,
            .stride = stride,
            .inputRate = input_rate,
            .divisor = divisor,
        };
        out.vas[i] = (va != 0 && size != 0) ? va : 0;
        out.sizes[i] = (va != 0 && size != 0) ? size : 0;
    }
    return true;
}

} // namespace Vulkan::GameVkDirect
