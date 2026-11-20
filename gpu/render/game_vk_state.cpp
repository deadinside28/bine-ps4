// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_state.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <tuple>

#include "gcn/regs_targets.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_rendering_formats.h"
#include "vulkan/instance.h"

namespace Vulkan::GameVkDirect {
namespace {

constexpr u64 kMix = 0x9E3779B97F4A7C15ull;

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

u64 HashStatics(const Gcn::Regs& regs, u32 prim_topology, bool formats) noexcept {
    u64 hash = Mix(kMix, 0x47414D45564B4449ull); // "GAMEVKDI"
    hash = Mix(hash, regs.stage_enable.raw);
    hash = Mix(hash, u64(regs.vs_program.Address<u64>()));
    hash = Mix(hash, u64(regs.ps_program.Address<u64>()));
    hash = Mix(hash, prim_topology);
    hash = Mix(hash, u64(regs.polygon_control.PolyMode()));
    hash = Mix(hash, u64(regs.polygon_control.provoking_vtx_last));
    hash = Mix(hash, u64(regs.clipper_control.clip_space));
    hash = Mix(hash, regs.clipper_control.ZclipEnable() ? 1u : 0u);
    hash = Mix(hash, regs.depth_render_override.disable_viewport_clamp ? 1u : 0u);
    hash = Mix(hash, u64(regs.color_control.rop3));
    hash = Mix(hash, regs.color_control.degamma_enable ? 1u : 0u);
    hash = Mix(hash, regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable ? 0u
                                                                                          : 1u);
    hash = Mix(hash, u64(regs.ls_hs_config.hs_input_control_points));
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        hash = Mix(hash, regs.reg_array[RegWord(regs, regs.blend_control[i])]);
    }
    if (!formats) {
        return hash;
    }
    hash = Mix(hash, regs.color_target_mask.raw);
    hash = Mix(hash, regs.color_shader_mask.raw);
    hash = Mix(hash, regs.color_export_format.raw);
    hash = Mix(hash, regs.reg_array[0xA1C4]); // SPI_SHADER_Z_FORMAT
    hash = Mix(hash, regs.reg_array[0xA203]); // DB_SHADER_CONTROL
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const bool bound = !color_disabled && regs.color_buffers[i] &&
                           regs.color_target_mask.GetMask(i) != 0;
        hash = HashColorFormat(hash, regs.color_buffers[i], bound);
    }
    const Gcn::DepthBuffer& db = regs.depth_buffer;
    hash = Mix(hash, db.DepthValid() ? u64(regs.reg_array[RegWord(regs, db.z_info)]) : 0ull);
    hash = Mix(hash, db.StencilValid() ? u64(regs.reg_array[RegWord(regs, db.stencil_info)])
                                       : 0ull);
    hash = Mix(hash, db.DepthValid() || db.StencilValid() ? u64(db.NumSamples()) : 1ull);
    hash = Mix(hash, u64(regs.color_control.mode));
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

void CaptureRegSnapshot(const Gcn::Regs& regs, PipelineRegSnapshot& out) noexcept {
    u32 slot = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            out.words[slot++] = regs.reg_array[word];
        }
    }
}

void ApplyRegSnapshot(const PipelineRegSnapshot& snap, Gcn::Regs& dst) noexcept {
    u32 slot = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            dst.reg_array[word] = snap.words[slot++];
        }
    }
}

bool SnapshotMatchesWrittenStatics(const PipelineRegSnapshot& snap, const Gcn::Regs& shadow,
                                   std::span<const u64> written,
                                   u32 written_words) noexcept {
    if (written.empty()) {
        return true;
    }
    const auto writes = [&](u32 word) {
        return word < written_words && (written[word / 64] & (u64{1} << (word % 64))) != 0;
    };
    const auto same = [&](u32 word) {
        return !writes(word) || shadow.reg_array[word] == SnapshotWord(snap, word);
    };
    // The non-address words HashStatics consumes whole.
    static constexpr std::array<u32, 12> kStaticWords{{
        0xA2D5, // VGT_SHADER_STAGES_EN
        0xC242, // VGT_PRIMITIVE_TYPE
        0xA205, // PA_SU_SC_MODE_CNTL
        0xA204, // PA_CL_CLIP_CNTL
        0xA203, // DB_SHADER_CONTROL
        0xA003, // DB_RENDER_OVERRIDE
        0xA202, // CB_COLOR_CONTROL
        0xA2D6, // VGT_LS_HS_CONFIG
        0xA08E, // CB_TARGET_MASK
        0xA08F, // CB_SHADER_MASK
        0xA1C4, // SPI_SHADER_Z_FORMAT
        0xA1C5, // SPI_SHADER_COL_FORMAT
    }};
    for (const u32 word : kStaticWords) {
        if (!same(word)) {
            return false;
        }
    }
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        if (!same(0xA1E0 + i)) { // CB_BLEND<i>_CONTROL
            return false;
        }
    }
    const u32 snap_color_control = SnapshotWord(snap, 0xA202);
    const bool snap_color_disabled = ((snap_color_control >> 4) & 0x7) == 0; // Disable
    const u32 snap_target_mask = SnapshotWord(snap, 0xA08E);
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const u32 base = 0xA318 + i * 15; // one CB_COLOR<i> block
        const u32 snap_base = SnapshotWord(snap, base);
        const u32 snap_info = SnapshotWord(snap, base + 4);
        const bool snap_bound =
            snap_base != 0 && ((snap_info >> kColorInfoFormatShift) & kColorInfoFormatMask) != 0;
        if (!same(base + 4)) { // info: format, number type, swizzle, blend bypass
            return false;
        }
        // attrib carries the fragment/sample counts; formats are part of the pipeline.
        if (writes(base + 5) && snap_bound && bool(shadow.color_buffers[i]) &&
            shadow.reg_array[base + 5] != SnapshotWord(snap, base + 5)) {
            return false;
        }
        // A written base address changes only `bound`: the address itself is inherited state.
        if (writes(base) && !snap_color_disabled &&
            ((snap_target_mask >> (i * 4)) & 0xF) != 0 &&
            (shadow.color_buffers[i].base_address != 0) != (snap_base != 0)) {
            return false;
        }
    }
    if (!same(0xA010) || !same(0xA011)) { // DB_Z_INFO, DB_STENCIL_INFO
        return false;
    }
    // DepthValid/StencilValid require a non-zero read base; the address is inherited state.
    if (writes(0xA012) && (shadow.depth_buffer.z_read_base != 0) !=
                              (SnapshotWord(snap, 0xA012) != 0)) {
        return false;
    }
    if (writes(0xA013) && (shadow.depth_buffer.stencil_read_base != 0) !=
                              (SnapshotWord(snap, 0xA013) != 0)) {
        return false;
    }
    return true;
}

u64 HashGamePipelineStaticState(const Gcn::Regs& regs, u32 prim_topology) noexcept {
    return HashStatics(regs, prim_topology, true);
}

u64 HashGamePipelineStaticStateNoFormats(const Gcn::Regs& regs, u32 prim_topology) noexcept {
    return HashStatics(regs, prim_topology, false);
}

u64 HashInheritedPassState(const Gcn::Regs& regs) noexcept {
    u64 hash = Mix(kMix, 0x494E4845524954ull); // "INHERIT"
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    hash = Mix(hash, regs.color_target_mask.raw);
    hash = Mix(hash, regs.color_shader_mask.raw);
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const Gcn::ColorBuffer& cb = regs.color_buffers[i];
        const bool bound =
            !color_disabled && cb && regs.color_target_mask.GetMask(i) != 0;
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

u64 HashDynamicBaseState(const Gcn::Regs& regs) noexcept {
    u64 hash = Mix(kMix, 0x44594E414D4943ull); // "DYNamic"
    // Only the state EmitDynamicState and FillPassTransform actually read: disabled registers
    // and fields Vulkan ignores must not force a re-emit (or a span reject).
    const auto& ctl = regs.viewport_control;
    hash = Mix(hash, u64(ctl.xscale_enable ? 1u : 0u) | (ctl.xoffset_enable ? 2u : 0u) |
                         (ctl.yscale_enable ? 4u : 0u) | (ctl.yoffset_enable ? 8u : 0u) |
                         (ctl.zscale_enable ? 16u : 0u) | (ctl.zoffset_enable ? 32u : 0u));
    hash = Mix(hash, regs.clipper_control.dx_rasterization_kill ? 1u : 0u);
    hash = Mix(hash, u64(regs.clipper_control.clip_space));
    hash = Mix(hash, regs.IsClipDisabled() ? 1u : 0u);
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
                             (u64(u32(depth.stencil_ref_func)) << 8));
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
    for (const float c : regs.blend_constants) {
        hash = Mix(hash, std::bit_cast<u32>(c));
    }
    hash = Mix(hash, std::bit_cast<u32>(regs.line_control.Width()));
    hash = Mix(hash, (regs.enable_primitive_restart & 1) != 0 ? 1u : 0u);
    hash = Mix(hash, u64(regs.primitive_type));
    hash = Mix(hash, GcnToVk::IsPrimitiveCulled(regs.primitive_type)
                         ? u64(regs.polygon_control.CullingMode())
                         : ~0ull);
    hash = Mix(hash, u64(regs.polygon_control.front_face));
    return hash;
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
                          PipelineRenderingFormats& out, bool* out_invalid) noexcept {
    return BuildFormatsFromRegsImpl(instance, regs, out, out_invalid);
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

void EmitDynamicState(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                      const float target_scale[2], const DynamicDeviceCaps& caps,
                      const vk::ColorComponentFlags* write_masks) noexcept {
    const Gcn::Scissor combined = CombinedScissor(regs);
    const auto& ctl = regs.viewport_control;
    const bool scaled = target_scale[0] != 1.0f || target_scale[1] != 1.0f;
    std::array<vk::Viewport, Gcn::NUM_VIEWPORTS> viewports{};
    std::array<vk::Rect2D, Gcn::NUM_VIEWPORTS> scissors{};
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
        if (scaled) {
            const auto scale = [](s32 v, float f) { return s32(std::lround(float(v) * f)); };
            const s32 x0 = scale(scissor.top_left_x, target_scale[0]);
            const s32 y0 = scale(scissor.top_left_y, target_scale[1]);
            const s32 x1 = scale(scissor.top_left_x + s32(scissor.GetWidth()), target_scale[0]);
            const s32 y1 = scale(scissor.top_left_y + s32(scissor.GetHeight()), target_scale[1]);
            scissors[count] =
                vk::Rect2D{.offset = {x0, y0},
                           .extent = {u32(std::max(x1 - x0, 0)), u32(std::max(y1 - y0, 0))}};
        } else {
            scissors[count] =
                vk::Rect2D{.offset = {scissor.top_left_x, scissor.top_left_y},
                           .extent = {scissor.GetWidth(), scissor.GetHeight()}};
        }
        ++count;
    }
    if (count == 0) {
        viewports[0] = vk::Viewport{.x = -1.0f, .y = -1.0f, .width = 1.0f, .height = 1.0f,
                                    .minDepth = 0.0f, .maxDepth = 1.0f};
        scissors[0] = vk::Rect2D{.offset = {0, 0}, .extent = {1, 1}};
        count = 1;
    }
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
                             Gcn::StencilFunc zpass, Gcn::StencilFunc zfail, auto face) {
            cmd.setStencilOp(face, GcnToVk::StencilOp(fail), GcnToVk::StencilOp(zpass),
                             GcnToVk::StencilOp(zfail), GcnToVk::CompareOp(depth.stencil_ref_func));
            const bool op = UsesOpValue(fail, zpass, zfail);
            cmd.setStencilReference(face, StencilReference(op, depth.stencil_ref_func, ref));
            cmd.setStencilWriteMask(face, regs.depth_render_control.stencil_clear_enable
                                              ? 0u
                                              : ref.stencil_write_mask);
            cmd.setStencilCompareMask(face, ref.stencil_mask);
        };
        ops(regs.stencil_ref_front, sc.stencil_fail_front, sc.stencil_zpass_front,
            sc.stencil_zfail_front, vk::StencilFaceFlagBits::eFront);
        ops(two_sided ? regs.stencil_ref_back : regs.stencil_ref_front,
            two_sided ? sc.stencil_fail_back : sc.stencil_fail_front,
            two_sided ? sc.stencil_zpass_back : sc.stencil_zpass_front,
            two_sided ? sc.stencil_zfail_back : sc.stencil_zfail_front,
            vk::StencilFaceFlagBits::eBack);
    }
    cmd.setBlendConstants(&regs.blend_constants[0]);
    cmd.setLineWidth(regs.line_control.Width());
    const auto type = regs.primitive_type;
    const bool restart = (regs.enable_primitive_restart & 1) != 0 &&
                         (caps.list_restart || !IsListTopology(type)) &&
                         (caps.patch_list_restart || !IsPatchListTopology(type));
    cmd.setPrimitiveRestartEnable(restart);
    cmd.setRasterizerDiscardEnable(regs.clipper_control.dx_rasterization_kill);
    cmd.setCullMode(GcnToVk::IsPrimitiveCulled(type)
                        ? GcnToVk::CullMode(regs.polygon_control.CullingMode())
                        : vk::CullModeFlagBits::eNone);
    cmd.setFrontFace(GcnToVk::FrontFace(regs.polygon_control.front_face));
    if (caps.color_write_mask && write_masks != nullptr) {
        cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, write_masks);
    }
    if (caps.dynamic_vertex_input) {
        // Every pipeline GameVkDirect records declares no fixed-function vertex input (it pulls
        // its attributes or has no fetch shader); dynamic state may not stay unset between a
        // pipeline bind and the draw (VUID-vkCmdDraw-None-04914 / -Input-07939).
        cmd.setVertexInputEXT({}, {});
    }
}

} // namespace Vulkan::GameVkDirect
