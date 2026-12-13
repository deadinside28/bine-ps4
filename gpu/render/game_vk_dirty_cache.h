// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Pure C++23 helpers for per-stream dirty-bit tracking (DirtyFlags / kRegDirtyInfoTable /
// UdDependencyMasks), pre-packed ReadyGpuPrepInput / HostRowIndices templates, occlusion
// coalescing, and canonical pipeline primitive-topology folding. Kept free of Vulkan headers
// so CPU unit tests compile directly.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/game_vk_state.h"
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {

/// Canonicalizes `Gcn::PrimitiveType` into Vulkan 1.3 topology classes when
/// `BB_DYNAMIC_PRIMITIVE_TOPOLOGY=1` is active and no geometry/tessellation stage is enabled.
/// Patch/rect/quad topologies are preserved verbatim because `QuadList` and `RectList` synthesize
/// specialized patch/tessellation stages in `pipeline_key.cpp`, and `LineLoop` is kept distinct
/// because `GcnToVk::PrimitiveType` only lowers `LineList` and `LineStrip`.
[[nodiscard]] constexpr Gcn::PrimitiveType CanonicalPipelinePrimType(
    Gcn::PrimitiveType type, bool dynamic_topology_enabled,
    bool has_aux_stages = false) noexcept {
    if (!dynamic_topology_enabled || has_aux_stages) {
        return type;
    }
    switch (type) {
    case Gcn::PrimitiveType::TriangleList:
    case Gcn::PrimitiveType::TriangleStrip:
    case Gcn::PrimitiveType::TriangleFan:
    case Gcn::PrimitiveType::Polygon:
        return Gcn::PrimitiveType::TriangleList;
    case Gcn::PrimitiveType::LineList:
    case Gcn::PrimitiveType::LineStrip:
        return Gcn::PrimitiveType::LineList;
    case Gcn::PrimitiveType::AdjLineList:
    case Gcn::PrimitiveType::AdjLineStrip:
        return Gcn::PrimitiveType::AdjLineList;
    case Gcn::PrimitiveType::AdjTriangleList:
    case Gcn::PrimitiveType::AdjTriangleStrip:
        return Gcn::PrimitiveType::AdjTriangleList;
    default:
        return type;
    }
}

/// Returns true when switching `old_prim -> new_prim` stays inside the same Vulkan 1.3 topology
/// class under `BB_DYNAMIC_PRIMITIVE_TOPOLOGY` (so neither `VkPipeline` nor `static_regs_version`
/// changes).
[[nodiscard]] constexpr bool IsIntraClassPrimSwitch(Gcn::PrimitiveType old_prim,
                                                    Gcn::PrimitiveType new_prim,
                                                    bool dynamic_topology_enabled,
                                                    bool has_aux_stages = false) noexcept {
    return CanonicalPipelinePrimType(old_prim, dynamic_topology_enabled, has_aux_stages) ==
           CanonicalPipelinePrimType(new_prim, dynamic_topology_enabled, has_aux_stages);
}

/// Computes live 4-bit RGBA write masks per MRT (`0..7`) directly from `regs` (`CB_TARGET_MASK`,
/// `CB_COLOR_CONTROL`, `CB_COLORi_INFO` swizzle), `mrt_mask`, and `motion_vectors`. Matches
/// `PipelineCache::RefreshGraphicsKey` + `PipelineStore::FillMotionTarget` bit-for-bit without
/// needing a separate `VkPipeline` per `CB_TARGET_MASK` value when `VK_EXT_extended_dynamic_state3`
/// `colorWriteMask` is active.
[[nodiscard]] inline std::array<u8, Gcn::NUM_COLOR_BUFFERS> ComputeDynamicColorWriteMasks(
    const Gcn::Regs& regs, u32 mrt_mask, bool motion_vectors,
    bool keep_tmask_zero = true) noexcept {
    std::array<u8, Gcn::NUM_COLOR_BUFFERS> out{};
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if ((mrt_mask & (1u << cb)) == 0u) {
            continue;
        }
        const auto& col_buf = regs.color_buffers[cb];
        const u8 raw_mask = regs.color_target_mask.GetMask(cb);
        if (color_disabled || !col_buf || (!keep_tmask_zero && raw_mask == 0u)) {
            continue;
        }
        out[cb] = col_buf.Swizzle().ApplyMask(raw_mask);
    }
    if (motion_vectors) {
        // Motion-vector MRT7 (`R32G32_UINT`, `Shader::MotionVectors::Output == 7`) always writes R|G.
        out[Gcn::NUM_COLOR_BUFFERS - 1] = 0x3u;
    }
    return out;
}

/// One occlusion `EVENT_WRITE` (`ZPASS_DONE` / `PIXEL_PIPE_STAT_DUMP`) captured inside a continuing
/// secondary command buffer (`BB_GAME_VK_DIRECT_SPAN_OCCLUSION`). `segments_ended` names how many
/// intra-span query slots in `RecordedSpan::occlusion_query_slots` ended strictly before this event.
struct SpanOcclusionEventRecord {
    u64 address = 0;
    u32 segments_ended = 0;
};

[[nodiscard]] constexpr bool StencilFaceWrites(const Gcn::StencilRefMask& ref,
                                               Gcn::StencilFunc fail, Gcn::StencilFunc zpass,
                                               Gcn::StencilFunc zfail) noexcept {
    return ref.stencil_write_mask != 0u &&
           (fail != Gcn::StencilFunc::Keep || zpass != Gcn::StencilFunc::Keep ||
            zfail != Gcn::StencilFunc::Keep);
}

/// True only when stencil testing is active on a valid stencil buffer, not in clear mode, and at
/// least one active face has a non-zero `stencil_write_mask` with a modifying `StencilFunc`
/// (matching Vulkan `VUID-vkCmdDrawIndexed-stencilWriteMask-06887` read-only layout rules).
[[nodiscard]] constexpr bool EffectiveStencilWrites(const Gcn::Regs& regs) noexcept {
    if (!regs.depth_control.stencil_enable || !regs.depth_buffer.StencilValid() ||
        regs.depth_render_control.stencil_clear_enable) {
        return false;
    }
    const auto& sc = regs.stencil_control;
    if (StencilFaceWrites(regs.stencil_ref_front, sc.stencil_fail_front, sc.stencil_zpass_front,
                          sc.stencil_zfail_front)) {
        return true;
    }
    return regs.depth_control.backface_enable &&
           StencilFaceWrites(regs.stencil_ref_back, sc.stencil_fail_back, sc.stencil_zpass_back,
                             sc.stencil_zfail_back);
}

/// Pure C++23 state machine for coalescing `ZPASS_DONE` / `PIXEL_PIPE_STAT_DUMP` occlusion events
/// inside a single `VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT` secondary command buffer
/// without splitting the secondary buffer or violating Vulkan query VUIDs:
/// - `VUID-vkCmdBeginQuery-queryPool-01922`: at most 1 occlusion query segment is active at a time;
///   any active segment is ended before a new one begins.
/// - `VUID-vkEndCommandBuffer-None-00061`: `FinalizeBeforeEnd` closes any still-active segment
///   before `vkEndCommandBuffer` on the secondary.
/// - Lazy per-draw segment emission: events arriving before the next accepted draw stay in
///   `pending_events` until `PrepareBeforeDraw` or `CommitEventAfterDraws`, so rejected draws or
///   trailing span-breaking packets never leave dangling query commands in the secondary.
struct SpanOcclusionCoalescer {
    static constexpr std::size_t kMaxOpenIntervals = 256;
    static constexpr std::size_t kMaxEventsPerSpan = 256;

    std::array<u64, kMaxEventsPerSpan> pending_events{};
    u32 pending_count = 0;

    std::array<u64, kMaxOpenIntervals> open_intervals{};
    u32 open_count = 0;
    bool intervals_all = false;

    bool segment_active = false;
    u32 active_slot = 0;
    u32 ended_segments = 0;
    bool covers_all_draws = true;
    bool any_event_committed = false;

    void Reset() noexcept {
        pending_count = 0;
        open_count = 0;
        intervals_all = false;
        segment_active = false;
        active_slot = 0;
        ended_segments = 0;
        covers_all_draws = true;
        any_event_committed = false;
    }

    [[nodiscard]] bool CanAcceptEvent() const noexcept {
        return pending_count < kMaxEventsPerSpan;
    }

    void QueueEvent(u64 address) noexcept {
        if (pending_count < kMaxEventsPerSpan) {
            pending_events[pending_count++] = address;
        }
    }

    void DiscardPending() noexcept {
        pending_count = 0;
    }

    [[nodiscard]] bool Counting() const noexcept {
        return intervals_all || open_count != 0;
    }

    void NoteInterval(u64 address) noexcept {
        if (intervals_all) {
            return;
        }
        if ((address & 0xFull) == 0ull && open_count < kMaxOpenIntervals) {
            open_intervals[open_count++] = address;
            return;
        }
        if ((address & 0xFull) == 8ull) {
            const u64 begin_addr = address - 8ull;
            for (u32 i = 0; i < open_count; ++i) {
                if (open_intervals[i] == begin_addr) {
                    for (u32 j = i + 1; j < open_count; ++j) {
                        open_intervals[j - 1] = open_intervals[j];
                    }
                    --open_count;
                    return;
                }
            }
        }
        // Unpaired event (e.g. end whose begin happened in an earlier span, or custom layout):
        // count all subsequent segments in this span so the GPU running total stays exact.
        intervals_all = true;
        open_count = 0;
    }

    template <typename RecordEventFn, typename EmitEndFn>
    void FlushPendingEvents(RecordEventFn&& record_ev, EmitEndFn&& emit_end) {
        if (pending_count == 0) {
            return;
        }
        if (segment_active) {
            emit_end(active_slot);
            segment_active = false;
            ++ended_segments;
        }
        for (u32 i = 0; i < pending_count; ++i) {
            const u64 addr = pending_events[i];
            record_ev(SpanOcclusionEventRecord{addr, ended_segments});
            NoteInterval(addr);
            any_event_committed = true;
        }
        pending_count = 0;
    }

    /// Called right before emitting draw `draw_idx` (`0`-based within the span) into the secondary.
    /// Returns false only if a query needs to begin and `alloc_slot(out_slot)` runs out of slots.
    template <typename AllocSlotFn, typename RecordEventFn, typename EmitBeginFn, typename EmitEndFn>
    [[nodiscard]] bool PrepareBeforeDraw(u32 draw_idx, AllocSlotFn&& alloc_slot,
                                         RecordEventFn&& record_ev, EmitBeginFn&& emit_begin,
                                         EmitEndFn&& emit_end) {
        FlushPendingEvents(record_ev, emit_end);
        if (Counting()) {
            if (!segment_active) {
                u32 new_slot = 0;
                if (!alloc_slot(new_slot)) {
                    return false;
                }
                emit_begin(new_slot);
                segment_active = true;
                active_slot = new_slot;
            }
        } else {
            (void)draw_idx;
            covers_all_draws = false;
        }
        return true;
    }

    /// Commits an occlusion `EVENT_WRITE` immediately after `>= 1` accepted draws in an open
    /// secondary so even a trailing `ZPASS_DONE(end)` at the end of a pass is absorbed into the
    /// span without needing another draw after it.
    template <typename RecordEventFn, typename EmitEndFn>
    void CommitEventAfterDraws(u64 address, RecordEventFn&& record_ev, EmitEndFn&& emit_end) {
        FlushPendingEvents(record_ev, emit_end);
        if (segment_active) {
            emit_end(active_slot);
            segment_active = false;
            ++ended_segments;
        }
        record_ev(SpanOcclusionEventRecord{address, ended_segments});
        NoteInterval(address);
        any_event_committed = true;
    }

    /// Ensures `VUID-vkEndCommandBuffer-None-00061` right before `cmd.end()` on the secondary:
    /// any intra-span query segment still active at span close is ended cleanly.
    template <typename EmitEndFn>
    void FinalizeBeforeEnd(EmitEndFn&& emit_end) {
        pending_count = 0;
        if (segment_active) {
            emit_end(active_slot);
            segment_active = false;
            ++ended_segments;
        }
    }
};

/// Pre-packed host descriptor index words + immutable plan metadata cached inside `DrawCache::Entry`
/// (`BB_GAME_VK_DIRECT_PREP_ROW_CACHE`). Eliminates per-draw `ResolveStagePrograms`, 192-byte
/// `aux_ud` zeroing on single-stage draws, and 16..40 scalar u16 shift-OR loops on `DrawCache` hits.
struct CachedPrepRowTemplate {
    static constexpr u32 kInputMultistageBit = Shader::AbiV2::ReadyGpuPrepInputMultistage;

    bool valid = false;
    bool multistage = false;
    u32 plan_id = 0;
    u32 twin_plan_id = 0;
    u32 base_flags = 0;
    std::array<u32, Shader::AbiV2::ReadyIndexWords> packed_image_index{};
    std::array<u32, Shader::AbiV2::ReadyIndexWords> packed_sampler_index{};
    std::array<u32, Shader::AbiV2::ReadyPsExtIndexWords> packed_ps_image_index_ext{};
    std::array<u32, Shader::AbiV2::ReadyPsExtIndexWords> packed_ps_sampler_index_ext{};
    std::array<std::array<u32, 4>, Shader::AbiV2::ReadyAuxStageCount> packed_aux_image_index{};
    std::array<std::array<u32, 4>, Shader::AbiV2::ReadyAuxStageCount> packed_aux_sampler_index{};

    void Build(u32 in_plan_id, u32 in_twin_plan_id, bool in_multistage,
               std::span<const u16, 16> images, std::span<const u16, 16> samplers,
               const std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageImages>,
                                Shader::AbiV2::ReadyAuxStageCount>& aux_images,
               const std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageSamplers>,
                                Shader::AbiV2::ReadyAuxStageCount>& aux_samplers,
               std::span<const u16> ps_images_ext = {},
               std::span<const u16> ps_samplers_ext = {}) noexcept {
        plan_id = in_plan_id;
        twin_plan_id = in_twin_plan_id;
        multistage = in_multistage;
        base_flags = in_multistage ? kInputMultistageBit : 0u;
        for (u32 i = 0; i < packed_image_index.size(); ++i) {
            packed_image_index[i] = u32(images[i * 2]) | (u32(images[i * 2 + 1]) << 16);
            packed_sampler_index[i] = u32(samplers[i * 2]) | (u32(samplers[i * 2 + 1]) << 16);
        }
        if (ps_images_ext.size() == 8 && ps_samplers_ext.size() == 8) {
            for (u32 i = 0; i < packed_ps_image_index_ext.size(); ++i) {
                packed_ps_image_index_ext[i] =
                    u32(ps_images_ext[i * 2]) | (u32(ps_images_ext[i * 2 + 1]) << 16);
                packed_ps_sampler_index_ext[i] =
                    u32(ps_samplers_ext[i * 2]) | (u32(ps_samplers_ext[i * 2 + 1]) << 16);
            }
        } else {
            packed_ps_image_index_ext.fill(0xFFFFFFFFu);
            packed_ps_sampler_index_ext.fill(0xFFFFFFFFu);
        }
        if (in_multistage) {
            for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
                for (u32 i = 0; i < 4; ++i) {
                    packed_aux_image_index[a][i] =
                        u32(aux_images[a][i * 2]) | (u32(aux_images[a][i * 2 + 1]) << 16);
                    packed_aux_sampler_index[a][i] =
                        u32(aux_samplers[a][i * 2]) | (u32(aux_samplers[a][i * 2 + 1]) << 16);
                }
            }
        } else {
            for (auto& arr : packed_aux_image_index) {
                arr.fill(0xFFFFFFFFu);
            }
            for (auto& arr : packed_aux_sampler_index) {
                arr.fill(0xFFFFFFFFu);
            }
        }
        valid = true;
    }

    /// Populates `ReadyGpuPrepInput` directly from pre-extracted user-data spans and
    /// cached pipeline metadata without walking `Gcn::Regs` stage selectors.
    void WritePrepInput(Shader::AbiV2::ReadyGpuPrepInput& out, bool use_pulled_twin, u32 slot,
                        u32 table_epoch, u32 table_masks, u32 page_shift, bool zero_unused,
                        std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                        std::span<const u32> hs_ud = {}, std::span<const u32> ds_ud = {},
                        std::span<const u32> gs_ud = {}) const noexcept {
        out.plan_id = use_pulled_twin ? twin_plan_id : plan_id;
        out.flags = base_flags;
        out.table_epoch = table_epoch;
        out.table_masks = table_masks;
        out.page_shift = page_shift;
        out.row_id = slot;
        out.aux_stage_mask = 0;
        out.motion_param = 0;

        const auto copy_ud16 = [](std::span<const u32> src, std::array<u32, 16>& dst) noexcept {
            const std::size_t n = std::min<std::size_t>(src.size(), dst.size());
            if (n != 0) {
                std::memcpy(dst.data(), src.data(), n * sizeof(u32));
            }
            if (n < dst.size()) {
                std::memset(dst.data() + n, 0, (dst.size() - n) * sizeof(u32));
            }
        };

        copy_ud16(vs_ud, out.vs_ud);
        copy_ud16(ps_ud, out.ps_ud);
        if (multistage) {
            copy_ud16(hs_ud, out.aux_ud[Shader::AbiV2::ReadyAuxSlotHull]);
            copy_ud16(ds_ud, out.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain]);
            copy_ud16(gs_ud, out.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry]);
        } else if (zero_unused) {
            std::memset(out.aux_ud.data(), 0, sizeof(out.aux_ud));
        }

        out.ce_override_bda_lo = 0;
        out.ce_override_bda_hi = 0;
        if (zero_unused) {
            out.verify_row_bda_lo = 0;
            out.verify_row_bda_hi = 0;
            constexpr std::size_t kTailEnd =
                offsetof(Shader::AbiV2::ReadyGpuPrepInput, ce_override_bda_hi) + sizeof(u32);
            if constexpr (kTailEnd < sizeof(Shader::AbiV2::ReadyGpuPrepInput)) {
                std::memset(reinterpret_cast<unsigned char*>(&out) + kTailEnd, 0,
                            sizeof(Shader::AbiV2::ReadyGpuPrepInput) - kTailEnd);
            }
        }
    }

    void CopyPackedIndicesTo(
        std::array<u32, Shader::AbiV2::ReadyIndexWords>& dst_images,
        std::array<u32, Shader::AbiV2::ReadyIndexWords>& dst_samplers) const noexcept {
        std::memcpy(dst_images.data(), packed_image_index.data(), sizeof(packed_image_index));
        std::memcpy(dst_samplers.data(), packed_sampler_index.data(), sizeof(packed_sampler_index));
    }

    void CopyPackedPsExtIndicesTo(
        std::array<u32, Shader::AbiV2::ReadyPsExtIndexWords>& dst_images,
        std::array<u32, Shader::AbiV2::ReadyPsExtIndexWords>& dst_samplers) const noexcept {
        std::memcpy(dst_images.data(), packed_ps_image_index_ext.data(),
                    sizeof(packed_ps_image_index_ext));
        std::memcpy(dst_samplers.data(), packed_ps_sampler_index_ext.data(),
                    sizeof(packed_ps_sampler_index_ext));
    }
};


/// Clamped Vulkan-compatible 2D scissor rectangle (`x >= 0`, `y >= 0`,
/// `x + width <= min(max_fb_w, max_vp_w)`, `y + height <= min(max_fb_h, max_vp_h)`).
/// Hardware `Gcn::Regs` registers keep `0x40004000` (`16384x16384`) intact for `CLEAR_STATE`
/// conservation, while this helper clamps at the GCN-to-Vulkan dynamic-state boundary (`P2-5`).
struct ScissorRectBounds {
    s32 x = 0;
    s32 y = 0;
    u32 width = 0;
    u32 height = 0;
};

[[nodiscard]] inline Gcn::Scissor CombinedGcnScissor(const Gcn::Regs& regs,
                                                     s32 viewport_idx = -1) noexcept {
    const bool use_offset = !regs.window_scissor.window_offset_disable;
    const s16 off_x = use_offset ? regs.window_offset.window_x_offset : s16{0};
    const s16 off_y = use_offset ? regs.window_offset.window_y_offset : s16{0};
    const auto tl = [](s16 screen, s16 window, s16 generic, s16 woff) noexcept {
        return std::max({screen, s16(window + woff), s16(generic + woff)});
    };
    const auto br = [](s16 screen, s16 window, s16 generic, s16 woff) noexcept {
        return std::min({screen, s16(window + woff), s16(generic + woff)});
    };
    Gcn::Scissor sc{};
    sc.top_left_x = tl(regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
                       s16(regs.generic_scissor.top_left_x), off_x);
    sc.top_left_y = tl(regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
                       s16(regs.generic_scissor.top_left_y), off_y);
    sc.bottom_right_x = br(regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
                           regs.generic_scissor.bottom_right_x, off_x);
    sc.bottom_right_y = br(regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
                           regs.generic_scissor.bottom_right_y, off_y);
    if (viewport_idx >= 0 && u32(viewport_idx) < Gcn::NUM_VIEWPORTS &&
        regs.mode_control.vport_scissor_enable) {
        const auto& own = regs.viewport_scissors[viewport_idx];
        sc.top_left_x = std::max(sc.top_left_x, s16(own.top_left_x));
        sc.top_left_y = std::max(sc.top_left_y, s16(own.top_left_y));
        sc.bottom_right_x = std::min(Gcn::Scissor::Clamp(sc.bottom_right_x), own.bottom_right_x);
        sc.bottom_right_y = std::min(Gcn::Scissor::Clamp(sc.bottom_right_y), own.bottom_right_y);
    }
    return sc;
}

[[nodiscard]] inline ScissorRectBounds ComputeClampedScissorBounds(
    const Gcn::Scissor& scissor, const float target_scale[2], u32 max_fb_width, u32 max_fb_height,
    u32 max_vp_width = 0, u32 max_vp_height = 0) noexcept {
    u32 limit_w = max_fb_width != 0u ? max_fb_width : 16384u;
    u32 limit_h = max_fb_height != 0u ? max_fb_height : 16384u;
    if (max_vp_width != 0u) {
        limit_w = std::min(limit_w, max_vp_width);
    }
    if (max_vp_height != 0u) {
        limit_h = std::min(limit_h, max_vp_height);
    }
    const s32 max_x = static_cast<s32>(std::min<u64>(limit_w, 0x7FFFFFFFull));
    const s32 max_y = static_cast<s32>(std::min<u64>(limit_h, 0x7FFFFFFFull));

    const s32 raw_x0 = static_cast<s32>(Gcn::Scissor::Clamp(scissor.top_left_x));
    const s32 raw_y0 = static_cast<s32>(Gcn::Scissor::Clamp(scissor.top_left_y));
    const s32 raw_x1 = std::max(raw_x0, static_cast<s32>(Gcn::Scissor::Clamp(scissor.bottom_right_x)));
    const s32 raw_y1 = std::max(raw_y0, static_cast<s32>(Gcn::Scissor::Clamp(scissor.bottom_right_y)));

    s32 x0 = raw_x0;
    s32 y0 = raw_y0;
    s32 x1 = raw_x1;
    s32 y1 = raw_y1;
    if (target_scale != nullptr && (target_scale[0] != 1.0f || target_scale[1] != 1.0f)) {
        const auto scale_coord = [](s32 coord, float factor) noexcept {
            return static_cast<s32>(std::lround(static_cast<double>(coord) * static_cast<double>(factor)));
        };
        x0 = scale_coord(raw_x0, target_scale[0]);
        y0 = scale_coord(raw_y0, target_scale[1]);
        x1 = scale_coord(raw_x1, target_scale[0]);
        y1 = scale_coord(raw_y1, target_scale[1]);
    }

    const s32 cx0 = std::clamp<s32>(x0, 0, max_x);
    const s32 cy0 = std::clamp<s32>(y0, 0, max_y);
    const s32 cx1 = std::clamp<s32>(x1, cx0, max_x);
    const s32 cy1 = std::clamp<s32>(y1, cy0, max_y);
    return ScissorRectBounds{
        .x = cx0,
        .y = cy0,
        .width = static_cast<u32>(cx1 - cx0),
        .height = static_cast<u32>(cy1 - cy0),
    };
}

/// Dirty-state bitmask accumulated on DcbStream / HookDirectStream between draws.
/// VS and PS user-data slots are tracked at 1-slot granularity (dirty_vs_ud_slots /
/// dirty_ps_ud_slots) so changing a flat/BDA CBV slot does not invalidate material identity.
namespace DirtyFlags {
inline constexpr u32 kNone        = 0u;
inline constexpr u32 kPrograms    = 1u << 0; ///< SPI_SHADER_PGM_LO/HI/RSRC*, VGT_SHADER_STAGES_EN
inline constexpr u32 kStaticRegs  = 1u << 1; ///< Static pipeline/module registers in kSnapshotRanges
inline constexpr u32 kDynamicRegs = 1u << 2; ///< Dynamic snapshot registers (viewport/scissor/cull/depth/blend)
inline constexpr u32 kPassTargets = 1u << 3; ///< CB_COLOR*, DB_Z_INFO..SLICE, DB_RENDER_CONTROL, CB_TARGET_MASK
inline constexpr u32 kVsUd        = 1u << 4; ///< SPI_SHADER_USER_DATA_VS_0..15 (0x2C4C..0x2C5B)
inline constexpr u32 kPsUd        = 1u << 5; ///< SPI_SHADER_USER_DATA_PS_0..15 (0x2C0C..0x2C1B)
inline constexpr u32 kAuxUd       = 1u << 6; ///< GS/ES/HS/LS USER_DATA_0..15
inline constexpr u32 kIndexState  = 1u << 7; ///< VGT_DMA_BASE/HI, VGT_DMA_MAX_SIZE, VGT_DMA_INDEX_TYPE, VGT_INDX_OFFSET
inline constexpr u32 kInstances   = 1u << 8; ///< VGT_NUM_INSTANCES
inline constexpr u32 kAll         = 0x1FFu;

/// Bits that unconditionally invalidate pipeline/material identity (VS/PS UD slots are checked
/// separately against per-entry material dependency masks).
inline constexpr u32 kMaterialMask = kPrograms | kStaticRegs | kPassTargets | kAuxUd;
} // namespace DirtyFlags

/// Compact 4-byte per-register metadata stored in .rodata (kRegDirtyInfoTable[Gcn::Regs::NumRegs]).
struct RegDirtyInfo {
    static constexpr u8 kInSnapshot    = 1u << 0;
    static constexpr u8 kHasStaticMask = 1u << 1;
    static constexpr u8 kIsTargetHint  = 1u << 2;
    static constexpr u8 kIsPgmLo       = 1u << 3;
    static constexpr u8 kIsPgmHi       = 1u << 4;
    static constexpr u8 kIsStageEn     = 1u << 5;
    static constexpr u8 kIsVsUd        = 1u << 6;
    static constexpr u8 kIsPsUd        = 1u << 7;

    u16 dirty_flags = 0;
    u8 flags = 0;
    u8 ud_slot = 0xFFu;

    [[nodiscard]] constexpr bool InSnapshot() const noexcept {
        return (flags & kInSnapshot) != 0;
    }
    [[nodiscard]] constexpr bool HasStaticMask() const noexcept {
        return (flags & kHasStaticMask) != 0;
    }
    [[nodiscard]] constexpr bool IsTargetHint() const noexcept {
        return (flags & kIsTargetHint) != 0;
    }
    [[nodiscard]] constexpr bool IsPgmLo() const noexcept {
        return (flags & kIsPgmLo) != 0;
    }
    [[nodiscard]] constexpr bool IsPgmHi() const noexcept {
        return (flags & kIsPgmHi) != 0;
    }
    [[nodiscard]] constexpr bool IsStageEn() const noexcept {
        return (flags & kIsStageEn) != 0;
    }
    [[nodiscard]] constexpr bool IsVsUd() const noexcept {
        return (flags & kIsVsUd) != 0;
    }
    [[nodiscard]] constexpr bool IsPsUd() const noexcept {
        return (flags & kIsPsUd) != 0;
    }
};
static_assert(sizeof(RegDirtyInfo) == 4);

namespace Detail {

[[nodiscard]] consteval bool IsTargetHintRegConst(u32 word) noexcept {
    if (word == 0xA010u) {
        return true;
    }
    if (word >= 0xA318u && word < 0xA390u) {
        const u32 offset = word - 0xA318u;
        return (offset % 0xFu) == 0u || (offset % 0xFu) == 7u;
    }
    return false;
}

[[nodiscard]] consteval bool IsPassTargetRegConst(u32 word) noexcept {
    return word == 0xA000u || (word >= 0xA010u && word < 0xA018u) || word == 0xA08Eu ||
           (word >= 0xA318u && word < 0xA390u);
}

struct CompactRegDirtyInfoTable {
    std::array<RegDirtyInfo, Gcn::Regs::CompactNumWords> entries{};

    [[gnu::always_inline]] constexpr RegDirtyInfo& operator[](size_t pm4_word) noexcept {
        return entries[Gcn::CompactRegIndex(static_cast<u32>(pm4_word))];
    }
    [[gnu::always_inline]] [[nodiscard]] constexpr const RegDirtyInfo&
    operator[](size_t pm4_word) const noexcept {
        return entries[Gcn::CompactRegIndex(static_cast<u32>(pm4_word))];
    }
    [[nodiscard]] static constexpr size_t size() noexcept { return Gcn::Regs::CompactNumWords; }
};

[[nodiscard]] consteval CompactRegDirtyInfoTable
BuildRegDirtyInfoTable() noexcept {
    CompactRegDirtyInfoTable table{};

    // 1. Mark all kSnapshotRanges words.
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 w = range.first; w < range.last; ++w) {
            RegDirtyInfo& info = table[w];
            info.flags |= RegDirtyInfo::kInSnapshot;
            const bool has_static =
                StaticSeedWordMask(w, true) != 0u || StaticSeedWordMask(w, false) != 0u;
            if (has_static) {
                info.flags |= RegDirtyInfo::kHasStaticMask;
                info.dirty_flags |= u16(DirtyFlags::kStaticRegs);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kDynamicRegs);
            }
            if (IsPassTargetRegConst(w)) {
                info.dirty_flags |= u16(DirtyFlags::kPassTargets);
            }
            if (IsTargetHintRegConst(w)) {
                info.flags |= RegDirtyInfo::kIsTargetHint;
            }
        }
    }

    // 2. VGT_SHADER_STAGES_EN (0xA2D5): affects both programs and static pipeline state.
    table[0xA2D5u].flags |= RegDirtyInfo::kIsStageEn;
    table[0xA2D5u].dirty_flags |= u16(DirtyFlags::kPrograms | DirtyFlags::kStaticRegs);

    // 3. Graphics SH stages: PS (0), VS (1), GS (2), ES (3), HS (4), LS (5).
    for (u32 stage = 0; stage < 6; ++stage) {
        const u32 pgm_base = 0x2C08u + stage * 0x40u;
        table[pgm_base + 0u].flags |= RegDirtyInfo::kIsPgmLo;
        table[pgm_base + 0u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 1u].flags |= RegDirtyInfo::kIsPgmHi;
        table[pgm_base + 1u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 2u].dirty_flags |= u16(DirtyFlags::kPrograms); // RSRC1
        table[pgm_base + 3u].dirty_flags |= u16(DirtyFlags::kPrograms); // RSRC2

        const u32 ud_base = pgm_base + 4u; // 0x2C0C + stage * 0x40
        for (u32 slot = 0; slot < 16u; ++slot) {
            RegDirtyInfo& info = table[ud_base + slot];
            info.ud_slot = u8(slot);
            if (stage == 0u) {
                info.flags |= RegDirtyInfo::kIsPsUd;
                info.dirty_flags |= u16(DirtyFlags::kPsUd);
            } else if (stage == 1u) {
                info.flags |= RegDirtyInfo::kIsVsUd;
                info.dirty_flags |= u16(DirtyFlags::kVsUd);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kAuxUd);
            }
        }
    }

    // 4. Index buffer and instance count registers.
    table[0xA102u].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_INDX_OFFSET
    table[0xA1F9u].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_BASE_HI
    table[0xA1FAu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_BASE
    table[0xA29Eu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_MAX_SIZE
    table[0xA29Fu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_INDEX_TYPE
    table[0xC24Du].dirty_flags |= u16(DirtyFlags::kInstances);  // VGT_NUM_INSTANCES

    for (u32 s = 0; s < Gcn::kCompactShGfxBase; ++s) {
        table.entries[s] = RegDirtyInfo{};
    }
    return table;
}

} // namespace Detail

/// O(1) compact register classification table in .rodata (1792 * 4 = 7 KiB, zero TLS).
alignas(64) inline constexpr Detail::CompactRegDirtyInfoTable kRegDirtyInfoTable =
    Detail::BuildRegDirtyInfoTable();

/// BB_GAME_VK_DIRECT_REG_TABLE (default 1, =0 falls back to legacy multi-pass classification).
[[nodiscard]] inline bool RegTableFastEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_REG_TABLE");
    return on;
}

/// Applies dirty flags and per-slot VS/PS UD dirty bits from one register classification entry.
inline void AccumulateRegDirty(const RegDirtyInfo& info, u32& dirty_flags, u16& dirty_vs_ud,
                               u16& dirty_ps_ud) noexcept {
    dirty_flags |= info.dirty_flags;
    if (info.IsVsUd()) {
        dirty_vs_ud |= u16(1u << info.ud_slot);
    } else if (info.IsPsUd()) {
        dirty_ps_ud |= u16(1u << info.ud_slot);
    }
}

/// Three-level user-data slot dependency masks stored on a DrawCache::Entry so pure flat/BDA CBV
/// address updates never invalidate material identity or vertex-input bindings.
struct UdDependencyMasks {
    u16 vs_material_mask = 0xFFFFu; ///< Level A: VS UD slots affecting material_hash / VkPipeline
    u16 ps_material_mask = 0xFFFFu; ///< Level A: PS UD slots affecting material_hash / VkPipeline
    u16 vs_vb_mask = 0xFFFFu;       ///< Level B: VS UD slots affecting HwVertexInputDesc / VB table
    u16 vs_row_mask = 0xFFFFu;      ///< Level C: VS UD slots read by prep_row / BuildFlatRow
    u16 ps_row_mask = 0xFFFFu;      ///< Level C: PS UD slots read by prep_row / BuildFlatRow
    bool has_aux_stage = false;     ///< True if HS/DS/GS stages are active (fallback to full check)
    bool has_external_table = false; ///< True if SRT/indirect table pointers participate in material
};

/// Pure VKD3D-style dirty-bitmask fast-path evaluation input & decision (`BB_GAME_VK_DIRTY_FASTPATH`).
/// Kept Vulkan-free so `RecordDrawCore` and unit tests share the exact same invalidation contract.
struct DirtyFastPathKey {
    bool valid = false;
    bool self_contained = false;
    bool instanced = false;
    bool scene_mip_bias_active = false;
    u8 motion_class = 0;
    u64 stream_serial = 0;
    u64 pass_env_seq = 0;
    u64 directory_generation = 0;
    u64 static_regs_version = 0;
    u64 dynamic_version = 0;
    u64 vs = 0;
    u64 ps = 0;
    u64 hs = 0;
    u64 ds = 0;
    u64 gs = 0;
    u64 fetch_addr = 0;
    u16 vs_material_mask = 0xFFFFu;
    u16 ps_material_mask = 0xFFFFu;
    u16 fetch_ud_mask = 0xFFFFu;
    bool has_aux_stage = false;
    bool has_external_table = false;
    /// True when the `(vs, ps)` template is unambiguous in `Directory` at `directory_generation`
    /// (no other pipeline variant exists for this shader pair and motion vectors cannot toggle),
    /// so VS/PS UD or SRT material changes keep `same_pipeline` while `same_material` goes false
    /// and `RegisterDrawReadyResources` still validates/registers the new draw's T#/S#.
    bool material_independent = false;
};

struct DirtyFastPathLive {
    bool enabled = false;
    bool span_open = false;
    bool any_draw = false;
    bool is_indirect = false;
    bool res_epoch_match = false;
    bool res_tags_valid = false;
    bool srt_stamps_hold = false;
    bool fetch_table_stamps_hold = true;
    bool self_contained = false;
    bool instanced = false;
    bool scene_mip_bias_active = false;
    u8 motion_class = 0;
    u64 stream_serial = 0;
    u64 pass_env_seq = 0;
    u64 directory_generation = 0;
    u64 static_regs_version = 0;
    u64 dynamic_version = 0;
    u64 vs = 0;
    u64 ps = 0;
    u64 hs = 0;
    u64 ds = 0;
    u64 gs = 0;
    u64 fetch_addr = 0;
    u32 dirty_flags = DirtyFlags::kAll;
    u16 dirty_vs_ud_slots = 0xFFFFu;
    u16 dirty_ps_ud_slots = 0xFFFFu;
};

enum class DirtyFastPathMiss : u8 {
    None = 0,
    InvalidOrAux,
    StreamOrEnvOrDir,
    StaticVer,
    DirtyMaterialMask,
    ProgramOrFetch,
    AmbiguousMat,
    Count,
};

struct DirtyFastPathDecision {
    bool same_pipeline = false; ///< Skip Directory/SnapshotMatchesWrittenStatics/HashStatic
    bool same_material = false; ///< Also skip RegisterDrawReadyResources & reuse host_indices/tags
    bool same_dynamic = false;  ///< Also skip MaskDepthFormats/EffectivePassScale/HashDynamic/EmitDyn
    bool same_vb = false;       ///< Also skip ResolveHwVertexBuffers/BuildHwVi/HashHwVi/bindVB
    bool same_ud = false;       ///< Also skip PrepRow / V2DirectBindless row rebuild (reuse slot)
    DirtyFastPathMiss miss = DirtyFastPathMiss::None;
};

[[nodiscard]] constexpr DirtyFastPathDecision EvaluateDirtyFastPath(
    const DirtyFastPathKey& prev, const DirtyFastPathLive& live) noexcept {
    DirtyFastPathDecision d{};
    if (!live.enabled || !live.span_open || !live.any_draw || live.is_indirect || !prev.valid ||
        prev.has_aux_stage) {
        d.miss = DirtyFastPathMiss::InvalidOrAux;
        return d;
    }
    if (prev.stream_serial != live.stream_serial || prev.pass_env_seq != live.pass_env_seq ||
        prev.directory_generation != live.directory_generation) {
        d.miss = DirtyFastPathMiss::StreamOrEnvOrDir;
        return d;
    }
    if (prev.static_regs_version != live.static_regs_version) {
        d.miss = DirtyFastPathMiss::StaticVer;
        return d;
    }
    if ((live.dirty_flags & (DirtyFlags::kPassTargets | DirtyFlags::kAuxUd)) != 0u) {
        d.miss = DirtyFastPathMiss::DirtyMaterialMask;
        return d;
    }
    if (prev.vs != live.vs || prev.ps != live.ps || prev.hs != live.hs || prev.ds != live.ds ||
        prev.gs != live.gs || prev.fetch_addr != live.fetch_addr ||
        prev.motion_class != live.motion_class ||
        prev.self_contained != live.self_contained || prev.instanced != live.instanced ||
        prev.scene_mip_bias_active != live.scene_mip_bias_active) {
        d.miss = DirtyFastPathMiss::ProgramOrFetch;
        return d;
    }
    const bool material_ud_clean =
        ((live.dirty_vs_ud_slots & prev.vs_material_mask) == 0u) &&
        ((live.dirty_ps_ud_slots & prev.ps_material_mask) == 0u) &&
        (!prev.has_external_table || live.srt_stamps_hold);
    const bool material_same =
        material_ud_clean && live.res_epoch_match && live.res_tags_valid;
    if (!material_same && !prev.material_independent) {
        d.miss = DirtyFastPathMiss::AmbiguousMat;
        return d;
    }
    d.same_pipeline = true;
    d.same_material = material_same;
    d.same_dynamic = (prev.dynamic_version == live.dynamic_version) &&
                     ((live.dirty_flags & DirtyFlags::kDynamicRegs) == 0u);
    d.same_vb = d.same_dynamic && ((live.dirty_vs_ud_slots & prev.fetch_ud_mask) == 0u) &&
                live.fetch_table_stamps_hold;
    d.same_ud = d.same_material &&
                ((live.dirty_flags & (DirtyFlags::kVsUd | DirtyFlags::kPsUd)) == 0u) &&
                live.dirty_vs_ud_slots == 0u && live.dirty_ps_ud_slots == 0u;
    return d;
}

struct PublishedPipeline;
struct ProgramWitness;
struct FetchWitness;

[[nodiscard]] inline std::atomic<int>& DirtyFastPathV2Override() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void SetDirtyFastPathV2ForTest(int mode) noexcept {
    DirtyFastPathV2Override().store(mode, std::memory_order_relaxed);
}

[[nodiscard]] inline bool DirtyFastPathV2Enabled() noexcept {
    const int ov = DirtyFastPathV2Override().load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !bb_env_off("BB_DIRTY_FASTPATH_V2");
    return on;
}

struct PipeMruLookupKey {
    u64 vs = 0;
    u64 ps = 0;
    u64 fetch_addr = 0;
    u64 stream_serial = 0;
    u64 pass_env_seq = 0;
    u64 directory_generation = 0;
    u64 non_program_static_version = 0;
    u8 motion_class = 0;
    bool self_contained = false;
    bool instanced = false;
    bool scene_mip_bias_active = false;
};

struct PipeMruEntry {
    bool valid = false;
    bool self_contained = false;
    bool instanced = false;
    bool scene_mip_bias_active = false;
    bool has_external_table = false;
    bool motion_possible_in_pass = false;
    u8 motion_class = 0;
    u8 effective_motion_class = 0;
    u16 vs_material_mask = 0xFFFFu;
    u16 ps_material_mask = 0xFFFFu;
    u16 fetch_ud_mask = 0xFFFFu;
    u64 vs = 0;
    u64 ps = 0;
    u64 fetch_addr = 0;
    u64 stream_serial = 0;
    u64 pass_env_seq = 0;
    u64 directory_generation = 0;
    u64 non_program_static_version = 0;
    const PublishedPipeline* pub = nullptr;
    const FetchWitness* fetch_witness = nullptr;
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
};

/// 256-entry (64 sets x 4 ways under BB_DIRTY_FASTPATH_V2=1; 4 sets x 4 ways when =0)
/// per-GameThreadCtx pipeline MRU cache for material-independent `(vs, ps, fetch_addr)`
/// shader switches (`non_program_static_version` unchanged). Heap-allocated inside
/// `GameThreadCtx::build` (0 bytes in PT_TLS) and preserved across span boundaries when V2=1.
struct PipeMruCache {
    static constexpr u32 kLegacySets = 4u;
    static constexpr u32 kSets = 64u;
    static constexpr u32 kWays = 4u;
    static constexpr u32 kEntries = kSets * kWays;

    std::array<PipeMruEntry, kEntries> entries{};
    std::array<u8, kSets> next_victim{};

    void Reset() noexcept {
        for (PipeMruEntry& e : entries) {
            e.valid = false;
            e.pub = nullptr;
            e.fetch_witness = nullptr;
            e.vs_witness = nullptr;
            e.ps_witness = nullptr;
        }
        next_victim.fill(0u);
    }

    [[nodiscard]] static u32 ActiveSetMask() noexcept {
        return DirtyFastPathV2Enabled() ? (kSets - 1u) : (kLegacySets - 1u);
    }

    [[nodiscard]] static u32 SetIndex(u64 vs, u64 ps, u64 fetch_addr) noexcept {
        u64 h = vs ^ (ps * 0x9E3779B97F4A7C15ull) ^ (fetch_addr * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 27;
        return u32(h) & ActiveSetMask();
    }

    template <typename Pred>
    [[nodiscard]] const PipeMruEntry* Lookup(const PipeMruLookupKey& k, Pred&& pred) const noexcept {
        const u32 base = SetIndex(k.vs, k.ps, k.fetch_addr) * kWays;
        for (u32 w = 0; w < kWays; ++w) {
            const PipeMruEntry& e = entries[base + w];
            if (e.valid && e.pub != nullptr && e.vs == k.vs && e.ps == k.ps &&
                e.fetch_addr == k.fetch_addr && e.motion_class == k.motion_class &&
                e.stream_serial == k.stream_serial &&
                e.pass_env_seq == k.pass_env_seq &&
                e.directory_generation == k.directory_generation &&
                e.non_program_static_version == k.non_program_static_version &&
                e.self_contained == k.self_contained && e.instanced == k.instanced &&
                e.scene_mip_bias_active == k.scene_mip_bias_active && pred(e)) {
                return &e;
            }
        }
        return nullptr;
    }

    [[nodiscard]] const PipeMruEntry* Lookup(const PipeMruLookupKey& k) const noexcept {
        return Lookup(k, [](const PipeMruEntry&) noexcept { return true; });
    }

    void Insert(const PipeMruEntry& entry) noexcept {
        if (!entry.valid || entry.pub == nullptr) {
            return;
        }
        const u32 set = SetIndex(entry.vs, entry.ps, entry.fetch_addr);
        const u32 base = set * kWays;
        u32 empty_way = kWays;
        for (u32 w = 0; w < kWays; ++w) {
            PipeMruEntry& e = entries[base + w];
            if (e.valid && e.vs == entry.vs && e.ps == entry.ps &&
                e.fetch_addr == entry.fetch_addr && e.motion_class == entry.motion_class &&
                e.effective_motion_class == entry.effective_motion_class) {
                e = entry;
                return;
            }
            if (!e.valid && empty_way == kWays) {
                empty_way = w;
            }
        }
        const u32 way = (empty_way < kWays) ? empty_way : u32(next_victim[set]++ & (kWays - 1u));
        entries[base + way] = entry;
    }
};

} // namespace Vulkan::GameVkDirect
