// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, the dynamic state of a draw (viewports and scissors, depth and
// stencil, primitive assembly, rasterization, blending), set on the scheduler's DynamicState
// (only what changed is recorded), and debug markers.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include <unordered_map>

#include "render/raster_internal.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_state.h"
#include "render/rate_limit.h"
#include "render/shader_v2.h"

namespace Vulkan {

namespace {

/// PA_SC_SCREEN/WINDOW/GENERIC_SCISSOR intersected; the window offset moves the latter two.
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
    scissor.top_left_x =
        top_left(regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
                 s16(regs.generic_scissor.top_left_x), offset_x);
    scissor.top_left_y =
        top_left(regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
                 s16(regs.generic_scissor.top_left_y), offset_y);
    scissor.bottom_right_x =
        bottom_right(regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
                     regs.generic_scissor.bottom_right_x, offset_x);
    scissor.bottom_right_y =
        bottom_right(regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
                     regs.generic_scissor.bottom_right_y, offset_y);
    return scissor;
}

/// The depth range of a viewport. With [-W, W] clip space the hardware centers it on zoffset
/// (as RADV programs it: radv_pipeline_graphics.c, radv_cmd_buffer.c).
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

/// Patch lists, and the quad and rect lists drawn as patches (tessellation).
bool IsPatchListTopology(Gcn::PrimitiveType type) {
    return type == Gcn::PrimitiveType::PatchPrimitive || type == Gcn::PrimitiveType::QuadList ||
           type == Gcn::PrimitiveType::RectList;
}

/// A stencil face uses DB_STENCILREFMASK.STENCILOPVAL when one of its ops is REPLACE_OP.
bool UsesOpValue(Gcn::StencilFunc fail, Gcn::StencilFunc zpass, Gcn::StencilFunc zfail) {
    return fail == Gcn::StencilFunc::ReplaceOp || zpass == Gcn::StencilFunc::ReplaceOp ||
           zfail == Gcn::StencilFunc::ReplaceOp;
}

} // namespace

void Rasterizer::UpdateDynamicStateForDraw(const GraphicsPipeline* pipeline,
                                           const bool is_indexed,
                                           const DrawBindingContext& ctx) {
    const auto mode = Toggles::FastDrawStateModeNow();
    if (mode == Toggles::FastDrawStateMode::Off) {
        UpdateDynamicState(pipeline, is_indexed, ctx);
        W().dyn_state_cache.valid = false;
        return;
    }
    // The packet's epoch changes only when its dirty register blocks touch viewports, scissors,
    // depth/stencil, blend or primitive state. The command buffer's own state (invalidated by a
    // new pass, a cut, a copy shader...) and the inputs not carried by the registers must also
    // agree: the feedback loop, the upscaler's target scale and the draw's sub-pixel jitter.
    const bool base_same = DrawPipe::OnStageB() &&
                           W().dyn_state_cache.SameBase(W().packet_dyn_state_epoch, is_indexed,
                                                    ctx.attachment_feedback_loop, draw_jitter,
                                                    target_scale,
                                                    !scheduler.GetDynamicState().AnyDirty());
    const bool verify = mode == Toggles::FastDrawStateMode::Verify;
    if (mode == Toggles::FastDrawStateMode::Pipeline) {
        // BB_FAST_DRAW_STATE=pipeline: the keying before the colour write masks replaced the
        // pipeline pointer (every pipeline switch rebuilds the state). The same binary serves
        // both arms of an A/B; =0 remains the reference that rebuilds at every draw.
        const bool same = base_same && W().dyn_state_cache.pipeline == pipeline;
        if (same) {
            BbStats::fast_draw_state_skips.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        UpdateDynamicState(pipeline, is_indexed, ctx);
        BbStats::fast_draw_state_updates.fetch_add(1, std::memory_order_relaxed);
        const auto live_masks_pipe = [&] {
            const auto& key = pipeline->GetGraphicsKey();
            if (!(instance.IsDynamicColorWriteMaskSupported() &&
                  GameVkDirect::TmaskInPassEnabled())) {
                return key.write_masks;
            }
            const auto raw = GameVkDirect::ComputeDynamicColorWriteMasks(
                Regs(), key.mrt_mask, key.motion_vectors != 0, true);
            std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> vk_masks{};
            for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
                vk_masks[i] = vk::ColorComponentFlags{raw[i]};
            }
            return vk_masks;
        }();
        if (DrawPipe::OnStageB()) {
            W().dyn_state_cache = {.epoch = W().packet_dyn_state_epoch,
                               .write_masks = live_masks_pipe,
                               .pipeline = pipeline,
                               .indexed = is_indexed,
                               .feedback_loop = ctx.attachment_feedback_loop,
                               .jitter = draw_jitter,
                               .scale = target_scale,
                               .valid = true};
        } else {
            // This thread set the command buffer's state; stage B's cache no longer describes it.
            W().dyn_state_cache.valid = false;
        }
        return;
    }
    // Live swizzled colour write masks when dynamic colorWriteMaskEXT + TMASK_IN_PASS canonicalizes
    // GraphicsPipelineKey::write_masks to AllComponents; otherwise the key's baked write_masks.
    const auto write_masks = [&] {
        const auto& key = pipeline->GetGraphicsKey();
        if (!(instance.IsDynamicColorWriteMaskSupported() &&
              GameVkDirect::TmaskInPassEnabled())) {
            return key.write_masks;
        }
        const auto raw = GameVkDirect::ComputeDynamicColorWriteMasks(
            Regs(), key.mrt_mask, key.motion_vectors != 0, true);
        std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> vk_masks{};
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            vk_masks[i] = vk::ColorComponentFlags{raw[i]};
        }
        return vk_masks;
    }();
    if (base_same && write_masks == W().dyn_state_cache.write_masks) {
        if (!verify) {
            BbStats::fast_draw_state_skips.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Rebuilding from the same inputs must change nothing (BB_FAST_DRAW_STATE=verify).
        static const bool armed = [] {
            std::atexit([] {
                std::printf("Fast draw state verify: %llu skips checked, %llu mismatches\n",
                            (unsigned long long)BbStats::fast_draw_state_verify_hits.load(
                                std::memory_order_relaxed),
                            (unsigned long long)BbStats::fast_draw_state_verify_mismatches.load(
                                std::memory_order_relaxed));
            });
            return true;
        }();
        (void)armed;
        UpdateDynamicStateWithoutMasks(is_indexed, ctx);
        scheduler.GetDynamicState().SetColorWriteMasks(write_masks);
        if (!scheduler.GetDynamicState().AnyDirty()) {
            BbStats::fast_draw_state_verify_hits.fetch_add(1, std::memory_order_relaxed);
            BbStats::fast_draw_state_skips.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        BbStats::fast_draw_state_verify_mismatches.fetch_add(1, std::memory_order_relaxed);
        // The setters changed something the cache said would not: record it as an unskipped draw.
        CommitDynamicState();
        BbStats::fast_draw_state_updates.fetch_add(1, std::memory_order_relaxed);
        W().dyn_state_cache = {.epoch = W().packet_dyn_state_epoch,
                           .write_masks = write_masks,
                           .indexed = is_indexed,
                           .feedback_loop = ctx.attachment_feedback_loop,
                           .jitter = draw_jitter,
                           .scale = target_scale,
                           .valid = true};
        return;
    }
    if (base_same) {
        // Only the colour write masks differ: record that one change.
        if (verify) {
            UpdateDynamicStateWithoutMasks(is_indexed, ctx);
            const bool others_changed = scheduler.GetDynamicState().AnyDirty();
            (others_changed ? BbStats::fast_draw_state_verify_mismatches
                            : BbStats::fast_draw_state_verify_hits)
                .fetch_add(1, std::memory_order_relaxed);
        }
        scheduler.GetDynamicState().SetColorWriteMasks(write_masks);
        CommitDynamicState();
        W().dyn_state_cache.write_masks = write_masks;
        BbStats::fast_draw_state_mask_only.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    UpdateDynamicState(pipeline, is_indexed, ctx);
    BbStats::fast_draw_state_updates.fetch_add(1, std::memory_order_relaxed);
    if (DrawPipe::OnStageB()) {
        W().dyn_state_cache = {.epoch = W().packet_dyn_state_epoch,
                           .write_masks = write_masks,
                           .indexed = is_indexed,
                           .feedback_loop = ctx.attachment_feedback_loop,
                           .jitter = draw_jitter,
                           .scale = target_scale,
                           .valid = true};
    } else {
        // This thread set the command buffer's state; stage B's cache no longer describes it.
        W().dyn_state_cache.valid = false;
    }
}

void Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline, const bool is_indexed,
                                    const DrawBindingContext& ctx) const {
    BB_SECTION(UpdateDynamicState);
    UpdateDynamicStateWithoutMasks(is_indexed, ctx);
    const auto& key = pipeline->GetGraphicsKey();
    if (instance.IsDynamicColorWriteMaskSupported() && GameVkDirect::TmaskInPassEnabled()) {
        const auto raw = GameVkDirect::ComputeDynamicColorWriteMasks(
            Regs(), key.mrt_mask, key.motion_vectors != 0, true);
        std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> vk_masks{};
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            vk_masks[i] = vk::ColorComponentFlags{raw[i]};
        }
        scheduler.GetDynamicState().SetColorWriteMasks(vk_masks);
    } else {
        scheduler.GetDynamicState().SetColorWriteMasks(key.write_masks);
    }
    CommitDynamicState();
}

void Rasterizer::UpdateDynamicStateWithoutMasks(const bool is_indexed,
                                                const DrawBindingContext& ctx) const {
    UpdateViewportScissorState();
    UpdateDepthStencilState();
    UpdatePrimitiveState(is_indexed);
    UpdateRasterizationState();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(Regs().blend_constants);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(ctx.attachment_feedback_loop);
}

void Rasterizer::CommitDynamicState() const {
    const bool ext = GameVkDirect::DynamicDepthClipClampEnabled();
    const bool clip_en = ext && instance.IsDynamicDepthClipEnableSupported();
    const bool clip_neg = ext && instance.IsDynamicDepthClipNegativeOneToOneSupported();
    const bool clamp_en = ext && instance.IsDynamicDepthClampEnableSupported();
    scheduler.GetDynamicState().CommitWith(
        instance.IsDepthBoundsSupported(), instance.IsDynamicColorWriteMaskSupported(),
        instance.IsAttachmentFeedbackLoopLayoutSupported(), clip_en, clip_neg, clamp_en,
        [&](auto&& cmd_fn) { scheduler.Record(std::move(cmd_fn)); }, GameVkDirect::DynamicTopologyEnabled());
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = Regs();
    const auto& win_off = regs.window_offset;
    if (regs.polygon_control.enable_window_offset &&
        (win_off.window_x_offset != 0 || win_off.window_y_offset != 0)) {
        LOG_ERROR(Render_Vulkan,
                  "PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE support is not yet implemented.");
    }
    const Gcn::Scissor combined = CombinedScissor(regs);
    const u32 max_fb_w = instance.GetMaxFramebufferWidth();
    const u32 max_fb_h = instance.GetMaxFramebufferHeight();
    const u32 max_vp_w = instance.GetMaxViewportWidth();
    const u32 max_vp_h = instance.GetMaxViewportHeight();
    const auto& ctl = regs.viewport_control;

    boost::container::static_vector<vk::Viewport, Gcn::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, Gcn::NUM_VIEWPORTS> scissors;
    for (u32 vp_idx = 0; vp_idx < Gcn::NUM_VIEWPORTS; ++vp_idx) {
        const auto& vp_reg = regs.viewports[vp_idx];
        if (vp_reg.xscale == 0) {
            continue;
        }
        vk::Viewport out_vp{};
        const auto [z_min, z_max] =
            DepthRange(regs, vp_reg, instance.IsDepthRangeUnrestrictedSupported());
        out_vp.minDepth = z_min;
        out_vp.maxDepth = z_max;
        if (regs.IsClipDisabled()) {
            out_vp.width = static_cast<float>(std::min<u32>(instance.GetMaxViewportWidth(), 16_KB));
            out_vp.height =
                static_cast<float>(std::min<u32>(instance.GetMaxViewportHeight(), 16_KB));
        } else {
            const float x_off = ctl.xoffset_enable ? vp_reg.xoffset : 0.f;
            const float x_scale = ctl.xscale_enable ? vp_reg.xscale : 1.f;
            const float y_off = ctl.yoffset_enable ? vp_reg.yoffset : 0.f;
            const float y_scale = ctl.yscale_enable ? vp_reg.yscale : 1.f;
            out_vp.x = (x_off - x_scale) * target_scale[0] + draw_jitter[0];
            out_vp.y = (y_off - y_scale) * target_scale[1] + draw_jitter[1];
            out_vp.width = x_scale * 2.0f * target_scale[0];
            out_vp.height = y_scale * 2.0f * target_scale[1];
        }
        // BB_INF_JITTER_LOG_TARGETS=1 (diagnostics): the viewport a scene draw actually gets.
        static const bool log_vp = bb_env_on("BB_INF_JITTER_LOG_TARGETS");
        if (log_vp && (draw_jitter[0] != 0.0f || draw_jitter[1] != 0.0f)) {
            static std::array<std::array<float, 6>, 8> seen{};
            static u32 seen_count = 0;
            const std::array<float, 6> now{draw_jitter[0], draw_jitter[1], out_vp.x,
                                           out_vp.y, out_vp.width, out_vp.height};
            bool known = false;
            for (u32 s = 0; s < seen_count; ++s) {
                known |= seen[s] == now;
            }
            if (!known && seen_count < seen.size()) {
                seen[seen_count++] = now;
                std::printf("Inf viewport: jitter %g,%g vp %g,%g %gx%g color0 %#llx depth %#llx\n",
                            draw_jitter[0], draw_jitter[1], out_vp.x, out_vp.y,
                            out_vp.width, out_vp.height,
                            (unsigned long long)(regs.color_buffers[0]
                                                     ? regs.color_buffers[0].Address()
                                                     : 0),
                            (unsigned long long)regs.depth_buffer.DepthAddress());
            }
        }
        viewports.push_back(out_vp);

        Gcn::Scissor scissor = combined;
        if (regs.mode_control.vport_scissor_enable) {
            const auto& own = regs.viewport_scissors[vp_idx];
            scissor.top_left_x = std::max(scissor.top_left_x, s16(own.top_left_x));
            scissor.top_left_y = std::max(scissor.top_left_y, s16(own.top_left_y));
            scissor.bottom_right_x =
                std::min(Gcn::Scissor::Clamp(scissor.bottom_right_x), own.bottom_right_x);
            scissor.bottom_right_y =
                std::min(Gcn::Scissor::Clamp(scissor.bottom_right_y), own.bottom_right_y);
        }
        const GameVkDirect::ScissorRectBounds sb = GameVkDirect::ComputeClampedScissorBounds(
            scissor, target_scale.data(), max_fb_w, max_fb_h, max_vp_w, max_vp_h);
        scissors.push_back(vk::Rect2D{vk::Offset2D{sb.x, sb.y}, vk::Extent2D{sb.width, sb.height}});
    }
    if (viewports.empty()) {
        // Vulkan needs one: an empty one outside the target.
        vk::Viewport fallback_vp{-1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f};
        viewports.push_back(fallback_vp);
        scissors.push_back(vk::Rect2D{{0, 0}, {1, 1}});
    }
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
}

vk::Rect2D Rasterizer::ClearDrawRect(u32 width, u32 height) const {
    const auto& regs = Regs();
    const Gcn::Scissor combined = CombinedScissor(regs);
    s32 x0 = Gcn::Scissor::Clamp(combined.top_left_x);
    s32 y0 = Gcn::Scissor::Clamp(combined.top_left_y);
    s32 x1 = Gcn::Scissor::Clamp(combined.bottom_right_x);
    s32 y1 = Gcn::Scissor::Clamp(combined.bottom_right_y);
    if (regs.mode_control.vport_scissor_enable) {
        const auto& own = regs.viewport_scissors[0];
        x0 = std::max<s32>(x0, own.top_left_x);
        y0 = std::max<s32>(y0, own.top_left_y);
        x1 = std::min<s32>(x1, own.bottom_right_x);
        y1 = std::min<s32>(y1, own.bottom_right_y);
    }
    const auto& vp = regs.viewports[0];
    const auto& ctl = regs.viewport_control;
    if (!regs.IsClipDisabled() && vp.xscale != 0) {
        const float xoffset = ctl.xoffset_enable ? vp.xoffset : 0.f;
        const float xscale = std::abs(ctl.xscale_enable ? vp.xscale : 1.f);
        const float yoffset = ctl.yoffset_enable ? vp.yoffset : 0.f;
        const float yscale = std::abs(ctl.yscale_enable ? vp.yscale : 1.f);
        x0 = std::max(x0, s32(std::floor(xoffset - xscale)));
        y0 = std::max(y0, s32(std::floor(yoffset - yscale)));
        x1 = std::min(x1, s32(std::ceil(xoffset + xscale)));
        y1 = std::min(y1, s32(std::ceil(yoffset + yscale)));
    }
    x0 = std::clamp<s32>(x0, 0, s32(width));
    y0 = std::clamp<s32>(y0, 0, s32(height));
    x1 = std::clamp<s32>(x1, x0, s32(width));
    y1 = std::clamp<s32>(y1, y0, s32(height));
    return {.offset = {x0, y0}, .extent = {u32(x1 - x0), u32(y1 - y0)}};
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = Regs();
    const auto& depth = regs.depth_control;
    auto& dynamic_state = scheduler.GetDynamicState();

    const bool depth_test = depth.depth_enable && regs.depth_buffer.DepthValid();
    dynamic_state.SetDepthTestEnabled(depth_test);
    if (depth_test) {
        // A depth clear pass writes the clear value, not the fragments' depth.
        dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable &&
                                           !regs.depth_render_control.depth_clear_enable);
        dynamic_state.SetDepthCompareOp(GcnToVk::CompareOp(depth.depth_func));
    }
    dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_enable);
    if (depth.depth_bounds_enable) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }
    const bool depth_bias = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias);
    if (depth_bias) {
        const auto& offset = regs.poly_offset;
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        dynamic_state.SetDepthBias(front ? offset.front_offset : offset.back_offset,
                                   offset.depth_bias,
                                   (front ? offset.front_scale : offset.back_scale) / 16.f);
    }

    const bool stencil_test = depth.stencil_enable && regs.depth_buffer.StencilValid();
    dynamic_state.SetStencilTestEnabled(stencil_test);
    if (!stencil_test) {
        return;
    }
    const auto& sc = regs.stencil_control;
    const bool two_sided = depth.backface_enable;
    const StencilOps front_ops{
        GcnToVk::StencilOp(sc.stencil_fail_front),
        GcnToVk::StencilOp(sc.stencil_zpass_front),
        GcnToVk::StencilOp(sc.stencil_zfail_front),
        GcnToVk::CompareOp(depth.stencil_ref_func),
    };
    const StencilOps back_ops =
        two_sided ? StencilOps{
                        GcnToVk::StencilOp(sc.stencil_fail_back),
                        GcnToVk::StencilOp(sc.stencil_zpass_back),
                        GcnToVk::StencilOp(sc.stencil_zfail_back),
                        GcnToVk::CompareOp(depth.stencil_bf_func),
                    }
                  : front_ops;
    dynamic_state.SetStencilOps(front_ops, back_ops);

    const auto front = regs.stencil_ref_front;
    const auto back = two_sided ? regs.stencil_ref_back : regs.stencil_ref_front;
    // Vulkan has one reference per face: a face replacing with STENCILOPVAL tests against it
    // too (a conflict only when the test values differ).
    const bool front_op =
        UsesOpValue(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
    const bool back_op =
        two_sided ? UsesOpValue(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                  : front_op;
    // The test reads the reference through the compare mask, a replace writes it through the write
    // mask: one value serves both when they agree where the masks overlap (inFAMOUS Second Son:
    // tests one value, replaces with another, in separate bits). Only a real conflict uses op_val
    // for the test, said once per combination.
    const auto reference = [](bool op, Gcn::CompareFunc func, const Gcn::StencilRefMask& ref) -> u32 {
        const u32 test = ref.stencil_test_val, value = ref.stencil_op_val;
        if (!op || func == Gcn::CompareFunc::Always || func == Gcn::CompareFunc::Never ||
            test == value) {
            return op ? value : test;
        }
        const u32 compare = ref.stencil_mask, write = ref.stencil_write_mask;
        if (((test ^ value) & compare & write) == 0) {
            return (test & compare) | (value & write & ~compare);
        }
        static std::mutex told_mutex;
        static std::map<u32, RateLimitedLog> told;
        const u32 key = u32(func) | test << 8 | value << 16 | (compare & write) << 24;
        std::scoped_lock lk{told_mutex};
        auto it = told.find(key);
        if (it == told.end()) {
            if (told.size() >= 16) {
                return value; // enough combinations named; the rest are the same conflict
            }
            it = told.try_emplace(key, std::chrono::seconds{10}).first;
        }
        LOG_WARNING_RATE(it->second, Render_Vulkan,
                         "Stencil test against {:#x} and replace with {:#x} conflict in bits {:#x}: "
                         "the test uses {:#x}",
                         test, value, (test ^ value) & compare & write, value);
        return value;
    };
    dynamic_state.SetStencilReferences(reference(front_op, depth.stencil_ref_func, front),
                                       two_sided ? reference(back_op, depth.stencil_bf_func, back)
                                                 : reference(front_op, depth.stencil_ref_func, front));
    // A stencil clear pass writes the clear value only.
    const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
    dynamic_state.SetStencilWriteMasks(stencil_clear ? 0U : front.stencil_write_mask,
                                       stencil_clear ? 0U : back.stencil_write_mask);
    dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = Regs();
    const auto type = regs.primitive_type;
    // Restart where the host supports it for the topology.
    const bool restart = (regs.enable_primitive_restart & 1) != 0 &&
                         (instance.IsListRestartSupported() || !IsListTopology(type)) &&
                         (instance.IsPatchListRestartSupported() || !IsPatchListTopology(type));
    ASSERT_MSG(!is_indexed || !restart || regs.primitive_restart_index == 0xFFFF ||
                   regs.primitive_restart_index == 0xFFFFFFFF,
               "Primitive restart index other than -1 is not supported yet");
    auto& dynamic_state = scheduler.GetDynamicState();
    if (GameVkDirect::DynamicTopologyEnabled()) {
        dynamic_state.SetPrimitiveTopology(GcnToVk::PrimitiveType(type));
    }
    dynamic_state.SetPrimitiveRestartEnabled(restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(GcnToVk::IsPrimitiveCulled(type)
                                  ? GcnToVk::CullMode(regs.polygon_control.CullingMode())
                                  : vk::CullModeFlagBits::eNone);
    dynamic_state.SetFrontFace(GcnToVk::FrontFace(regs.polygon_control.front_face));
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
    if (GameVkDirect::DynamicDepthClipClampEnabled()) {
        const bool depth_clip = regs.clipper_control.ZclipEnable();
        dynamic_state.SetDepthClipEnabled(depth_clip);
        dynamic_state.SetDepthClipNegativeOneToOne(
            regs.clipper_control.clip_space == Gcn::ClipSpace::MinusWToW);
        dynamic_state.SetDepthClampEnabled(
            !regs.depth_render_override.disable_viewport_clamp &&
            (!depth_clip || instance.IsDepthClipEnableSupported()));
    }
}

namespace {
enum class MarkerOp { Begin, End, Insert };

/// Records a debug label (BB_VK_MARKERS=1). The guest's labels are not NUL-terminated.
void RecordMarker(Scheduler& scheduler, MarkerOp op, std::string_view text,
                  std::optional<u32> color = {}) {
    if (Scheduler::AvoidDirectSyncEnabled()) {
        if (op == MarkerOp::End) {
            scheduler.Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endDebugUtilsLabelEXT(); });
            return;
        }
        scheduler.Record([label = std::string{text}, op, color](vk::CommandBuffer cmdbuf) {
            vk::DebugUtilsLabelEXT info{};
            info.pLabelName = label.c_str();
            if (color) {
                const u32 c = *color;
                info.color = std::array<f32, 4>{f32((c >> 16) & 0xff) / 255.0f,
                                                f32((c >> 8) & 0xff) / 255.0f,
                                                f32(c & 0xff) / 255.0f,
                                                f32((c >> 24) & 0xff) / 255.0f};
            }
            if (op == MarkerOp::Begin) {
                cmdbuf.beginDebugUtilsLabelEXT(info);
            } else {
                cmdbuf.insertDebugUtilsLabelEXT(info);
            }
        });
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    if (op == MarkerOp::End) {
        cmdbuf.endDebugUtilsLabelEXT();
        return;
    }
    const std::string label{text};
    vk::DebugUtilsLabelEXT info{};
    info.pLabelName = label.c_str();
    if (color) {
        const u32 c = *color;
        info.color = std::array<f32, 4>{f32((c >> 16) & 0xff) / 255.0f,
                                        f32((c >> 8) & 0xff) / 255.0f, f32(c & 0xff) / 255.0f,
                                        f32((c >> 24) & 0xff) / 255.0f};
    }
    if (op == MarkerOp::Begin) {
        cmdbuf.beginDebugUtilsLabelEXT(info);
    } else {
        cmdbuf.insertDebugUtilsLabelEXT(info);
    }
}

bool MarkersEnabled(bool from_guest) {
    return from_guest ? EmulatorSettings.IsVkGuestMarkersEnabled()
                      : EmulatorSettings.IsVkHostMarkersEnabled();
}
} // namespace

// The command buffer is the recording thread's while it has draws: drained first.
void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    if (MarkersEnabled(from_guest)) {
        DrainDrawPipe();
        RecordMarker(scheduler, MarkerOp::Begin, str);
    }
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    if (MarkersEnabled(from_guest)) {
        DrainDrawPipe();
        RecordMarker(scheduler, MarkerOp::End, {});
    }
}


void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    if (MarkersEnabled(from_guest)) {
        DrainDrawPipe();
        RecordMarker(scheduler, MarkerOp::Insert, str, color);
    }
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}


} // namespace Vulkan

namespace Vulkan::DynCheck {
namespace {
/// Per command buffer, without locks (a global mutex hid the race): open addressing on the
/// handle; a buffer is recorded by one thread at a time, which alone touches its entry.
struct Shadow {
    std::atomic<VkCommandBuffer> key{VK_NULL_HANDLE};
    Viewports viewports;
    Scissors scissors;
    const char* viewports_by = "nothing";
    const char* scissors_by = "nothing";
};
constexpr u32 Slots = 4096;
Shadow shadows[Slots];
std::atomic<u64> draws{0}, reported{0};
Shadow* Find(vk::CommandBuffer cmd) {
    const VkCommandBuffer key = VkCommandBuffer(cmd);
    u32 at = u32((reinterpret_cast<uintptr_t>(key) * 0x9E3779B97F4A7C15ull) >> 52) & (Slots - 1);
    for (u32 i = 0; i < Slots; ++i, at = (at + 1) & (Slots - 1)) {
        VkCommandBuffer seen = shadows[at].key.load(std::memory_order_acquire);
        if (seen == key) {
            return &shadows[at];
        }
        if (seen == VK_NULL_HANDLE &&
            shadows[at].key.compare_exchange_strong(seen, key, std::memory_order_acq_rel)) {
            return &shadows[at];
        }
        if (seen == key) {
            return &shadows[at];
        }
    }
    return nullptr;
}
std::string Text(const Scissors& s) {
    std::string out;
    for (const auto& r : s) {
        out += fmt::format("({},{} {}x{})", r.offset.x, r.offset.y, r.extent.width, r.extent.height);
    }
    return out.empty() ? std::string{"none"} : out;
}
std::string Text(const Viewports& v) {
    std::string out;
    for (const auto& r : v) {
        out += fmt::format("({:g},{:g} {:g}x{:g})", r.x, r.y, r.width, r.height);
    }
    return out.empty() ? std::string{"none"} : out;
}
} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_DYNSTATE_CHECK");
    return on;
}

void Begin(vk::CommandBuffer cmd) {
    if (Shadow* s = Find(cmd)) {
        s->viewports.clear();
        s->scissors.clear();
        s->viewports_by = s->scissors_by = "begin";
    }
}

void Set(vk::CommandBuffer cmd, const Scissors& scissors, const char* who) {
    if (Shadow* s = Find(cmd)) {
        s->scissors = scissors;
        s->scissors_by = who;
    }
}

void SetViewports(vk::CommandBuffer cmd, const Viewports& viewports, const char* who) {
    if (Shadow* s = Find(cmd)) {
        s->viewports = viewports;
        s->viewports_by = who;
    }
}

void Draw(vk::CommandBuffer cmd, const Viewports& viewports, const Scissors& scissors, u64 vs,
          u64 ps) {
    const u64 n = draws.fetch_add(1, std::memory_order_relaxed) + 1;
    const Shadow* s = Find(cmd);
    if (s && (!std::ranges::equal(s->viewports, viewports) ||
              !std::ranges::equal(s->scissors, scissors))) {
        if (reported.fetch_add(1, std::memory_order_relaxed) < 400) {
            std::printf("Dynstate check: frame %llu draw vs %016llx ps %016llx expects vp %s sc %s, "
                        "command buffer has vp %s (by %s) sc %s (by %s)\n",
                        (unsigned long long)BbStats::frame_number.load(std::memory_order_relaxed),
                        (unsigned long long)vs, (unsigned long long)ps, Text(viewports).c_str(),
                        Text(scissors).c_str(), Text(s->viewports).c_str(), s->viewports_by,
                        Text(s->scissors).c_str(), s->scissors_by);
        }
    }
    if (n % 1000000 == 0) {
        std::printf("Dynstate check: %llu draws, %llu mismatches\n", (unsigned long long)n,
                    (unsigned long long)reported.load(std::memory_order_relaxed));
    }
}
} // namespace Vulkan::DynCheck
