// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify, the per-draw comparison of the v2 module pair with
// the old pipeline (render/shader_v2_verify.h holds the scratch targets and the comparison).
//
// The draw is recorded twice into two cleared scratch colour targets of the same format and
// extent: once with the pipeline the draw would have used without v2 (the same pipeline key with
// the old modules) and once with the bound v2 pair. There is no depth attachment and no depth
// copy: both draws test nothing and shade the same fragments, so the comparison is of the shaders
// alone (a pixel either shader does not cover is written by neither). Both passes clear to zero,
// so blending sees the same destination in both. The results are copied to host memory and
// compared on the CPU after Scheduler::Finish.

#include <bit>
#include <cstdio>
#include <cstring>
#include <string>

#include "render/raster_internal.h"
#include "render/multi_draw.h"
#include "render/shader_v2.h"
#include "render/shader_v2_verify.h"

namespace Vulkan {

void Rasterizer::VerifyV2Draw(const GraphicsPipeline* pipeline, const RenderState& state,
                              bool is_indexed, const DrawBindingContext& ctx,
                              const VerifyDraw& draw) {
    static u64 skipped_feedback = 0, skipped_shape = 0, skipped_no_old = 0, skipped_format = 0,
              skipped_depth_write = 0;
    const auto skip = [](u64& counter, const char* why) {
        if (counter++ == 0) {
            std::printf("V2 verify: %s (this and further draws skipped)\n", why);
        }
    };
    if (v2_verify == nullptr) {
        return;
    }
    const auto& key = pipeline->GetGraphicsKey();
    if (ctx.attachment_feedback_loop) {
        skip(skipped_feedback, "a feedback loop (the target sampled by the draw) is not verified");
        return;
    }
    if (key.num_samples != 1 || state.num_layers != 1) {
        skip(skipped_shape, "multi-sample or layered targets are not verified");
        return;
    }
    const auto& regs = Regs();
    // A draw with no colour attachment writes depth only: the old and v2 pipelines have no
    // fragment stage, or it exports depth alone. The colour comparison below would see nothing,
    // so the depth the rasterizer stores is compared instead (a scratch depth attachment; both
    // passes test against the same clear, so the same fragments are written).
    const bool depth_only = key.mrt_mask == 0 && state.num_color_attachments == 0;
    vk::Format format = vk::Format::eUndefined;
    ShaderV2::ScratchPair* pair = nullptr;
    if (depth_only) {
        if (key.z_format == Gcn::DepthBuffer::ZFormat::Invalid ||
            !state.depth_stencil_attachment.image_view) {
            return; // no depth output to compare
        }
        if (!regs.depth_control.depth_enable || !regs.depth_control.depth_write_enable ||
            regs.depth_render_control.depth_clear_enable) {
            // Without a depth write both scratch buffers stay cleared and a zero difference
            // would prove nothing about the vertex module: a stencil-only draw is not verified.
            skip(skipped_depth_write, "depth-only draws without a depth write are not verified");
            return;
        }
        // A combined depth/stencil format keeps the stencil aspect in the scratch attachment
        // (the pipeline declares it); the comparison is of the depth aspect, which the v2
        // vertex module and the fixed-function stencil state both write identically.
        format = instance.GetSupportedFormat(
            GcnToVk::DepthFormat(key.z_format, key.stencil_format),
            vk::FormatFeatureFlagBits2::eDepthStencilAttachment);
        pair = v2_verify->Targets(format, state.width, state.height, true);
        if (pair == nullptr) {
            skip(skipped_format, "unsupported depth target format");
            return;
        }
    } else {
        if (std::popcount(key.mrt_mask) != 1 || state.num_color_attachments != 1 ||
            (key.mrt_mask & 1u) == 0) {
            skip(skipped_shape,
                 "draws to more than one colour attachment are left to the real pass");
            return;
        }
        if (!ctx.cb_descs[0].first) {
            return;
        }
        const auto& view =
            texture_cache.FindRenderTarget(ctx.cb_descs[0].first, ctx.cb_descs[0].second);
        if (vk::ImageView(*view.image_view) != state.color_attachments[0].image_view) {
            skip(skipped_shape, "redirected (upscaler) targets are not verified");
            return;
        }
        format = view.info.format;
        pair = v2_verify->Targets(format, state.width, state.height);
        if (pair == nullptr) {
            skip(skipped_format, "unsupported colour target format");
            return;
        }
    }
    // The pipeline this draw would have used with BB_SHADER_V2=off. A selection that is still
    // being compiled returns null: the draw is verified on a later frame.
    ShaderV2::ForceOldSelection(true);
    const GraphicsPipeline* old = pipeline_cache.GetGraphicsPipeline(draw.params, nullptr,
                                                                     draw.indirect);
    ShaderV2::ForceOldSelection(false);
    if (old == nullptr || old->V2Stages() != 0 || old == pipeline) {
        skip(skipped_no_old, "the old pipeline of a v2 draw is not available yet");
        return;
    }
    static u64 compared_pairs = 0;
    if (compared_pairs++ == 0) {
        std::printf("V2 verify: first draw compared: %ux%u %s\n", state.width, state.height,
                    vk::to_string(format).c_str());
    }

    // Preparation of both module pairs' bindings. BindResources may record uploads, so it runs
    // outside a render pass; the real pass is begun after this function returns.
    if (scheduler.IsRendering()) {
        scheduler.EndRendering();
    }
    runtime.FlushBarriers();
    // BB_SHADER_V2_VERIFY_CONTROL=1: the second scratch pass uses the old pipeline too. The
    // comparison must then report no differing pixels; anything else is a harness bug, not a
    // translator bug.
    static const bool control = [] {
        const char* value = bb_env("BB_SHADER_V2_VERIFY_CONTROL");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const std::array<std::pair<const GraphicsPipeline*, DrawBindingContext*>, 2> pairs{{
        {old, &verify_old_bindings},
        {control ? old : pipeline, &verify_v2_bindings},
    }};
    for (const auto& [pipe, bindings] : pairs) {
        DrawBindingContext& v = *bindings;
        v.cb_descs = ctx.cb_descs;
        v.db_desc = ctx.db_desc;
        v.vertex_binds = ctx.vertex_binds;
        v.index_bind = ctx.index_bind;
        v.attachment_feedback_loop = false;
        v.needs_barrier = false;
        v.bound_images.clear();
        v.bound_buffers.clear();
        if (!BindResources(pipe, v)) {
            return;
        }
        ScaleToTarget(pipe, v);
    }
    runtime.FlushBarriers();

    // Recorded into the closures by value: the recording may run on another thread later.
    const VerifyDraw call = draw;
    const auto draw_command = [call, is_indexed](vk::CommandBuffer cmdbuf) {
        if (call.indirect) {
            if (is_indexed) {
                if (call.counts) {
                    cmdbuf.drawIndexedIndirectCount(call.args, call.args_offset, call.counts,
                                                    call.counts_offset, call.max_count,
                                                    call.stride);
                } else {
                    cmdbuf.drawIndexedIndirect(call.args, call.args_offset, call.max_count,
                                               call.stride);
                }
            } else if (call.counts) {
                cmdbuf.drawIndirectCount(call.args, call.args_offset, call.counts,
                                         call.counts_offset, call.max_count, call.stride);
            } else {
                cmdbuf.drawIndirect(call.args, call.args_offset, call.max_count, call.stride);
            }
            return;
        }
        if (is_indexed) {
            cmdbuf.drawIndexed(call.num_indices, call.num_instances, 0, s32(call.first_vertex),
                               call.first_instance);
        } else {
            cmdbuf.draw(call.num_indices, call.num_instances, call.first_vertex,
                        call.first_instance);
        }
    };

    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor;
    vk::ImageLayout attachment_layout = vk::ImageLayout::eColorAttachmentOptimal;
    if (pair->depth) {
        // The stencil attachment of a combined depth/stencil pipeline needs a depth-stencil
        // layout, and both aspects are transitioned together (the copy later moves both to
        // TRANSFER_SRC; only the depth aspect's texels are read back).
        attachment_layout = pair->stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                          : vk::ImageLayout::eDepthAttachmentOptimal;
        aspect = vk::ImageAspectFlagBits::eDepth;
        if (pair->stencil) {
            aspect |= vk::ImageAspectFlagBits::eStencil;
        }
    }
    for (u32 slot = 0; slot < u32(pairs.size()); ++slot) {
        const GraphicsPipeline* pipe = pairs[slot].first;
        DrawBindingContext& v = *pairs[slot].second;
        ShaderV2::ScratchTarget& target = pair->targets[slot];
        const vk::Image image = target.image;
        const vk::ImageLayout from = target.layout;
        const bool is_depth = pair->depth;
        scheduler.Record([image, from, aspect, attachment_layout,
                          is_depth](vk::CommandBuffer cmdbuf) {
            const bool undefined = from == vk::ImageLayout::eUndefined;
            const vk::ImageMemoryBarrier2 to_attachment{
                .srcStageMask = undefined ? vk::PipelineStageFlagBits2::eNone
                                          : vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = undefined ? vk::AccessFlagBits2::eNone
                                           : vk::AccessFlagBits2::eMemoryWrite,
                .dstStageMask = is_depth ? vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                               vk::PipelineStageFlagBits2::eLateFragmentTests
                                         : vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .dstAccessMask = is_depth
                                     ? vk::AccessFlagBits2::eDepthStencilAttachmentWrite
                                     : vk::AccessFlagBits2::eColorAttachmentWrite,
                .oldLayout = undefined ? vk::ImageLayout::eUndefined : from,
                .newLayout = attachment_layout,
                .image = image,
                .subresourceRange = {aspect, 0, 1, 0, 1},
            };
            cmdbuf.pipelineBarrier2(
                {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_attachment});
        });
        target.layout = attachment_layout;
        RenderState scratch{};
        if (pair->depth) {
            auto& depth = scratch.depth_stencil_attachment;
            depth.image_view = *target.view;
            depth.image_layout = attachment_layout;
            depth.clear_value = {0, 0, 0, 0};
            depth.has_depth = true;
            depth.depth_clear = true;
            if (pair->stencil) {
                depth.has_stencil = true;
                depth.stencil_clear = true;
            }
        } else {
            scratch.color_attachments[0] = {
                .image_view = *target.view,
                .image_layout = vk::ImageLayout::eColorAttachmentOptimal,
                .clear_value = {0, 0, 0, 0},
                .is_clear = 1,
            };
            scratch.num_color_attachments = 1;
        }
        scratch.width = state.width;
        scratch.height = state.height;
        scratch.num_layers = 1;
        scheduler.BeginRendering(scratch);
        UpdateDynamicState(pipe, is_indexed, v);
        EmitVertexBuffers(v);
        if (is_indexed) {
            EmitIndexBuffer(v);
        }
        RecordDrawBindings(*pipe, v);
        // BB_V2_TABLE_DRAW_ID: the scratch draw names the series' base row like the real one.
        MultiDrawEnsureTableRow(scheduler, *pipe, v.table_row);
        scheduler.Record([pipe, draw_command](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
            draw_command(cmdbuf);
        });
        scheduler.EndRendering();
    }

    // The copies, then one wait: the comparison is of the finished GPU output.
    v2_verify->CopyPair(*pair);
    scheduler.Finish();
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const auto* vs = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
    v2_verify->Compare(vs != nullptr ? vs->pgm_hash : 0, ps != nullptr ? ps->pgm_hash : 0,
                       *pair);

    // The real draw follows in a new command buffer: its pass, vertex and index binds, dynamic
    // state, descriptor set and push constants are all recorded after this point again.
    scheduler.GetDynamicState().Invalidate();
    scheduler.InvalidateCommandDedup();
    EmitVertexBuffers(ctx);
    if (is_indexed) {
        EmitIndexBuffer(ctx);
    }
}

} // namespace Vulkan
