// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: deterministic pipeline and pass state derived from Gcn::Regs alone. The
// game's own GX threads and the GPU thread both call these; nothing here reads a cache, takes a
// lock or records a command, so an answer is a pure function of the register file.
#pragma once

#include <bit>
#include <span>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_rendering_formats.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

namespace GameVkDirect {

/// A fixed-function pipeline state hash over the fields GraphicsPipelineKey takes from the
/// registers (the attachment formats/samples, blend, logic op, primitive assembly, clip and
/// depth format). Target addresses, extents, viewports, scissors and the depth/stencil test
/// (dynamic state) are not part of it. The same registers always give the same value on the
/// recording and on the consuming side.
[[nodiscard]] u64 HashGamePipelineStaticState(const Gcn::Regs& regs, u32 prim_topology) noexcept;

/// The same hash without the parts derived from colour/depth attachment formats: a sliced DCB
/// that never wrote a CB_COLOR* / DB_* register still names the shader pair and the remaining
/// static state, and the (vs, ps) template may supply the formats.
[[nodiscard]] u64 HashGamePipelineStaticStateNoFormats(const Gcn::Regs& regs,
                                                       u32 prim_topology) noexcept;

/// Render-target and depth/stencil target identity: attachment base addresses and extents
/// CB_TARGET_MASK/CB_SHADER_MASK select, depth/stencil addresses, the screen scissor and the
/// colour/depth views. A command buffer that continues a pass may not change any of them.
[[nodiscard]] u64 HashInheritedPassState(const Gcn::Regs& regs) noexcept;

/// Dynamic state the secondary emits itself (viewports, scissors, depth/stencil, blend
/// constants, depth bias, primitive assembly, line width). Returns 0 for a state that cannot be
/// expressed (the recorder then refuses the draw).
[[nodiscard]] u64 HashDynamicBaseState(const Gcn::Regs& regs) noexcept;

/// The Vulkan attachment formats/samples a pipeline for these registers is created with. Mirrors
/// FillPipelineRenderingFormats' input side (CB_COLOR*_INFO, CB_TARGET_MASK, DB_Z_INFO,
/// DB_STENCIL_INFO, CB_SHADER_MASK). False: the registers name no attachment at all.
/// Templated so a test can answer the device queries without an Instance; the port calls the
/// Instance overload below.
template <typename InstanceLike>
bool BuildFormatsFromRegsImpl(const InstanceLike& instance, const Gcn::Regs& regs,
                              PipelineRenderingFormats& out,
                              bool* out_invalid = nullptr) noexcept {
    out = {};
    if (out_invalid != nullptr) {
        *out_invalid = false;
    }
    const auto fail_invalid = [out_invalid] {
        if (out_invalid != nullptr) {
            *out_invalid = true;
        }
        return false;
    };
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const u32 shader_mask = regs.color_shader_mask.raw;
    // CB_SHADER_MASK names the targets the fragment stage writes; CB_TARGET_MASK the bound
    // ones. The pipeline's attachment count is the highest one either names.
    u32 num_color = 0;
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const bool named = (shader_mask >> (i * 4)) & 0xf;
        const bool bound =
            !color_disabled && regs.color_buffers[i] && regs.color_target_mask.GetMask(i) != 0;
        if (!named || !bound) {
            continue;
        }
        num_color = i + 1;
        const Gcn::ColorBuffer& cb = regs.color_buffers[i];
        const vk::Format color_vk_format =
            GcnToVk::TrySurfaceFormat(cb.GetDataFmt(), cb.GetNumberFmt());
        if (color_vk_format == vk::Format::eUndefined) {
            return fail_invalid(); // a corrupted format must not stop the game's walk
        }
        out.color_formats[i] = instance.GetSupportedFormat(
            color_vk_format, vk::FormatFeatureFlagBits2::eColorAttachment);
        if (out.color_formats[i] == vk::Format::eUndefined) {
            return fail_invalid();
        }
        const u32 cb_samples = cb.NumSamples();
        if (cb_samples != 0 && (!std::has_single_bit(cb_samples) || cb_samples > 16u)) {
            return fail_invalid();
        }
        out.color_samples[i] =
            cb_samples != 0
                ? GcnToVk::NumSamples(cb_samples, instance.GetColorSampleCounts())
                : vk::SampleCountFlagBits::e1;
    }
    out.num_color_attachments = num_color;
    out.sample_counts = vk::AttachmentSampleCountInfoAMD{};
    out.sample_counts.colorAttachmentCount = num_color;
    out.sample_counts.pColorAttachmentSamples = out.color_samples.data();
    const Gcn::DepthBuffer& db = regs.depth_buffer;
    const u32 db_samples = db.NumSamples();
    if (db_samples != 0 && (!std::has_single_bit(db_samples) || db_samples > 16u)) {
        return fail_invalid();
    }
    const vk::Format depth_vk_format =
        GcnToVk::TryDepthFormat(db.z_info.format, db.stencil_info.format);
    if ((db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid ||
         db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid) &&
        depth_vk_format == vk::Format::eUndefined) {
        return fail_invalid(); // a corrupted depth/stencil pair must not stop the game's walk
    }
    out.sample_counts.depthStencilAttachmentSamples = GcnToVk::NumSamples(
        db_samples != 0 ? db_samples : 1u, instance.GetDepthSampleCounts());
    out.mixed_depth_samples = instance.IsMixedDepthSamplesSupported();
    out.rasterization_samples = GcnToVk::NumSamples(
        db_samples != 0 ? db_samples : 1u,
        instance.GetColorSampleCounts() & instance.GetDepthSampleCounts());
    out.depth_format = db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid
                           ? instance.GetSupportedFormat(
                                 depth_vk_format, vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
                           : vk::Format::eUndefined;
    if (db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid &&
        out.depth_format == vk::Format::eUndefined) {
        return fail_invalid();
    }
    out.stencil_format =
        db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid
            ? instance.GetSupportedFormat(depth_vk_format,
                                          vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
            : vk::Format::eUndefined;
    if (db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid &&
        out.stencil_format == vk::Format::eUndefined) {
        return fail_invalid();
    }
    return num_color != 0 || out.depth_format != vk::Format::eUndefined ||
           out.stencil_format != vk::Format::eUndefined;
}

[[nodiscard]] bool BuildFormatsFromRegs(const Instance& instance, const Gcn::Regs& regs,
                                       PipelineRenderingFormats& out,
                                       bool* out_invalid = nullptr) noexcept;

/// Hash of the attachment formats/samples of a pass (the formats hash Compare passes use).
[[nodiscard]] u64 HashRenderingFormats(const PipelineRenderingFormats& formats) noexcept;
/// Whether two descriptions name the same attachment formats and sample counts (VUIDs
/// 06774/06775/06053: a secondary's inheritance info must repeat the primary's exactly).
[[nodiscard]] bool SameRenderingFormats(const PipelineRenderingFormats& a,
                                        const PipelineRenderingFormats& b) noexcept;

/// Whether the hash above covers every register word (VB/IB and dynamic state) the recorder
/// reads. `known` marks registers the shadow has seen written (or a CLEAR_STATE reset).
[[nodiscard]] bool DynamicStateKnown(std::span<const u64> known, u32 known_words) noexcept;
/// Whether the index/VGT registers an indexed or instanced draw needs were seen.
[[nodiscard]] bool DrawStateKnown(std::span<const u64> known, u32 known_words,
                                  bool indexed) noexcept;

/// Emits the dynamic state a secondary recorded for this register file (viewport/scissor with
/// the published target scale, depth/stencil, depth bias, stencil refs, blend constants, line
/// width, primitive assembly). `depth_bounds` / `color_write_mask` name the dynamic states the
/// device's pipeline layout declares; `write_masks` is the pipeline's colour write mask.
struct DynamicDeviceCaps {
    u32 max_viewport_width = 16384;
    u32 max_viewport_height = 16384;
    bool depth_range_unrestricted = false;
    bool depth_bounds = false;
    bool color_write_mask = false;
    bool dynamic_vertex_input = false;
    bool list_restart = false;
    bool patch_list_restart = false;
};

void EmitDynamicState(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                      const float target_scale[2], const DynamicDeviceCaps& caps,
                      const vk::ColorComponentFlags* write_masks) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
