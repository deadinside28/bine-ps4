// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// generated from Mesa src/amd/registers/gfx7.json by tools/gen_gcn_tables.py; do not edit.
// static_asserts: the size of every generated block and the word offset of every
// top-level register against the Mesa gfx7 database.
#pragma once

#include <bit>
#include <cstddef>
#include <type_traits>

namespace Gcn::GeneratedCheck {

static_assert(sizeof(VsOutputConfig) == 4);

static_assert(sizeof(PsInputControl) == 4);

static_assert(sizeof(PsInput) == 4);

static_assert(sizeof(BarycentricControl) == 4);

static_assert(sizeof(ShaderPosFormat) == 4);

static_assert(sizeof(ClipperControl) == 4);

static_assert(sizeof(PolygonControl) == 4);

static_assert(sizeof(VsOutputControl) == 4);

static_assert(sizeof(ModeControl) == 4);

static_assert(sizeof(ViewportControl) == 4);

static_assert(sizeof(AaConfig) == 4);

static_assert(sizeof(ShaderStageEnable) == 4);

static_assert(sizeof(GsInstances) == 4);

static_assert(sizeof(RingOffset) == 4);

static_assert(sizeof(GsOutPrimitiveType) == 4);

static_assert(sizeof(GsMode) == 4);

static_assert(sizeof(GsOnchip) == 4);

static_assert(sizeof(StreamOutControl) == 4);

static_assert(sizeof(StreamOutConfig) == 4);

static_assert(sizeof(StreamOutBufferConfig) == 4);

static_assert(sizeof(LsHsConfig) == 4);

static_assert(sizeof(TessellationConfig) == 4);

static_assert(sizeof(BlendControl) == 4);

static_assert(sizeof(ColorControl) == 4);

static_assert(sizeof(DepthShaderControl) == 4);

static_assert(sizeof(DepthControl) == 4);

static_assert(sizeof(StencilControl) == 4);

static_assert(sizeof(DepthRenderControl) == 4);

static_assert(sizeof(DepthView) == 4);

static_assert(sizeof(DepthRenderOverride) == 4);

static_assert(sizeof(Eqaa) == 4);

// Word offsets of the registers the Regs union names.
static_assert(offsetof(Gcn::Regs, depth_render_control) == 40960 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_view) == 40962 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_render_override) == 40963 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_htile_data_base) == 40965 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, screen_scissor) == 40972 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_buffer) == 40976 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ta_bc_base) == 40992 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, window_offset) == 41088 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, window_scissor) == 41089 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_target_mask) == 41102 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_shader_mask) == 41103 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, generic_scissor) == 41104 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_offset) == 41218 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, blend_constants) == 41221 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, stencil_control) == 41227 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ps_inputs) == 41361 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vs_output_config) == 41393 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ps_input_ena) == 41395 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, barycentric_control) == 41400 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, shader_pos_format) == 41411 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_export_format) == 41413 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, blend_control) == 41440 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_base_address) == 41465 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_control) == 41472 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_control) == 41474 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_shader_control) == 41475 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, clipper_control) == 41476 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, polygon_control) == 41477 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, viewport_control) == 41478 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vs_output_control) == 41479 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_mode) == 41616 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_onchip_control) == 41617 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, mode_control) == 41618 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_out_prim_type) == 41627 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_buffer_type) == 41631 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, stage_enable) == 41685 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ls_hs_config) == 41686 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, tess_config) == 41691 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_instance_cnt) == 41700 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_strmout_config) == 41701 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_strmout_buffer_config) == 41702 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, aa_config) == 41720 * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_buffers) == 41752 * sizeof(u32));

} // namespace Gcn::GeneratedCheck
