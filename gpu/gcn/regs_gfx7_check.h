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
static_assert(offsetof(Gcn::Regs, depth_render_control) == Gcn::CompactRegIndex(40960) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_view) == Gcn::CompactRegIndex(40962) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_render_override) == Gcn::CompactRegIndex(40963) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_htile_data_base) == Gcn::CompactRegIndex(40965) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, screen_scissor) == Gcn::CompactRegIndex(40972) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_buffer) == Gcn::CompactRegIndex(40976) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ta_bc_base) == Gcn::CompactRegIndex(40992) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, window_offset) == Gcn::CompactRegIndex(41088) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, window_scissor) == Gcn::CompactRegIndex(41089) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_target_mask) == Gcn::CompactRegIndex(41102) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_shader_mask) == Gcn::CompactRegIndex(41103) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, generic_scissor) == Gcn::CompactRegIndex(41104) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_offset) == Gcn::CompactRegIndex(41218) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, blend_constants) == Gcn::CompactRegIndex(41221) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, stencil_control) == Gcn::CompactRegIndex(41227) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ps_inputs) == Gcn::CompactRegIndex(41361) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vs_output_config) == Gcn::CompactRegIndex(41393) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ps_input_ena) == Gcn::CompactRegIndex(41395) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, barycentric_control) == Gcn::CompactRegIndex(41400) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, shader_pos_format) == Gcn::CompactRegIndex(41411) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_export_format) == Gcn::CompactRegIndex(41413) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, blend_control) == Gcn::CompactRegIndex(41440) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_base_address) == Gcn::CompactRegIndex(41465) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_control) == Gcn::CompactRegIndex(41472) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_control) == Gcn::CompactRegIndex(41474) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, depth_shader_control) == Gcn::CompactRegIndex(41475) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, clipper_control) == Gcn::CompactRegIndex(41476) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, polygon_control) == Gcn::CompactRegIndex(41477) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, viewport_control) == Gcn::CompactRegIndex(41478) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vs_output_control) == Gcn::CompactRegIndex(41479) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_mode) == Gcn::CompactRegIndex(41616) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_onchip_control) == Gcn::CompactRegIndex(41617) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, mode_control) == Gcn::CompactRegIndex(41618) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_out_prim_type) == Gcn::CompactRegIndex(41627) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, index_buffer_type) == Gcn::CompactRegIndex(41631) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, stage_enable) == Gcn::CompactRegIndex(41685) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, ls_hs_config) == Gcn::CompactRegIndex(41686) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, tess_config) == Gcn::CompactRegIndex(41691) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_gs_instance_cnt) == Gcn::CompactRegIndex(41700) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_strmout_config) == Gcn::CompactRegIndex(41701) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, vgt_strmout_buffer_config) == Gcn::CompactRegIndex(41702) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, aa_config) == Gcn::CompactRegIndex(41720) * sizeof(u32));
static_assert(offsetof(Gcn::Regs, color_buffers) == Gcn::CompactRegIndex(41752) * sizeof(u32));

} // namespace Gcn::GeneratedCheck
