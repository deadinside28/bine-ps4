// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the pure functions the game threads and the GPU thread share (state hashes,
// attachment formats, the known-register checks), the lock-free directory and its seqlock, and
// the no-op behaviour of the prep arena and the PM4 hooks without an Instance. No Vulkan device.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_set>
#include <vector>

#include "gcn/regs.h"
#include "render/game_vk_caches.h"
#include "render/game_vk_directory.h"
#include "render/game_vk_execute.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_state.h"
#include "render/game_vk_stream.h"
#include "render/pipeline_store.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "layer/bblayer_gpu_memory.h"
#include "shader/frontend/fetch_shader.h"

namespace GVK = Vulkan::GameVkDirect;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr u32 kKnownWords = (Gcn::Regs::NumRegs + 63) / 64;

void ClearKnownBit(std::array<u64, kKnownWords>& known, u32 word) {
    known[word / 64] &= ~(u64{1} << (word % 64));
}

/// The device queries BuildFormatsFromRegsImpl and FillPipelineRenderingFormatsImpl ask.
struct MockInstance {
    vk::SampleCountFlags samples = vk::SampleCountFlagBits::e1 | vk::SampleCountFlagBits::e2 |
                                   vk::SampleCountFlagBits::e4 | vk::SampleCountFlagBits::e8;
    bool mixed_depth_samples = true;

    [[nodiscard]] vk::Format GetSupportedFormat(vk::Format format,
                                                vk::FormatFeatureFlags2) const {
        return format;
    }
    [[nodiscard]] bool IsFormatSupported(vk::Format, vk::FormatFeatureFlags2) const {
        return true;
    }
    [[nodiscard]] vk::SampleCountFlags GetColorSampleCounts() const {
        return samples;
    }
    [[nodiscard]] vk::SampleCountFlags GetDepthSampleCounts() const {
        return samples;
    }
    [[nodiscard]] bool IsMixedDepthSamplesSupported() const {
        return mixed_depth_samples;
    }
};

void TestStaticHashes() {
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    regs.vs_program.address = 0x10;
    regs.ps_program.address = 0x20;
    const u32 prim = u32(Gcn::PrimitiveType::TriangleList);
    const u64 statics = GVK::HashGamePipelineStaticState(regs, prim);
    const u64 plain = GVK::HashGamePipelineStaticStateNoFormats(regs, prim);
    const u64 inherited = GVK::HashInheritedPassState(regs);
    const u64 dynamic = GVK::HashDynamicBaseState(regs);
    Check(statics != plain, "the formats change the static hash");

    const auto changed = [&] {
        Gcn::Regs copy;
        std::memcpy(&copy, &regs, sizeof(regs));
        return copy;
    };

    // The user data of a program is part of the draw's push constants, not of the pipeline.
    Gcn::Regs user_data = changed();
    user_data.vs_program.user_data[0] ^= 0xFFFFFFFFu;
    user_data.ps_program.user_data[7] = 0xDEADBEEFu;
    Check(GVK::HashGamePipelineStaticState(user_data, prim) == statics,
          "vs/ps user data does not change the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(user_data, prim) == plain,
          "user data does not change the no-formats hash");
    Check(GVK::HashInheritedPassState(user_data) == inherited,
          "user data does not change the inherited pass hash");
    Check(GVK::HashDynamicBaseState(user_data) == dynamic,
          "user data does not change the dynamic base hash");

    // CB_BLEND0_CONTROL is baked into the pipeline.
    Gcn::Regs blend = changed();
    blend.reg_array[0xA1E0] ^= 1;
    Check(GVK::HashGamePipelineStaticState(blend, prim) != statics,
          "blend_control changes the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(blend, prim) != plain,
          "blend_control changes the no-formats hash");
    Check(GVK::HashInheritedPassState(blend) == inherited,
          "blend_control is not inherited pass state");

    // DB_DEPTH_CONTROL is emitted per draw; it is not a pipeline static. Without a depth target
    // the test stays off and Vulkan ignores the compare op, so the hash must not move.
    Gcn::Regs depth = changed();
    depth.depth_control.depth_enable = 1;
    Check(GVK::HashGamePipelineStaticState(depth, prim) == statics,
          "depth_control is not a static hash input");
    Check(GVK::HashInheritedPassState(depth) == inherited,
          "depth_control is not inherited pass state");
    Check(GVK::HashDynamicBaseState(depth) == dynamic,
          "an inactive depth test is not dynamic base state");
    depth.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    depth.depth_buffer.z_read_base = 4;
    Check(GVK::HashDynamicBaseState(depth) != dynamic,
          "a live depth test changes the dynamic base hash");

    // DB_RENDER_CONTROL: only the clear bits EmitDynamicState reads are dynamic state, and a
    // depth clear only matters while a depth write is enabled.
    Gcn::Regs render_control = changed();
    render_control.reg_array[0xA000] ^= 1; // depth_clear_enable, no depth write
    Check(GVK::HashGamePipelineStaticState(render_control, prim) == statics,
          "depth_render_control is not a static hash input");
    Check(GVK::HashInheritedPassState(render_control) == inherited,
          "depth_render_control is not inherited pass state");
    Check(GVK::HashDynamicBaseState(render_control) == dynamic,
          "an inactive depth clear is not dynamic base state");
    Gcn::Regs depth_clear = changed();
    depth_clear.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    depth_clear.depth_buffer.z_read_base = 4;
    depth_clear.depth_control.depth_enable = 1;
    depth_clear.depth_control.depth_write_enable = 1;
    const u64 depth_write_hash = GVK::HashDynamicBaseState(depth_clear);
    depth_clear.depth_render_control.depth_clear_enable = true;
    Check(GVK::HashDynamicBaseState(depth_clear) != depth_write_hash,
          "a live depth clear changes the dynamic base hash");

    // CB_TARGET_MASK selects the attachments: formats are static, the mask is inherited state.
    Gcn::Regs mask = changed();
    mask.color_target_mask.raw ^= 0xF;
    Check(GVK::HashGamePipelineStaticState(mask, prim) != statics,
          "color_target_mask changes the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(mask, prim) == plain,
          "color_target_mask is not part of the no-formats hash");
    Check(GVK::HashInheritedPassState(mask) != inherited,
          "color_target_mask changes the inherited pass hash");
    Check(GVK::HashDynamicBaseState(mask) == dynamic,
          "color_target_mask is not dynamic base state");

    // PA_CL_VPORT_xSCALE is dynamic state the secondary emits itself.
    Gcn::Regs viewport = changed();
    viewport.viewports[0].xscale = 1.0f;
    viewport.viewports[0].xoffset = 2.0f;
    Check(GVK::HashGamePipelineStaticState(viewport, prim) == statics,
          "viewports do not change the static hash");
    Check(GVK::HashInheritedPassState(viewport) == inherited,
          "viewports do not change the inherited pass hash");
    Check(GVK::HashDynamicBaseState(viewport) != dynamic,
          "viewports change the dynamic base hash");

    // The target address is pass identity, not pipeline state.
    Gcn::Regs target = changed();
    target.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    target.color_buffers[0].base_address = 0x1234;
    target.color_buffers[0].info.format = u32(Gcn::DataFormat::Format8_8_8_8);
    Check(GVK::HashInheritedPassState(target) != inherited,
          "a colour target address changes the inherited pass hash");

    // VGT_PRIMITIVE_TYPE no longer splits a span, so the dynamic hash must name it: the
    // secondary derives cull mode, front face and primitive restart from this register.
    Gcn::Regs topology = changed();
    topology.primitive_type = Gcn::PrimitiveType::TriangleStrip;
    Check(GVK::HashDynamicBaseState(topology) != dynamic,
          "primitive_type changes the dynamic base hash");
    Check(GVK::HashGamePipelineStaticState(topology, prim) == statics,
          "primitive_type alone is not a static hash input");

    // SPI_SHADER_Z_FORMAT and DB_SHADER_CONTROL choose the depth export/rasterisation shape:
    // both belong to the formats half of the pipeline key.
    Gcn::Regs z_format = changed();
    z_format.reg_array[0xA1C4] ^= 0x40; // SPI_SHADER_Z_FORMAT
    Check(GVK::HashGamePipelineStaticState(z_format, prim) != statics,
          "SPI_SHADER_Z_FORMAT changes the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(z_format, prim) == plain,
          "SPI_SHADER_Z_FORMAT is part of the formats half");
    Gcn::Regs shader_control = changed();
    shader_control.reg_array[0xA203] ^= 1; // DB_SHADER_CONTROL
    Check(GVK::HashGamePipelineStaticState(shader_control, prim) != statics,
          "DB_SHADER_CONTROL changes the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(shader_control, prim) == plain,
          "DB_SHADER_CONTROL is part of the formats half");
}

/// The v2 stage modules are keyed by more than the fixed-function state: the fragment inputs,
/// the vertex exports/clip planes and the instance step rates must split the static hash (and
/// the seed snapshot must carry them), while viewport/scissor state must not. A written module
/// word that names another module excludes a sliced DCB's candidate (SnapshotMatchesWrittenStatics).
void TestModuleInputsInStaticHash() {
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    regs.vs_program.address = 0x11000;
    regs.ps_program.address = 0x22000;
    regs.primitive_type = Gcn::PrimitiveType::TriangleList;
    regs.num_interp = 2;
    regs.ps_inputs[0].input_offset = 3;
    regs.ps_inputs[1].flat_shade = 1;
    regs.ps_inputs[1].input_offset = 7;
    const u32 prim = u32(regs.primitive_type);
    const u64 statics = GVK::HashGamePipelineStaticState(regs, prim);
    const u64 plain = GVK::HashGamePipelineStaticStateNoFormats(regs, prim);

    const auto changed = [&] {
        Gcn::Regs copy;
        std::memcpy(&copy, &regs, sizeof(regs));
        return copy;
    };
    const auto must_split = [&](Gcn::Regs variant, const char* what) {
        Check(GVK::HashGamePipelineStaticState(variant, prim) != statics, what);
        Check(GVK::HashGamePipelineStaticStateNoFormats(variant, prim) != plain, what);
    };
    {
        Gcn::Regs v = changed();
        v.ps_input_ena.sample_coverage_ena = 1;
        must_split(v, "SPI_PS_INPUT_ENA changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.ps_input_addr.persp_center_ena = 1;
        must_split(v, "SPI_PS_INPUT_ADDR changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.ps_inputs[1].flat_shade = 0;
        must_split(v, "SPI_PS_INPUT_CNTL changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.num_interp = 1;
        must_split(v, "SPI_PS_IN_CONTROL changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.barycentric_control.front_face_all_bits = 1;
        must_split(v, "SPI_BARYC_CNTL changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.shader_pos_format.pos0 = Gcn::ShaderExportComp::FourComp;
        must_split(v, "SPI_SHADER_POS_FORMAT changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.vs_output_control.use_vtx_point_size = 1;
        must_split(v, "PA_CL_VS_OUT_CNTL changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.clipper_control.user_clip_plane_enable = 1;
        v.clip_user_data[0].data_x = 0x3F800000;
        must_split(v, "an enabled user clip plane changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.vgt_instance_step_rate_0 = 4;
        must_split(v, "VGT_INSTANCE_STEP_RATE_0 changes the static hash");
    }
    {
        Gcn::Regs v = changed();
        v.ps_input_ena.sample_coverage_ena = 1;
        v.ps_input_addr.sample_coverage_ena = 1;
        v.aa_config.msaa_num_samples = 2;
        must_split(v, "the sample count changes the static hash when coverage selects it");
    }
    // State the module ignores and dynamic state must not split an entry.
    {
        Gcn::Regs v = changed();
        v.clip_user_data[0].data_x = 0x3F800000;
        Check(GVK::HashGamePipelineStaticState(v, prim) == statics,
              "a plane without an enabled mask leaves the hash alone");
        v.aa_config.msaa_num_samples = 2;
        Check(GVK::HashGamePipelineStaticState(v, prim) == statics,
              "AA_CONFIG without sample coverage leaves the hash alone");
    }
    {
        Gcn::Regs v = changed();
        v.viewports[0].xscale = 1.0f;
        v.screen_scissor.top_left_x = 3;
        Check(GVK::HashGamePipelineStaticState(v, prim) == statics,
              "viewport and scissor are dynamic state");
    }

    Check(GVK::InSnapshotRanges(0xA16F) && GVK::InSnapshotRanges(0xA191) &&
              GVK::InSnapshotRanges(0xA1C3) && GVK::InSnapshotRanges(0xA2A8) &&
              GVK::InSnapshotRanges(0xA2F8),
          "the snapshot ranges name the module input words");
    GVK::PipelineRegSnapshot snap;
    GVK::CaptureRegSnapshot(regs, snap);
    Gcn::Regs applied;
    applied.SetDefaults();
    GVK::ApplyRegSnapshot(snap, applied);
    applied.vs_program = regs.vs_program;
    applied.ps_program = regs.ps_program;
    Check(GVK::HashGamePipelineStaticState(applied, prim) == statics,
          "the snapshot reproduces the module inputs");

    // A written module word that names another module contradicts the snapshot; a written word
    // outside the module's inputs (an unused SPI_PS_INPUT_CNTL slot, a plane without an enabled
    // mask) does not.
    std::array<u64, kKnownWords> written{};
    Gcn::Regs other = regs;
    other.ps_inputs[1].flat_shade = 0;
    written[0xA192 / 64] |= u64{1} << (0xA192 % 64); // SPI_PS_INPUT_CNTL_1
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, other, written, Gcn::Regs::NumRegs),
          "a written SPI_PS_INPUT_CNTL names the module");
    std::fill(written.begin(), written.end(), 0);
    Gcn::Regs unused = regs;
    unused.ps_inputs[5].flat_shade = 1;
    written[0xA196 / 64] |= u64{1} << (0xA196 % 64); // beyond num_interp
    Check(GVK::SnapshotMatchesWrittenStatics(snap, unused, written, Gcn::Regs::NumRegs),
          "an unused interpolant slot is not module content");
    std::fill(written.begin(), written.end(), 0);
    Gcn::Regs plane = regs;
    plane.clip_user_data[0].data_x = 0x3F800000;
    written[0xA16F / 64] |= u64{1} << (0xA16F % 64);
    Check(GVK::SnapshotMatchesWrittenStatics(snap, plane, written, Gcn::Regs::NumRegs),
          "a plane with no enabled mask is not module content");
    Gcn::Regs clip = changed();
    clip.clipper_control.user_clip_plane_enable = 1;
    GVK::PipelineRegSnapshot clip_snap;
    GVK::CaptureRegSnapshot(clip, clip_snap);
    Check(!GVK::SnapshotMatchesWrittenStatics(clip_snap, plane, written, Gcn::Regs::NumRegs),
          "a written plane of an enabled mask names the module");
}

/// The attachment formats BuildFormatsFromRegsImpl derives must be the ones the same registers
/// give FillPipelineRenderingFormatsImpl through a GraphicsPipelineKey.
/// Target addresses are inherited pass state: the same pipeline is drawn into double-buffered
/// attachments and shadow cascades. The static and dynamic hashes must not move with them; only
/// the inherited pass hash names those addresses.
void TestHashesIndependentOfTargetAddresses() {
    Gcn::Regs base;
    base.SetDefaults();
    base.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    base.vs_program.address = 0x10;
    base.ps_program.address = 0x20;
    base.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    base.color_target_mask.raw = 0xF;
    base.color_shader_mask.raw = 0xF;
    base.color_buffers[0].base_address = 0x4000;
    base.color_buffers[0].info.format = u32(Gcn::DataFormat::Format8_8_8_8);
    base.color_buffers[0].info.number_type = u32(Gcn::NumberFormat::Unorm);
    base.color_buffers[0].pitch.tile_max = 0xFF;
    base.color_buffers[0].slice.tile_max = 0xFF;
    base.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    base.depth_buffer.z_read_base = 0x8000;
    base.depth_buffer.z_write_base = 0x8000;
    base.depth_buffer.depth_size.pitch_tile_max = 0xFF;
    base.depth_buffer.depth_size.height_tile_max = 0xFF;
    base.depth_view.slice_start = 0;
    base.depth_view.slice_max = 0;

    Gcn::Regs moved;
    std::memcpy(&moved, &base, sizeof(base));
    moved.color_buffers[0].base_address = 0x5000;
    moved.depth_buffer.z_read_base = 0x9000;
    moved.depth_buffer.z_write_base = 0xA000;
    moved.depth_view.slice_start = 1;

    const u32 prim = u32(base.primitive_type);
    Check(GVK::HashGamePipelineStaticState(base, prim) ==
              GVK::HashGamePipelineStaticState(moved, prim),
          "target addresses do not change the static hash");
    Check(GVK::HashDynamicBaseState(base) == GVK::HashDynamicBaseState(moved),
          "target addresses do not change the dynamic base hash");
    Check(GVK::HashInheritedPassState(base) != GVK::HashInheritedPassState(moved),
          "target addresses change the inherited pass hash");
}

void TestFormatsMatchKey() {
    const MockInstance instance;
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_target_mask.raw = 0xFF;
    regs.color_shader_mask.raw = 0xFF;
    for (u32 i = 0; i < 2; ++i) {
        regs.color_buffers[i].base_address = 0x100 + i;
        regs.color_buffers[i].info.format = u32(Gcn::DataFormat::Format8_8_8_8);
        regs.color_buffers[i].info.number_type = u32(Gcn::NumberFormat::Unorm);
        regs.color_buffers[i].attrib.num_fragments_log2 = 2; // 4 samples
        regs.color_buffers[i].pitch.tile_max = 0xFF;
        regs.color_buffers[i].slice.tile_max = 0xFF;
    }
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    regs.depth_buffer.z_info.num_samples = 2; // 4 samples
    regs.depth_buffer.z_read_base = 0x1000;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.stencil_read_base = 0x2000;
    regs.depth_buffer.depth_size.pitch_tile_max = 0xFF;
    regs.depth_buffer.depth_size.height_tile_max = 0xFF;

    Vulkan::PipelineRenderingFormats from_regs;
    const bool ok = GVK::BuildFormatsFromRegsImpl(instance, regs, from_regs);
    Check(ok, "the registers name attachments");

    Vulkan::GraphicsPipelineKey key;
    key.num_color_attachments = 2;
    for (u32 i = 0; i < 2; ++i) {
        key.color_buffers[i].data_format = regs.color_buffers[i].GetDataFmt();
        key.color_buffers[i].num_format = regs.color_buffers[i].GetNumberFmt();
        key.color_samples[i] = u8(regs.color_buffers[i].NumSamples());
    }
    key.depth_samples = u8(regs.depth_buffer.NumSamples());
    key.num_samples = key.depth_samples;
    for (const u8 samples : key.color_samples) {
        key.num_samples = std::max(key.num_samples, samples);
    }
    key.z_format = regs.depth_buffer.z_info.format;
    key.stencil_format = regs.depth_buffer.stencil_info.format;
    Vulkan::PipelineRenderingFormats from_key;
    Vulkan::FillPipelineRenderingFormatsImpl(instance, key, from_key);

    Check(GVK::SameRenderingFormats(from_regs, from_key),
          "BuildFormatsFromRegsImpl matches GraphicsPipelineKey");
    Check(GVK::HashRenderingFormats(from_regs) == GVK::HashRenderingFormats(from_key),
          "the formats hash matches the key's formats");
    Check(from_regs.num_color_attachments == 2, "two colour attachments");
    Check(from_regs.rasterization_samples == vk::SampleCountFlagBits::e4, "four samples");

    // A motion pipeline adds the attachment the registers cannot name: BuildFormatsFromRegs
    // must declare the same R32G32_UINT slot FillMotionTarget puts into the key, or Path A's
    // formats hash never matches the motion entry.
    Vulkan::GraphicsPipelineKey motion_key;
    motion_key.mrt_mask = 0x3;
    motion_key.num_color_attachments = 2;
    for (u32 i = 0; i < 2; ++i) {
        motion_key.color_buffers[i] = key.color_buffers[i];
        motion_key.color_samples[i] = key.color_samples[i];
    }
    motion_key.depth_samples = key.depth_samples;
    motion_key.num_samples = key.num_samples;
    motion_key.z_format = key.z_format;
    motion_key.stencil_format = key.stencil_format;
    Vulkan::PipelineStore::FillMotionTarget(motion_key);
    Vulkan::PipelineRenderingFormats motion_from_key;
    Vulkan::FillPipelineRenderingFormatsImpl(instance, motion_key, motion_from_key);
    Vulkan::PipelineRenderingFormats motion_from_regs;
    bool motion_invalid = false;
    Check(GVK::BuildFormatsFromRegsImpl(instance, regs, motion_from_regs, &motion_invalid, true) &&
              !motion_invalid,
          "the registers also name the motion attachment");
    Check(GVK::SameRenderingFormats(motion_from_regs, motion_from_key),
          "BuildFormatsFromRegsImpl matches a motion GraphicsPipelineKey");
    Check(GVK::HashRenderingFormats(motion_from_regs) ==
              GVK::HashRenderingFormats(motion_from_key),
          "the motion formats hash matches the key's formats");
    Check(motion_from_regs.num_color_attachments == 8 &&
              motion_from_regs.color_formats[Shader::MotionVectors::Output] ==
                  vk::Format::eR32G32Uint &&
              motion_from_regs.color_samples[Shader::MotionVectors::Output] ==
                  vk::SampleCountFlagBits::e1,
          "the motion attachment is R32G32_UINT at the key's slot, one sample");
    Check(from_regs.depth_format != vk::Format::eUndefined, "a depth format");
    Check(from_regs.stencil_format != vk::Format::eUndefined, "a stencil format");
    Check(from_regs.sample_counts.colorAttachmentCount == 2, "the AMD chain names both colours");
    Check(from_regs.sample_counts.depthStencilAttachmentSamples ==
              vk::SampleCountFlagBits::e4,
          "the depth samples reach the chain");

    // Every field the hash covers moves it.
    Vulkan::PipelineRenderingFormats other = from_regs;
    other.color_formats[0] = vk::Format::eR16G16B16A16Sfloat;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "a colour format changes the formats hash");
    other = from_regs;
    other.color_samples[1] = vk::SampleCountFlagBits::e2;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "a per-attachment sample count changes the formats hash");
    other = from_regs;
    other.depth_format = vk::Format::eD16Unorm;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "a depth format changes the formats hash");
    other = from_regs;
    other.stencil_format = vk::Format::eUndefined;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "a stencil format changes the formats hash");
    other = from_regs;
    other.rasterization_samples = vk::SampleCountFlagBits::e2;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "the rasterization samples change the formats hash");
    other = from_regs;
    other.num_color_attachments = 1;
    Check(GVK::HashRenderingFormats(other) != GVK::HashRenderingFormats(from_regs),
          "the attachment count changes the formats hash");

    // No attachment at all is a refusal, not an empty pass, and not corrupt state.
    Gcn::Regs empty;
    empty.SetDefaults();
    Vulkan::PipelineRenderingFormats none;
    bool empty_invalid = true;
    Check(!GVK::BuildFormatsFromRegsImpl(instance, empty, none, &empty_invalid) && !empty_invalid,
          "registers without a target name no pass and are not corrupt");
}

/// A DCB corrupted by the game may name a format the port has never seen: the walkers must
/// refuse the draw, not stop the port with an assertion deep in the format table.
void TestFormatsSafeOnCorruptState() {
    const MockInstance instance;
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_target_mask.raw = 1;
    regs.color_shader_mask.raw = 1;
    regs.color_buffers[0].base_address = 0x100;
    regs.color_buffers[0].info.format = 28; // not a DataFormat at all (the live crash)
    regs.color_buffers[0].info.number_type = u32(Gcn::NumberFormat::Uint);
    Vulkan::PipelineRenderingFormats out;
    bool invalid = false;
    Check(!GVK::BuildFormatsFromRegsImpl(instance, regs, out, &invalid) && invalid,
          "an unknown colour format is refused as corrupt without asserting");

    // A valid colour target and a depth buffer without samples: one sample, not NumSamples(0).
    Gcn::Regs valid;
    std::memcpy(&valid, &regs, sizeof(valid));
    valid.color_buffers[0].info.format = u32(Gcn::DataFormat::Format8_8_8_8);
    valid.color_buffers[0].info.number_type = u32(Gcn::NumberFormat::Unorm);
    valid.depth_buffer.z_info.num_samples = 0;
    valid.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Invalid;
    valid.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Invalid;
    invalid = true;
    Check(GVK::BuildFormatsFromRegsImpl(instance, valid, out, &invalid) && !invalid,
          "a zero depth sample count means one sample");
    Check(out.sample_counts.depthStencilAttachmentSamples == vk::SampleCountFlagBits::e1,
          "the depth attachment says one sample");
    Check(out.rasterization_samples == vk::SampleCountFlagBits::e1,
          "the rasterization samples say one");

    // An unknown depth format (the 2-bit field has an unused value 2) is a refused draw, not an
    // UNREACHABLE.
    Gcn::Regs bad_depth;
    std::memcpy(&bad_depth, &valid, sizeof(bad_depth));
    bad_depth.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat(2);
    invalid = false;
    Check(!GVK::BuildFormatsFromRegsImpl(instance, bad_depth, out, &invalid) && invalid,
          "an unknown depth format is refused as corrupt");
    Gcn::Regs depth_no_stencil;
    std::memcpy(&depth_no_stencil, &valid, sizeof(depth_no_stencil));
    depth_no_stencil.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    depth_no_stencil.depth_buffer.stencil_info.format =
        Gcn::DepthBuffer::StencilFormat::Invalid;
    invalid = true;
    Check(GVK::BuildFormatsFromRegsImpl(instance, depth_no_stencil, out, &invalid) && !invalid,
          "a depth target without stencil still builds");
    Check(out.depth_format != vk::Format::eUndefined &&
              out.stencil_format == vk::Format::eUndefined,
          "only the depth aspect is exported");

    // The device refusing a format is also a refusal, not an eUndefined attachment.
    struct NoFormatInstance : MockInstance {
        [[nodiscard]] vk::Format GetSupportedFormat(vk::Format,
                                                    vk::FormatFeatureFlags2) const {
            return vk::Format::eUndefined;
        }
    } no_format;
    invalid = false;
    Check(!GVK::BuildFormatsFromRegsImpl(no_format, valid, out, &invalid) && invalid,
          "a device without the format refuses the pass as corrupt");
}

void TestKnownState() {
    std::array<u64, kKnownWords> known{};
    Check(!GVK::DynamicStateKnown(known, Gcn::Regs::NumRegs), "an empty file is unknown");
    Check(!GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false), "no draw state is known");

    known.fill(~0ull);
    Check(GVK::DynamicStateKnown(known, Gcn::Regs::NumRegs), "the full file is known");
    Check(GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false), "an unindexed draw is ready");
    Check(GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, true), "an indexed draw is ready");

    // A word inside a required range: DB_RENDER_CONTROL is read by the dynamic state emitter.
    ClearKnownBit(known, 0xA000);
    Check(!GVK::DynamicStateKnown(known, Gcn::Regs::NumRegs),
          "a missing DB_RENDER_CONTROL refuses the dynamic state");
    known.fill(~0ull);

    // An unused word between the ranges must not matter.
    ClearKnownBit(known, 0xA001);
    Check(GVK::DynamicStateKnown(known, Gcn::Regs::NumRegs),
          "a hole outside the ranges does not matter");

    // A truncated view of the file cannot claim a word past its end.
    Check(!GVK::DynamicStateKnown(known, 0xA000), "a truncated file is unknown");

    // VGT_INDX_OFFSET and VGT_NUM_INSTANCES gate every draw; the index buffer only indexed ones.
    known.fill(~0ull);
    ClearKnownBit(known, 0xA102);
    Check(!GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false),
          "a missing VGT_INDX_OFFSET refuses the draw");
    known.fill(~0ull);
    ClearKnownBit(known, Gcn::Regs::UconfigRegWordOffset + 0x24D);
    Check(!GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false),
          "a missing num_instances word refuses the draw");
    known.fill(~0ull);
    ClearKnownBit(known, 0xA1F9);
    Check(!GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, true),
          "a missing index base refuses an indexed draw");
    Check(GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false),
          "an unindexed draw does not need the index base");
    known.fill(~0ull);
    ClearKnownBit(known, 0xA29F);
    Check(!GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, true),
          "a missing index type refuses an indexed draw");
    Check(GVK::DrawStateKnown(known, Gcn::Regs::NumRegs, false),
          "an unindexed draw does not need the index type");
}

std::unique_ptr<GVK::PublishedPipeline> MakeEntry(u64 vs, u64 ps, u64 static_hash, u64 plain,
                                                  u64 formats_hash, u64 inherited, u64 dynamic,
                                                  bool eligible, u64 fetch = 0,
                                                  bool motion = false) {
    auto entry = std::make_unique<GVK::PublishedPipeline>();
    entry->vs_pgm_addr = vs;
    entry->ps_pgm_addr = ps;
    entry->static_regs_hash = static_hash;
    entry->plain_static_hash = plain;
    entry->formats_hash = formats_hash;
    entry->inherited_state_hash = inherited;
    entry->dynamic_base_hash = dynamic;
    entry->fetch_addr = fetch;
    entry->eligible = eligible;
    entry->motion_vectors = motion;
    return entry;
}

void TestDirectory() {
    GVK::Initialize();

    constexpr u64 vs_a = 0x10000;
    constexpr u64 ps_a = 0x20000;
    auto first = MakeEntry(vs_a, ps_a, 0xAA, 0xBB, 0x11, 0x21, 0x31, true);
    const GVK::PublishedPipeline* const first_raw = first.get();
    GVK::PublishPipeline(std::move(first));
    const u64 generation_after_first = GVK::DirectoryGeneration();

    // A publication that changes nothing is dropped and must not invalidate a seed cache.
    auto duplicate = MakeEntry(vs_a, ps_a, 0xAA, 0xBB, 0x11, 0x21, 0x31, true);
    GVK::PublishPipeline(std::move(duplicate));
    Check(GVK::DirectoryGeneration() == generation_after_first,
          "a dropped duplicate does not bump the directory generation");

    Check(GVK::FindPipeline(vs_a, ps_a, 0xAA, 0) == first_raw, "the exact key finds its pipeline");
    Check(GVK::FindPipeline(vs_a, ps_a, 0xAC, 0) == nullptr, "another static hash misses");
    Check(GVK::FindTemplate(vs_a, ps_a, 0xBB) == first_raw, "the template matches its plain hash");
    Check(GVK::FindTemplate(vs_a, ps_a, 0xBC) == nullptr,
          "the template refuses a different plain hash");

    // A second static state for the same programs: both exact entries stay reachable, the
    // template pair is no longer a unique answer.
    const GVK::DirectoryCounters before_conflict = GVK::GetDirectoryCounters();
    auto second = MakeEntry(vs_a, ps_a, 0xCC, 0xDD, 0x12, 0x22, 0x32, true);
    const GVK::PublishedPipeline* const second_raw = second.get();
    GVK::PublishPipeline(std::move(second));
    const GVK::DirectoryCounters after_conflict = GVK::GetDirectoryCounters();
    Check(GVK::DirectoryGeneration() > generation_after_first,
          "a new template candidate bumps the directory generation");
    Check(after_conflict.ambiguous == before_conflict.ambiguous + 1,
          "a conflicting template marks the pair ambiguous");
    Check(GVK::FindTemplate(vs_a, ps_a, 0xBB) == nullptr,
          "an ambiguous template is not returned");
    Check(GVK::FindPipeline(vs_a, ps_a, 0xAA, 0) == first_raw, "the first exact entry survives");
    Check(GVK::FindPipeline(vs_a, ps_a, 0xCC, 0) == second_raw, "the second exact entry is found");

    // An entry that may not be recorded still teaches the template table its pair.
    constexpr u64 vs_b = 0x30000;
    constexpr u64 ps_b = 0x40000;
    auto ineligible = MakeEntry(vs_b, ps_b, 0x01, 0x02, 0x13, 0x23, 0x33, false);
    const GVK::PublishedPipeline* const ineligible_raw = ineligible.get();
    GVK::PublishPipeline(std::move(ineligible));
    Check(GVK::FindPipeline(vs_b, ps_b, 0x01, 0) == ineligible_raw,
          "an ineligible entry is still in the exact table");
    Check(GVK::FindTemplate(vs_b, ps_b, 0x02) == nullptr,
          "an ineligible template is not returned");

    const GVK::DirectoryCounters before_ineligible = GVK::GetDirectoryCounters();
    auto ineligible_other = MakeEntry(vs_b, ps_b, 0x03, 0x04, 0x14, 0x24, 0x34, false);
    GVK::PublishPipeline(std::move(ineligible_other));
    const GVK::DirectoryCounters after_ineligible = GVK::GetDirectoryCounters();
    Check(after_ineligible.ambiguous == before_ineligible.ambiguous + 1,
          "ineligible entries also mark the template ambiguous");
    Check(GVK::FindTemplate(vs_b, ps_b, 0x02) == nullptr,
          "an ambiguous ineligible template stays hidden");

    // The pass environment survives the seqlock whole.
    GVK::PassEnv env{};
    Check(!GVK::ReadPassEnv(env), "no environment before the first publication");
    env.table_epoch = 0x1234;
    env.table_masks = 0x5678;
    env.zero_bda = 0x1122334455667788ull;
    env.single_rows_base = 0x99AABBCCDDEEFF00ull;
    env.page_shift = 12;
    env.scene_size = 0x2D0;
    env.ui_motion_param = 7;
    env.target_scale[0] = 1.5f;
    env.target_scale[1] = 0.75f;
    env.jitter_zero = false;
    env.invalidation_epoch = 0xA5A5;
    env.caps.max_viewport_width = 32768;
    env.caps.max_viewport_height = 16384;
    env.caps.max_framebuffer_width = 8192;
    env.caps.max_framebuffer_height = 8192;
    env.caps.depth_bounds = true;
    GVK::PublishPassEnv(env);

    GVK::PassEnv read{};
    Check(GVK::ReadPassEnv(read), "the published environment is readable");
    Check(read.table_epoch == env.table_epoch, "the table epoch survives");
    Check(read.table_masks == env.table_masks, "the table masks survive");
    Check(read.zero_bda == env.zero_bda, "the zero BDA survives");
    Check(read.single_rows_base == env.single_rows_base, "the rows base survives");
    Check(read.page_shift == env.page_shift, "the page shift survives");
    Check(read.scene_size == env.scene_size, "the scene size survives");
    Check(read.ui_motion_param == env.ui_motion_param, "the motion parameter survives");
    Check(read.target_scale[0] == env.target_scale[0] &&
              read.target_scale[1] == env.target_scale[1],
          "the target scale survives");
    Check(read.jitter_zero == env.jitter_zero, "the jitter flag survives");
    Check(read.invalidation_epoch == env.invalidation_epoch, "the invalidation epoch survives");
    Check(read.caps.max_viewport_width == env.caps.max_viewport_width &&
              read.caps.max_viewport_height == env.caps.max_viewport_height &&
              read.caps.max_framebuffer_width == env.caps.max_framebuffer_width &&
              read.caps.max_framebuffer_height == env.caps.max_framebuffer_height,
          "the device caps survive");
    Check(read.caps.depth_bounds == env.caps.depth_bounds, "the depth-bounds cap survives");

    env.table_epoch = 0x4321;
    env.scene_size = 0x500;
    GVK::PublishPassEnv(env);
    GVK::PassEnv read2{};
    Check(GVK::ReadPassEnv(read2) && read2.table_epoch == 0x4321 && read2.scene_size == 0x500,
          "a later publication replaces the environment");

    GVK::Shutdown();
    Check(GVK::FindPipeline(vs_a, ps_a, 0xAA, 0) == nullptr, "shutdown clears the exact table");
    Check(GVK::FindTemplate(vs_a, ps_a, 0xBB) == nullptr, "shutdown clears the template table");
    GVK::PassEnv after_shutdown{};
    Check(!GVK::ReadPassEnv(after_shutdown), "shutdown makes the pass environment unreadable");
}

/// The same (vs, ps) and static state is used with several fetch shaders: a pipeline recorded
/// for one layout must not be handed to a draw whose user data names another (issue: TYPED pull
/// folds the fetch layout into the module).
void TestDirectoryFetchKey() {
    GVK::Initialize();
    constexpr u64 vs = 0x91000;
    constexpr u64 ps = 0x92000;
    constexpr u64 statics = 0x91;
    constexpr u64 fetch_a = 0x000012345000ull;
    constexpr u64 fetch_b = 0x000067890000ull;
    auto a = MakeEntry(vs, ps, statics, 0x92, 0x93, 0x94, 0x101, true, fetch_a);
    const GVK::PublishedPipeline* const a_raw = a.get();
    GVK::PublishPipeline(std::move(a));
    auto b = MakeEntry(vs, ps, statics, 0x92, 0x93, 0x94, 0x101, true, fetch_b);
    const GVK::PublishedPipeline* const b_raw = b.get();
    GVK::PublishPipeline(std::move(b));

    Check(GVK::FindPipeline(vs, ps, statics, fetch_a) == a_raw,
          "the exact key includes the fetch address (first)");
    Check(GVK::FindPipeline(vs, ps, statics, fetch_b) == b_raw,
          "the exact key includes the fetch address (second)");
    Check(GVK::FindPipeline(vs, ps, statics, 0) == nullptr,
          "a draw without that fetch address misses");
    Check(GVK::HasStableEntry(vs, ps, statics, fetch_a, 0x101) &&
              GVK::HasStableEntry(vs, ps, statics, fetch_b, 0x101),
          "stability is per fetch address");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    Check(GVK::FindCandidates(vs, ps, candidates) == 2,
          "both fetch variants stay candidates of the pair");
    GVK::Shutdown();
}

/// The same (vs, ps), static state and fetch layout are used with and without the motion
/// attachment (the vertex V#s decide it per draw): the directory key must keep the two variants
/// apart, and stability must be per variant.
void TestDirectoryMotionKey() {
    GVK::Initialize();
    constexpr u64 vs = 0xA1000;
    constexpr u64 ps = 0xA2000;
    constexpr u64 statics = 0xA1;
    constexpr u64 fetch = 0x0000A3000000ull;
    auto plain = MakeEntry(vs, ps, statics, 0xA2, 0xA3, 0xA4, 0xA5, true, fetch, false);
    const GVK::PublishedPipeline* const plain_raw = plain.get();
    GVK::PublishPipeline(std::move(plain));
    auto motion = MakeEntry(vs, ps, statics, 0xA2, 0xA3, 0xA4, 0xA5, true, fetch, true);
    const GVK::PublishedPipeline* const motion_raw = motion.get();
    GVK::PublishPipeline(std::move(motion));

    Check(GVK::FindPipeline(vs, ps, statics, fetch, false) == plain_raw,
          "the plain variant is found by its own key");
    Check(GVK::FindPipeline(vs, ps, statics, fetch, true) == motion_raw,
          "the motion variant is found by its own key");
    Check(GVK::FindPipeline(vs, ps, statics, fetch) == plain_raw,
          "the default lookup is the plain key");
    Check(GVK::HasStableEntry(vs, ps, statics, fetch, 0xA5, false) &&
              GVK::HasStableEntry(vs, ps, statics, fetch, 0xA5, true),
          "stability is per motion bit");
    Check(!GVK::HasStableEntry(vs, ps, statics, fetch, 0xA6, true),
          "another dynamic state is not stable for the motion variant");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    Check(GVK::FindCandidates(vs, ps, candidates) == 2,
          "both motion variants stay candidates of the pair");
    GVK::Shutdown();
}

/// With BB_GAME_VK_DIRECT_WITNESS_KEY=1, two entries with the same (vs, ps, static, fetch,
/// motion) and different V#/T#/S# specialization witnesses occupy separate directory slots and do
/// not overwrite or shadow each other.
void TestDirectoryWitnessKey() {
    constexpr u64 vs = 0xB1000;
    constexpr u64 ps = 0xB2000;
    constexpr u64 statics = 0xB1;
    constexpr u64 fetch = 0x0000B3000000ull;
    constexpr u64 w1 = 0x1111222233334444ull;
    constexpr u64 w2 = 0x5555666677778888ull;

    // Default (flag off): both map to the same slot, so the second publication is ignored.
    GVK::SetWitnessKeyForTest(0);
    GVK::Initialize();
    auto off_first = MakeEntry(vs, ps, statics, 0xB2, 0xB3, 0xB4, 0xB5, true, fetch, false);
    off_first->witness = w1;
    off_first->witness_valid = true;
    const GVK::PublishedPipeline* const off_first_raw = off_first.get();
    GVK::PublishPipeline(std::move(off_first));
    auto off_second = MakeEntry(vs, ps, statics, 0xB2, 0xB3, 0xB4, 0xB5, true, fetch, false);
    off_second->witness = w2;
    off_second->witness_valid = true;
    GVK::PublishPipeline(std::move(off_second));
    Check(GVK::FindPipeline(vs, ps, statics, fetch, false, 0, 0, 0, w2) == off_first_raw,
          "with WITNESS_KEY=0, different witnesses share the single slot");
    GVK::Shutdown();

    // Flag on: two witnesses get two separate slots and coexist in templates.
    GVK::SetWitnessKeyForTest(1);
    GVK::Initialize();
    auto on_first = MakeEntry(vs, ps, statics, 0xB2, 0xB3, 0xB4, 0xB5, true, fetch, false);
    on_first->witness = w1;
    on_first->witness_valid = true;
    const GVK::PublishedPipeline* const on_first_raw = on_first.get();
    GVK::PublishPipeline(std::move(on_first));
    auto on_second = MakeEntry(vs, ps, statics, 0xB2, 0xB3, 0xB4, 0xB5, true, fetch, false);
    on_second->witness = w2;
    on_second->witness_valid = true;
    const GVK::PublishedPipeline* const on_second_raw = on_second.get();
    GVK::PublishPipeline(std::move(on_second));

    Check(GVK::FindPipeline(vs, ps, statics, fetch, false, 0, 0, 0, w1) == on_first_raw,
          "with WITNESS_KEY=1, witness 1 finds its own slot");
    Check(GVK::FindPipeline(vs, ps, statics, fetch, false, 0, 0, 0, w2) == on_second_raw,
          "with WITNESS_KEY=1, witness 2 finds its own slot");
    Check(GVK::FindPipeline(vs, ps, statics, fetch, false, 0, 0, 0, 0x9999ull) == nullptr,
          "with WITNESS_KEY=1, an unknown witness misses");
    Check(GVK::HasStableEntry(vs, ps, statics, fetch, 0xB5, false, 0, 0, 0, w1) &&
              GVK::HasStableEntry(vs, ps, statics, fetch, 0xB5, false, 0, 0, 0, w2),
          "stability is tracked per witness slot");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    Check(GVK::FindCandidates(vs, ps, candidates) == 2,
          "both witness variants stay candidates of the pair");

    GVK::FetchWitness fw;
    fw.fetch_spec_hash = 0xCAFEBABEull;
    fw.valid = true;
    fw.attributes.push_back(GVK::WitnessAttribute{.sgpr_base = 2, .dword_offset = 4});
    GVK::PublishFetchWitness(fetch, fw);
    const GVK::FetchWitness* const found_fw = GVK::FindFetchWitness(fetch);
    Check(found_fw != nullptr && found_fw->valid && found_fw->fetch_spec_hash == 0xCAFEBABEull &&
              found_fw->attributes.size() == 1,
          "PublishFetchWitness/FindFetchWitness round-trips fetch attributes");

    GVK::Shutdown();
    GVK::SetWitnessKeyForTest(-1);
}

/// The format witness of a program is published once per program address and answers null until
/// then and after shutdown; its misses are counted apart from the ordinary pipeline misses.
void TestDirectoryProgramWitness() {
    GVK::Initialize();
    GVK::ProgramWitness witness;
    witness.valid = true;
    witness.formatted_buffers.push_back(
        GVK::WitnessBuffer{.kind = 0, .dwords = 4, .usage = 0x200});
    GVK::PublishProgramWitness(0x771000, witness);
    const GVK::ProgramWitness* const found = GVK::FindProgramWitness(0x771000);
    Check(found != nullptr && found->valid && found->formatted_buffers.size() == 1 &&
              found->formatted_buffers[0].usage == 0x200,
          "a program witness is found after publication");
    Check(GVK::FindProgramWitness(0x772000) == nullptr,
          "an unpublished program has no witness");
    GVK::PublishProgramWitness(0x771000, GVK::ProgramWitness{});
    Check(GVK::FindProgramWitness(0x771000) == found,
          "the first publication of a program's plan stays published");
    // A plan that could not name the formats must not pin the program forever: a later valid
    // plan replaces it, while a valid plan is never replaced by an invalid one.
    GVK::PublishProgramWitness(0x773000, GVK::ProgramWitness{});
    Check(GVK::FindProgramWitness(0x773000) != nullptr &&
              !GVK::FindProgramWitness(0x773000)->valid,
          "an unnamable plan is published as invalid");
    GVK::ProgramWitness later;
    later.valid = true;
    GVK::PublishProgramWitness(0x773000, later);
    Check(GVK::FindProgramWitness(0x773000) != nullptr &&
              GVK::FindProgramWitness(0x773000)->valid,
          "a valid plan replaces an invalid one");
    GVK::PublishProgramWitness(0x773000, GVK::ProgramWitness{});
    Check(GVK::FindProgramWitness(0x773000) != nullptr &&
              GVK::FindProgramWitness(0x773000)->valid,
          "a valid plan is not replaced by an invalid one");
    GVK::NoteWitnessMiss(true);
    GVK::NoteWitnessMiss(false);
    const GVK::DirectoryCounters counters = GVK::GetDirectoryCounters();
    Check(counters.witness_miss == 1 && counters.witness_unresolved == 1,
          "a witness mismatch and an unresolvable V# are counted apart");
    GVK::Shutdown();
    Check(GVK::FindProgramWitness(0x771000) == nullptr,
          "shutdown clears the program witness table");
}

/// Plan ids are 0-based: plan 0 is the first plan the GPU prep publishes, so only ~0u may mean
/// "no plan". The directory must keep both apart.
void TestPlanIdSentinel() {
    Check(GVK::kInvalidPlanId == ~0u, "the invalid plan id is the top value");
    GVK::PublishedPipeline fresh;
    Check(fresh.plan_id == GVK::kInvalidPlanId, "a fresh entry names no plan");
    Check(u32(0) != GVK::kInvalidPlanId, "plan 0 is distinct from the sentinel");

    GVK::Initialize();
    auto zero = MakeEntry(0x51000, 0x52000, 0x51, 0x52, 0x53, 0x54, 0x55, true);
    zero->plan_id = 0;
    const GVK::PublishedPipeline* const zero_raw = zero.get();
    GVK::PublishPipeline(std::move(zero));
    Check(GVK::FindPipeline(0x51000, 0x52000, 0x51, 0) == zero_raw &&
              zero_raw->plan_id == 0,
          "plan 0 is published and found");

    auto missing = MakeEntry(0x53000, 0x54000, 0x61, 0x62, 0x63, 0x64, 0x65, false);
    missing->plan_id = GVK::kInvalidPlanId;
    const GVK::PublishedPipeline* const missing_raw = missing.get();
    GVK::PublishPipeline(std::move(missing));
    Check(GVK::FindPipeline(0x53000, 0x54000, 0x61, 0) == missing_raw &&
              missing_raw->plan_id == GVK::kInvalidPlanId,
          "an entry without a plan keeps the sentinel");
    GVK::Shutdown();
}

/// A span longer than one prep chunk must keep every completed chunk: the chunk size is the
/// arena's kPrepChunkSlots (16), and only the unused slots of the last chunk are given back.
void TestSpanSlotChunks() {
    constexpr u32 kSlots = GVK::SpanSlots::kChunkSlots;
    Check(kSlots == GVK::kPrepChunkSlots, "span chunks use the prep arena's chunk size");
    constexpr u32 kDraws = kSlots * 4 + 6;
    GVK::SpanSlots slots;
    Check(slots.NeedsChunk(), "an empty build needs a chunk");
    Check(slots.Tail() == 0, "no chunk means no tail");
    std::vector<GVK::SlotChunk> chunks;
    u32 next_first = 100;
    for (u32 draw = 0; draw < kDraws; ++draw) {
        if (slots.NeedsChunk()) {
            if (slots.held) {
                chunks.push_back(slots.CompleteFull());
            }
            slots.Begin(next_first);
            next_first += GVK::SpanSlots::kChunkSlots;
        }
        slots.Advance();
    }
    Check(chunks.size() == 4, "the draws completed four full chunks");
    Check(chunks.size() == 4 && chunks[0].first_slot == 100 && chunks[0].count == kSlots,
          "the first chunk is kChunkSlots slots");
    Check(chunks.size() == 4 && chunks[1].first_slot == 100 + kSlots &&
              chunks[1].count == kSlots,
          "the second chunk is kChunkSlots slots");
    Check(chunks.size() == 4 && chunks[3].first_slot == 100 + 3 * kSlots &&
              chunks[3].count == kSlots,
          "the fourth chunk is kChunkSlots slots");
    Check(slots.Tail() == kSlots - 6, "the last chunk has its unused slots left to discard");
    GVK::SlotChunk tail{};
    Check(slots.SealTail(tail) && tail.first_slot == 100 + 4 * kSlots && tail.count == 6,
          "the last chunk holds the remaining draws");
    chunks.push_back(tail);
    Check(!slots.held && slots.Tail() == 0, "a sealed build has no current chunk");
    Check(chunks.size() == 5, "the span publishes five chunks");

    GVK::SpanSlots partial;
    partial.Begin(500);
    partial.Advance();
    partial.Advance();
    Check(partial.Tail() == kSlots - 2, "an abandoned tail returns its unused slots");
    partial.Release();
    Check(!partial.held && partial.Tail() == 0, "release forgets the chunk");
}

/// The dynamic base hash is the draw-time re-emit key: it must name only the state
/// EmitDynamicState and FillPassTransform read. Dead registers and disabled fields changing
/// between draws of one span must not force a re-emit or reject the span.
void TestDynamicBaseHashIgnoresInactiveState() {
    Gcn::Regs base;
    base.SetDefaults();
    base.viewports[0].xscale = 960.0f;
    base.viewports[0].yscale = -540.0f;
    base.viewports[0].zscale = 1.0f;
    base.screen_scissor.top_left_x = 0;
    base.screen_scissor.top_left_y = 0;
    base.screen_scissor.bottom_right_x = 1920;
    base.screen_scissor.bottom_right_y = 1080;
    base.depth_control.depth_enable = 0;
    base.depth_control.stencil_enable = 0;
    base.depth_control.depth_bounds_enable = 0;
    base.polygon_control.enable_polygon_offset_front = false;
    base.polygon_control.enable_polygon_offset_back = false;
    base.polygon_control.enable_polygon_offset_para = false;
    base.enable_primitive_restart = 0;
    const u64 dynamic = GVK::HashDynamicBaseState(base);
    const auto copy = [&] {
        Gcn::Regs regs;
        std::memcpy(&regs, &base, sizeof(regs));
        return regs;
    };

    // Disabled depth/stencil fields, bias, bounds and the dead viewport depth range.
    Gcn::Regs inactive = copy();
    inactive.stencil_ref_front.stencil_test_val = 0x11;
    inactive.stencil_ref_front.stencil_mask = 0x22;
    inactive.stencil_ref_front.stencil_write_mask = 0x33;
    inactive.stencil_ref_front.stencil_op_val = 0x44;
    inactive.stencil_ref_back.stencil_test_val = 0x55;
    inactive.stencil_control.stencil_fail_front = Gcn::StencilFunc::ReplaceOp;
    inactive.poly_offset.depth_bias = 1.5f;
    inactive.poly_offset.front_offset = 3.0f;
    inactive.poly_offset.back_offset = 4.0f;
    inactive.depth_bounds_min = 0.25f;
    inactive.depth_bounds_max = 0.75f;
    inactive.viewport_depths[0].zmin = 0.25f;
    inactive.viewport_depths[0].zmax = 0.75f;
    Check(GVK::HashDynamicBaseState(inactive) == dynamic,
          "disabled depth/stencil, bias, bounds and viewport depths are not dynamic state");

    // An inactive viewport and the restart index are dead too.
    Gcn::Regs inactive_vp = copy();
    Check(inactive_vp.viewports[1].xscale == 0.0f, "the second viewport starts disabled");
    inactive_vp.viewports[1].xoffset = 64.0f;
    inactive_vp.primitive_restart_index = 0xFFFF;
    Check(GVK::HashDynamicBaseState(inactive_vp) == dynamic,
          "an inactive viewport and the restart index are not dynamic state");

    // Reserved DB_RENDER_CONTROL bits are not read; neither are the non-enable viewport flags.
    Gcn::Regs inactive_bits = copy();
    inactive_bits.reg_array[0xA000] |= 0xFFFFFFFCu;
    inactive_bits.viewport_control.xy_transformed = true;
    Check(GVK::HashDynamicBaseState(inactive_bits) == dynamic,
          "reserved clear-control bits and viewport transform flags are not dynamic state");

    // A live depth test, its compare op and a live depth clear all move the hash.
    Gcn::Regs live_depth = copy();
    live_depth.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    live_depth.depth_buffer.z_read_base = 4;
    live_depth.depth_control.depth_enable = 1;
    live_depth.depth_control.depth_func = Gcn::CompareFunc::Never;
    const u64 depth_hash = GVK::HashDynamicBaseState(live_depth);
    Check(depth_hash != dynamic, "a live depth test is dynamic state");
    live_depth.depth_control.depth_func = Gcn::CompareFunc::Less;
    Check(GVK::HashDynamicBaseState(live_depth) != depth_hash,
          "a live depth compare op is dynamic state");

    Gcn::Regs live_clear = copy();
    live_clear.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    live_clear.depth_buffer.z_read_base = 4;
    live_clear.depth_control.depth_enable = 1;
    live_clear.depth_control.depth_write_enable = 1;
    const u64 write_hash = GVK::HashDynamicBaseState(live_clear);
    live_clear.depth_render_control.depth_clear_enable = true;
    Check(GVK::HashDynamicBaseState(live_clear) != write_hash,
          "a live depth clear is dynamic state");

    // The first viewport is always hashed; the screen scissor reaches the combined scissor.
    Gcn::Regs live_viewport = copy();
    live_viewport.viewports[0].xscale = 480.0f;
    Check(GVK::HashDynamicBaseState(live_viewport) != dynamic,
          "an active viewport is dynamic state");
    Gcn::Regs live_scissor = copy();
    live_scissor.screen_scissor.bottom_right_x = 1919;
    Check(GVK::HashDynamicBaseState(live_scissor) != dynamic,
          "the combined scissor is dynamic state");

    // A live stencil test hashes the front refs and ignores the dead back-face copy.
    Gcn::Regs live_stencil = copy();
    live_stencil.depth_buffer.stencil_info.format =
        Gcn::DepthBuffer::StencilFormat::Stencil8;
    live_stencil.depth_buffer.stencil_read_base = 4;
    live_stencil.depth_control.stencil_enable = 1;
    live_stencil.stencil_ref_front.stencil_test_val = 1;
    const u64 stencil_hash = GVK::HashDynamicBaseState(live_stencil);
    Check(stencil_hash != dynamic, "a live stencil test is dynamic state");
    live_stencil.stencil_ref_front.stencil_test_val = 2;
    Check(GVK::HashDynamicBaseState(live_stencil) != stencil_hash,
          "a live stencil reference is dynamic state");
    live_stencil.stencil_ref_back.stencil_test_val = 3;
    Gcn::Regs front_only = live_stencil;
    front_only.stencil_ref_back.stencil_test_val = 0;
    Check(GVK::HashDynamicBaseState(live_stencil) == GVK::HashDynamicBaseState(front_only),
          "the back-face stencil ref is dead while backface_enable is off");

    // EmitDynamicState gives each stencil face its own compare op: the back face reads
    // DB_STENCIL_BF_FUNC. A span recorded with another value must not execute against the live
    // one, while the register stays dead for a one-sided test.
    Gcn::Regs one_sided_func = live_stencil;
    one_sided_func.depth_control.stencil_bf_func = Gcn::CompareFunc::Never;
    const u64 one_sided_never = GVK::HashDynamicBaseState(one_sided_func);
    one_sided_func.depth_control.stencil_bf_func = Gcn::CompareFunc::Always;
    Check(GVK::HashDynamicBaseState(one_sided_func) == one_sided_never,
          "the back-face stencil compare op is dead while backface_enable is off");
    Gcn::Regs two_sided_func = live_stencil;
    two_sided_func.depth_control.backface_enable = true;
    two_sided_func.depth_control.stencil_bf_func = Gcn::CompareFunc::Never;
    const u64 two_sided_never = GVK::HashDynamicBaseState(two_sided_func);
    two_sided_func.depth_control.stencil_bf_func = Gcn::CompareFunc::Always;
    Check(GVK::HashDynamicBaseState(two_sided_func) != two_sided_never,
          "the back-face stencil compare op is dynamic state for a two-sided test");

    // Primitive restart hashes only the enable bit.
    Gcn::Regs restart = copy();
    restart.enable_primitive_restart = 2;
    Check(GVK::HashDynamicBaseState(restart) == dynamic,
          "only bit 0 of the primitive restart enable is dynamic state");
    restart.enable_primitive_restart = 1;
    Check(GVK::HashDynamicBaseState(restart) != dynamic,
          "the primitive restart enable bit is dynamic state");
}


/// or shadow, and the table must evict rather than grow without a bound.
void TestDcbStreamsInterleave() {
    GVK::DcbStreamTable table;
    bool created = false;
    GVK::DcbStream* const a = table.Select(0x1000, &created);
    Check(created && &table.Active() == a, "a new DCB becomes the active stream");
    a->walk_begin = 0x1000;
    a->walk_cursor = 0x1010;
    a->shadow.reg_array[0xA000] = 0x1234;
    Check(!GVK::StreamCursorNeedsReset(*a, 0x1000, 0x1020, false),
          "a DCB continuing forward keeps its cursor");
    Check(GVK::StreamCursorNeedsReset(*a, 0x2000, 0x1020, false),
          "a DCB reusing its buffer from a new beginptr resets");

    GVK::DcbStream* const b = table.Select(0x2000, &created);
    Check(created && b != a && &table.Active() == b, "the second DCB has its own stream");
    b->walk_begin = 0x2000;
    b->walk_cursor = 0x2010;
    b->shadow.reg_array[0xA000] = 0x5678;

    GVK::DcbStream* const a_again = table.Select(0x1000);
    Check(a_again == a && &table.Active() == a, "switching back finds the same stream");
    Check(a_again->walk_cursor == 0x1010 && a_again->shadow.reg_array[0xA000] == 0x1234,
          "alternating DCBs keep the first stream's cursor and shadow");

    GVK::ResetStreamCursor(*a_again, 0x3000, 0x4000, 0x3010);
    Check(a_again->walk_begin == 0x3000 && a_again->walk_cursor == 0x3000 &&
              a_again->walk_end == 0x4000,
          "a reset starts at the new beginptr");
    Check(a_again->shadow.reg_array[0xA000] == 0 && !a_again->clear_state_seen &&
              !a_again->Has(0xA000) && a_again->written_snapshot_words.empty(),
          "a reset is a guess: the defaults are not known until the walk sees a write");

    // More DCBs than the table tracks: the least recently used one goes, the active one stays.
    for (u32 i = 0; i < GVK::kMaxTrackedDcbs + 4; ++i) {
        table.Select(0x30000 + u64(i) * 0x100);
        Check(table.streams.size() <= GVK::kMaxTrackedDcbs,
              "the stream table evicts instead of growing");
        Check(&table.Active() == table.Find(0x30000 + u64(i) * 0x100),
              "the selected stream is the active one");
    }
    Check(table.Active().dcb == 0x30000 + u64(GVK::kMaxTrackedDcbs + 3) * 0x100 &&
              table.Find(0x1000) == nullptr,
          "the oldest stream was evicted, the newest is active");
}

/// The packet classification is what the walker uses to stop on a partially written tail, and
/// only the patched-flip NOP payload ends a span.
void TestPacketClassification() {
    const u32 patched = BbCp::NopPayload::PatchedFlip;
    const u32 padding = 0;
    Check(GVK::BreaksSpan(BbCp::Op::Nop, &patched, 1),
          "the patched flip breaks the span");
    Check(!GVK::BreaksSpan(BbCp::Op::Nop, &padding, 1),
          "plain padding does not break the span");
    Check(!GVK::BreaksSpan(BbCp::Op::Nop, nullptr, 0), "a bare NOP does not break it");
    const u32 other_marker = BbCp::NopPayload::MarkerPush;
    Check(!GVK::BreaksSpan(BbCp::Op::Nop, &other_marker, 1),
          "the marker push does not break the span");

    const u32 type0[2] = {0x0000A000u, 0x11111111u};
    u32 body_words = 0;
    Check(GVK::ClassifyPacket(type0, type0, body_words) == GVK::PacketClass::Stop,
          "an empty window holds no packet");
    Check(GVK::ClassifyPacket(type0, type0 + 1, body_words) == GVK::PacketClass::Invalid,
          "type 0 is not a packet the command processor executes");
    Check(GVK::ClassifyPacket(type0, type0 + 2, body_words) == GVK::PacketClass::Invalid,
          "a type-0 word is invalid even when two words are written");
    const u32 type1[2] = {0x40000000u, 0x22222222u};
    Check(GVK::ClassifyPacket(type1, type1 + 1, body_words) == GVK::PacketClass::Invalid,
          "type 1 is not a packet the command processor executes");
    Check(GVK::ClassifyPacket(type1, type1 + 2, body_words) == GVK::PacketClass::Invalid,
          "a type-1 word is invalid even when two words are written");

    const u32 type3[3] = {(3u << 30) | (u32(BbCp::Op::Nop) << 8) | (2u - 1u) << 16,
                          BbCp::NopPayload::MarkerPush, 0};
    Check(GVK::ClassifyPacket(type3, type3 + 2, body_words) == GVK::PacketClass::Stop,
          "a type-3 packet is not read before its body is written");
    Check(GVK::ClassifyPacket(type3, type3 + 3, body_words) == GVK::PacketClass::Packet &&
              body_words == 2,
          "a complete type-3 packet is walked");
    const u32 filler = 2u << 30;
    Check(GVK::ClassifyPacket(&filler, &filler + 1, body_words) == GVK::PacketClass::Filler,
          "a padding dword is skipped");
}

/// The shrunken pass ranges: the per-draw dynamic state no longer splits a secondary, but a real
/// target or mask change (or a pass word the stream never saw) still does.
void TestBreaksSpanForStream() {
    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    const auto breaks = [&](BbCp::Op op, u32 index, u32 value) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanForStream(stream, op, body, 2);
    };

    Check(!breaks(BbCp::Op::SetUconfigReg, 0x0242, 0x4), // VGT_PRIMITIVE_TYPE (0xC242)
          "the topology no longer breaks a continuing secondary");
    Check(!breaks(BbCp::Op::SetContextReg, 0x0200, 0x1F), // DB_DEPTH_CONTROL (0xA200)
          "depth control no longer breaks a continuing secondary");
    Check(!breaks(BbCp::Op::SetContextReg, 0x0203, 0x5), // DB_SHADER_CONTROL (0xA203)
          "shader control no longer breaks a continuing secondary");
    Check(!breaks(BbCp::Op::SetContextReg, 0x02D5, 0x2), // VGT_SHADER_STAGES_EN (0xA2D5)
          "stage enables no longer break a continuing secondary");

    // CB_SHADER_MASK is still a pass word: unknown breaks, identical repeats do not, a change
    // does.
    Check(breaks(BbCp::Op::SetContextReg, 0x008F, 0xAA),
          "an unknown shader mask breaks the span");
    stream.shadow.reg_array[0xA08F] = 0xAA;
    stream.MarkKnown(0xA08F, 1);
    Check(!breaks(BbCp::Op::SetContextReg, 0x008F, 0xAA),
          "a repeated shader mask keeps the span");
    Check(breaks(BbCp::Op::SetContextReg, 0x008F, 0xBB),
          "a changed shader mask breaks the span");

    Check(breaks(BbCp::Op::SetContextReg, 0x0318, 0x10000),
          "an unknown colour target base breaks the span");
    stream.shadow.reg_array[0xA318] = 0x10000;
    stream.MarkKnown(0xA318, 1);
    Check(!breaks(BbCp::Op::SetContextReg, 0x0318, 0x10000),
          "a repeated colour target base keeps the span");
    Check(breaks(BbCp::Op::SetContextReg, 0x0318, 0x20000),
          "a moved colour target base breaks the span");

    // One packet may write a pass word and a free one: only the changed pass word counts.
    stream.shadow.reg_array[0xA08E] = 0xFF;
    stream.shadow.reg_array[0xA08F] = 0xFF;
    stream.MarkKnown(0xA08E, 2);
    const u32 unchanged[3] = {0x008E, 0xFF, 0xFF}; // CB_TARGET_MASK, CB_SHADER_MASK
    Check(!GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, unchanged, 3),
          "a repeated multi-word mask keeps the span");
    const u32 one_changed[3] = {0x008E, 0xFF, 0x0F};
    Check(GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, one_changed, 3),
          "a changed word inside a multi-word write breaks the span");
}

/// The non-occlusion packets a span may carry, the compute SH bank it may not, and the pass
/// sub-groups the break report names.
void TestBreaksSpanNonBreakingOps() {
    const u32 no_body[3] = {};
    for (const BbCp::Op op :
         {BbCp::Op::ContextControl, BbCp::Op::AcquireMem, BbCp::Op::PfpSyncMe}) {
        Check(!GVK::BreaksSpan(op, nullptr, 0), "a context/sync packet does not break a span");
        Check(!GVK::BreaksSpan(op, no_body, 3),
              "a context/sync packet with a body does not break a span");
    }
    Check(!GVK::BreaksSpan(BbCp::Op::SetConfigReg, nullptr, 0),
          "a register packet without a word does not break a span");

    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    const auto event_body = [](u32 type, u32 index) {
        std::array<u32, 3> body{type | (index << 8), 0, 0};
        return body;
    };
    const auto stream_breaks = [&](BbCp::Op op, const u32* body, u32 words) {
        return GVK::BreaksSpanForStream(stream, op, body, words);
    };

    const auto streamout = event_body(BbCp::EventWrite::SoVgtStreamoutFlush, 0);
    Check(!GVK::BreaksSpan(BbCp::Op::EventWrite, streamout.data(), 3),
          "a streamout flush does not break a span");
    Check(!stream_breaks(BbCp::Op::EventWrite, streamout.data(), 3),
          "a streamout flush does not break a continuing span");
    const auto other = event_body(0, 2); // Index != IndexZpassDone
    Check(!GVK::BreaksSpan(BbCp::Op::EventWrite, other.data(), 3),
          "a generic event does not break a span");
    Check(!stream_breaks(BbCp::Op::EventWrite, other.data(), 3),
          "a generic event does not break a continuing span");
    const auto zpass = event_body(BbCp::EventWrite::ZpassDone,
                                  BbCp::EventWrite::IndexZpassDone);
    Check(GVK::BreaksSpan(BbCp::Op::EventWrite, zpass.data(), 3),
          "an occlusion ZPASS_DONE breaks a span");
    Check(stream_breaks(BbCp::Op::EventWrite, zpass.data(), 3),
          "an occlusion ZPASS_DONE breaks a continuing span");
    const auto stat = event_body(BbCp::EventWrite::PixelPipeStatDump,
                                 BbCp::EventWrite::IndexZpassDone);
    Check(GVK::BreaksSpan(BbCp::Op::EventWrite, stat.data(), 3),
          "a pixel pipe statistics event breaks a span");

    const u32 compute_sh[2] = {0x0400, 0x1234};
    Check(GVK::BreaksSpan(BbCp::Op::SetShReg, compute_sh, 2),
          "a compute SH register write breaks a graphics span");
    Check(!stream_breaks(BbCp::Op::SetShReg, compute_sh, 2),
          "a compute SH register write stays in a continuing graphics span (BB_CPU_DECK_OPT=1)");
    const u32 graphics_sh[2] = {0x0040, 0x1234};
    Check(!GVK::BreaksSpan(BbCp::Op::SetShReg, graphics_sh, 2),
          "a graphics SH register write stays inside the span");
    Check(!stream_breaks(BbCp::Op::SetShReg, graphics_sh, 2),
          "a graphics SH register write keeps the continuing span");
    const u32 boundary_sh[2] = {0x0200, 0x1234};
    Check(GVK::BreaksSpan(BbCp::Op::SetShReg, boundary_sh, 2),
          "the first compute SH word (0x200) breaks a graphics span");
    Check(!stream_breaks(BbCp::Op::SetShReg, boundary_sh, 2),
          "the first compute SH word (0x200) stays in a continuing graphics span (BB_CPU_DECK_OPT=1)");
    const u32 exact_fit_sh[2] = {0x01FF, 0x1234};
    Check(!GVK::BreaksSpan(BbCp::Op::SetShReg, exact_fit_sh, 2),
          "a graphics SH write ending exactly at 0x200 stays inside the span");
    Check(!stream_breaks(BbCp::Op::SetShReg, exact_fit_sh, 2),
          "a graphics SH write ending exactly at 0x200 keeps the continuing span");
    const u32 crossing_sh[5] = {0x01FE, 1, 2, 3, 4};
    Check(GVK::BreaksSpan(BbCp::Op::SetShReg, crossing_sh, 5),
          "a graphics SH write crossing 0x200 breaks a span");
    Check(!stream_breaks(BbCp::Op::SetShReg, crossing_sh, 5),
          "a graphics SH write crossing 0x200 stays in a continuing span (BB_CPU_DECK_OPT=1)");

    stream.shadow.reg_array[0xA08E] = 0xFF;
    stream.MarkKnown(0xA08E, 1);
    const auto bucket = [&](u32 index, u32 value) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanPassRangeBucket(stream, BbCp::Op::SetContextReg, body, 2);
    };
    Check(bucket(0x008E, 0xFF) == -1, "a repeated target mask names no bucket");
    Check(bucket(0x008E, 0x0F) == 3, "a changed target mask names the cb_tmask bucket");
    Check(bucket(0x0000, 0x1) == 0, "a changed render control names the db_ctl bucket");
    Check(bucket(0x0010, 0x1) == 2, "a changed depth info word names the db_info bucket");
    Check(bucket(0x0318, 0x40000) == 6, "a moved colour target names the cb_rt bucket");
    Check(GVK::BreaksSpanPassRangeBucket(stream, BbCp::Op::SetShReg, graphics_sh, 2) == -1,
          "a non-context register packet names no bucket");
}

/// A DMA_DATA packet aimed at the dummy 0x3022C destination changes nothing the translator acts
/// on, so it must not split a span; DB_COUNT_CONTROL (0xA001) left the pass ranges, while render
/// control and depth view still end a span under the db_ctl bucket.
void TestBreaksSpanDmaDataAndDbCountControl() {
    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    const auto dma_body = [](u32 dst_low) {
        std::array<u32, 6> body{};
        body[3] = dst_low; // DstLow
        return body;
    };

    const auto noop = dma_body(0x3022C);
    Check(GVK::IsNoOpDmaData(noop.data(), u32(noop.size())),
          "a DMA_DATA to 0x3022C is a no-op");
    Check(!GVK::BreaksSpan(BbCp::Op::DmaData, noop.data(), u32(noop.size())),
          "a DMA_DATA to 0x3022C does not break a span");
    Check(!GVK::BreaksSpanForStream(stream, BbCp::Op::DmaData, noop.data(), u32(noop.size())),
          "a DMA_DATA to 0x3022C does not break a continuing span");

    const auto copy = dma_body(0x100000);
    Check(!GVK::IsNoOpDmaData(copy.data(), u32(copy.size())),
          "a DMA_DATA to a real address is not a no-op");
    Check(GVK::BreaksSpan(BbCp::Op::DmaData, copy.data(), u32(copy.size())),
          "a real DMA_DATA copy breaks a span");
    Check(GVK::BreaksSpanForStream(stream, BbCp::Op::DmaData, copy.data(), u32(copy.size())),
          "a real DMA_DATA copy breaks a continuing span");

    Check(!GVK::IsNoOpDmaData(noop.data(), 4),
          "a short DMA_DATA cannot be classified as a no-op");
    Check(GVK::BreaksSpan(BbCp::Op::DmaData, noop.data(), 4),
          "a short DMA_DATA breaks a span");
    Check(GVK::BreaksSpan(BbCp::Op::DmaData, nullptr, 0),
          "a DMA_DATA without a body breaks a span");

    const auto context_breaks = [&](u32 index, u32 value) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, body, 2);
    };
    const auto bucket = [&](u32 index, u32 value) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanPassRangeBucket(stream, BbCp::Op::SetContextReg, body, 2);
    };
    const u32 db_count[2] = {0x0001, 1}; // DB_COUNT_CONTROL
    Check(!GVK::BreaksSpan(BbCp::Op::SetContextReg, db_count, 2),
          "DB_COUNT_CONTROL is no longer a pass word");
    Check(!context_breaks(0x0001, 1), "DB_COUNT_CONTROL does not break a continuing span");
    Check(bucket(0x0001, 1) == -1, "DB_COUNT_CONTROL names no pass bucket");

    Check(context_breaks(0x0000, 1), "DB_RENDER_CONTROL still breaks a span");
    Check(bucket(0x0000, 1) == 0, "DB_RENDER_CONTROL names the db_ctl bucket");
    Check(context_breaks(0x0002, 1), "DB_DEPTH_VIEW still breaks a span");
    Check(bucket(0x0002, 1) == 0, "DB_DEPTH_VIEW names the db_ctl bucket");
}

/// Coalescing merges only strictly adjacent chunk runs: a hole in the slot space (a returned
/// tail or another thread's chunk) stays a second dispatch, and empty chunks are dropped.
void TestCoalesceSlotChunks() {
    std::vector<GVK::SlotChunk> out;
    GVK::CoalesceSlotChunks({}, out);
    Check(out.empty(), "an empty chunk list coalesces to nothing");

    std::vector<GVK::SlotChunk> unsorted{{32, 16}, {0, 16}, {16, 16}};
    GVK::CoalesceSlotChunks(unsorted, out);
    Check(out.size() == 1 && out[0].first_slot == 0 && out[0].count == 48,
          "unsorted adjacent chunks merge into one contiguous run");

    std::vector<GVK::SlotChunk> hole{{0, 10}, {16, 16}};
    GVK::CoalesceSlotChunks(hole, out);
    Check(out.size() == 2 && out[0].first_slot == 0 && out[0].count == 10 &&
              out[1].first_slot == 16 && out[1].count == 16,
          "a partial tail does not bridge the hole to the next chunk");

    std::vector<GVK::SlotChunk> empty_chunks{{0, 0}, {16, 16}, {200, 0}, {32, 16}};
    GVK::CoalesceSlotChunks(empty_chunks, out);
    Check(out.size() == 1 && out[0].first_slot == 16 && out[0].count == 32,
          "chunks with no slots are dropped");

    std::vector<GVK::SlotChunk> mixed{{64, 16}, {100, 4}, {0, 16}, {48, 16}, {16, 16}};
    GVK::CoalesceSlotChunks(mixed, out);
    Check(out.size() == 3 && out[0].first_slot == 0 && out[0].count == 32 &&
              out[1].first_slot == 48 && out[1].count == 32 &&
              out[2].first_slot == 100 && out[2].count == 4,
          "separate adjacent runs coalesce without bridging their gaps");
}

/// The hash-diff diagnostic names only the fields the corresponding hash consumes.
void TestDescribeHashDiffIgnoresInactiveDepthBounds() {
    Gcn::Regs base;
    base.SetDefaults();
    base.depth_control.depth_bounds_enable = 0;
    base.depth_bounds_min = 0.0f;
    base.depth_bounds_max = 1.0f;
    Gcn::Regs live;
    std::memcpy(&live, &base, sizeof(live));
    live.depth_bounds_min = std::bit_cast<float>(0x3c03c3c0u);
    const u32 prim = u32(Gcn::PrimitiveType::TriangleList);
    Check(GVK::HashDynamicBaseState(base) == GVK::HashDynamicBaseState(live),
          "inactive depth bounds do not move the dynamic hash");

    char text[160] = {};
    GVK::DescribeHashDiff(false, base, live, prim, prim, text, sizeof(text));
    Check(std::strstr(text, "depth_bounds") == nullptr &&
              std::strstr(text, "0xa008") == nullptr,
          "the dynamic diff does not name inactive depth bounds");

    Gcn::Regs blend = live;
    blend.blend_constants[0] = std::bit_cast<float>(0x3f800001u);
    Check(GVK::HashDynamicBaseState(base) != GVK::HashDynamicBaseState(blend),
          "a blend constant moves the dynamic hash");
    GVK::DescribeHashDiff(false, base, blend, prim, prim, text, sizeof(text));
    Check(std::strstr(text, "blend_constants") != nullptr,
          "the dynamic diff names the changed blend constant");

    Gcn::Regs static_live = live;
    static_live.blend_control[0].enable = static_live.blend_control[0].enable != 0 ? 0u : 1u;
    Check(GVK::HashGamePipelineStaticState(base, prim) !=
              GVK::HashGamePipelineStaticState(static_live, prim),
          "a blend control moves the static hash");
    GVK::DescribeHashDiff(true, base, static_live, prim, prim, text, sizeof(text));
    Check(std::strstr(text, "blend_control") != nullptr &&
              std::strstr(text, "depth_bounds") == nullptr,
          "the static diff names the changed blend control, not the inactive bounds");
}

/// Two spans at one address are told apart by the packets' digest, not the address alone.
void TestSpanPacketHashing() {
    const u32 draw_a[6] = {0xC0031234u, 0x0000A1FAu, 0x00100000u, 0x10u, 0x20u, 0x30u};
    u32 draw_b[6] = {0xC0031234u, 0x0000A1FAu, 0x00100000u, 0x10u, 0x20u, 0x30u};
    const u64 baseline = GVK::HashPacketDwords(draw_a, 6);
    Check(baseline != 0, "a non-empty packet run hashes to a non-zero digest");
    Check(GVK::HashPacketDwords(draw_a, 6) == baseline, "the digest is stable");

    draw_b[1] = 0x0000A1FBu; // VGT_DMA_BASE moved
    Check(GVK::HashPacketDwords(draw_b, 6) != baseline,
          "another VGT_DMA_BASE changes the digest");
    draw_b[1] = 0x0000A1FAu;
    draw_b[5] = 0x31u; // the draw packet's last word changed
    Check(GVK::HashPacketDwords(draw_b, 6) != baseline,
          "another draw payload changes the digest");

    const u32 base_a[1] = {0x0000A1FAu};
    const u32 base_b[1] = {0x0000A1FBu};
    Check(GVK::HashPacketDwords(base_a, 1) != GVK::HashPacketDwords(base_b, 1),
          "a one-word VGT_DMA_BASE difference is visible");
    Check(GVK::HashPacketDwords(nullptr, 4) == 0 &&
              GVK::HashPacketDwords(draw_a, 0) == 0,
          "an empty run hashes to zero");
}

/// An ineligible directory entry is upgraded in place by a later eligible publication of the
/// same key: both the exact table and the template table name the new object.
void TestDirectoryUpgradeIneligible() {
    GVK::Initialize();
    constexpr u64 vs = 0x61000;
    constexpr u64 ps = 0x62000;
    auto ineligible = MakeEntry(vs, ps, 0x71, 0x72, 0x73, 0x74, 0x75, false);
    ineligible->plan_id = 3;
    ineligible->ineligible_flags = 8;
    const GVK::PublishedPipeline* const ineligible_raw = ineligible.get();
    GVK::PublishPipeline(std::move(ineligible));
    Check(GVK::FindPipeline(vs, ps, 0x71, 0) == ineligible_raw,
          "the ineligible entry is published first");

    auto eligible = MakeEntry(vs, ps, 0x71, 0x72, 0x73, 0x74, 0x75, true);
    eligible->plan_id = 4;
    eligible->ineligible_flags = 0;
    const GVK::PublishedPipeline* const eligible_raw = eligible.get();
    GVK::PublishPipeline(std::move(eligible));
    Check(GVK::FindPipeline(vs, ps, 0x71, 0) == eligible_raw &&
              GVK::FindPipeline(vs, ps, 0x71, 0)->eligible,
          "the exact table names the eligible upgrade");

    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    const u32 count = GVK::FindCandidates(vs, ps, candidates);
    Check(count == 1 && candidates[0] == eligible_raw,
          "the template table names the eligible upgrade");
    Check(GVK::FindTemplate(vs, ps, 0x72) == eligible_raw,
          "the unique template is the eligible upgrade");

    // An eligible entry is never replaced by an ineligible publication of the same key.
    auto ineligible_again = MakeEntry(vs, ps, 0x71, 0x72, 0x73, 0x74, 0x75, false);
    GVK::PublishPipeline(std::move(ineligible_again));
    Check(GVK::FindPipeline(vs, ps, 0x71, 0) == eligible_raw,
          "a later ineligible publication does not downgrade the entry");
    GVK::Shutdown();
}

/// The directory keeps a bounded number of snapshot refreshes per eligible key: the first boot
/// state is replaced up to four times when the dynamic state moves, then the last one is stable
/// and a reader with any later state stops asking for a publication.
void TestDirectoryBoundedSnapshotRefresh() {
    GVK::Initialize();
    constexpr u64 vs = 0x71000;
    constexpr u64 ps = 0x72000;
    constexpr u64 statics = 0x81;
    const auto publish = [&](u64 dynamic) {
        auto entry = MakeEntry(vs, ps, statics, 0x82, 0x83, 0x84, dynamic, true);
        const GVK::PublishedPipeline* const raw = entry.get();
        GVK::PublishPipeline(std::move(entry));
        return raw;
    };
    const GVK::PublishedPipeline* const first = publish(0x100);
    Check(GVK::FindPipeline(vs, ps, statics, 0) == first, "the first snapshot is published");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    Check(GVK::FindCandidates(vs, ps, candidates) == 1 && candidates[0] == first,
          "the template table names the first snapshot");
    Check(GVK::HasStableEntry(vs, ps, statics, 0, 0x100),
          "the matching dynamic state is stable");
    Check(!GVK::HasStableEntry(vs, ps, statics, 0, 0x101),
          "another dynamic state still wants a publication");

    // Re-publishing the same dynamic state is free: it must not spend the refresh budget.
    for (u32 i = 0; i < 8; ++i) {
        (void)publish(0x100);
    }
    Check(GVK::FindPipeline(vs, ps, statics, 0) == first, "a repeated dynamic state keeps the entry");

    constexpr std::array<u64, 4> kUpdates{0x200, 0x300, 0x400, 0x500};
    for (const u64 dynamic : kUpdates) {
        const GVK::PublishedPipeline* const raw = publish(dynamic);
        Check(GVK::FindPipeline(vs, ps, statics, 0) == raw, "a refresh replaces the exact entry");
        std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> refreshed{};
        Check(GVK::FindCandidates(vs, ps, refreshed) == 1 && refreshed[0] == raw,
              "a refresh replaces the template variant");
    }
    const GVK::PublishedPipeline* const last = GVK::FindPipeline(vs, ps, statics, 0);
    Check(last != nullptr && last->dynamic_base_hash == 0x500, "the fourth refresh is the last");
    Check(GVK::HasStableEntry(vs, ps, statics, 0, 0x600),
          "the spent budget makes the entry stable for any later state");
    (void)publish(0x600);
    Check(GVK::FindPipeline(vs, ps, statics, 0) == last && last->dynamic_base_hash == 0x500,
          "the fifth snapshot refresh is ignored");
    GVK::Shutdown();
}

/// Path B prefers the variant that served the most draws when scores tie, and a dominant
/// dynamic-state mismatch replaces a published snapshot at runtime (bounded per key).
void TestDirectoryDominanceAndDynamicRefresh() {
    GVK::Initialize();
    constexpr u64 vs = 0x81000;
    constexpr u64 ps = 0x82000;
    constexpr u64 statics = 0x91;
    auto first = MakeEntry(vs, ps, statics, 0x92, 0x93, 0x94, 0x95, true);
    first->plan_id = 7;
    const GVK::PublishedPipeline* const first_raw = first.get();
    GVK::PublishPipeline(std::move(first));

    const u64 base_hits = first_raw->use_hits.load();
    GVK::NoteDynamicHit(*first_raw, 0);
    Check(first_raw->use_hits.load() == base_hits, "a zero-draw hit changes nothing");
    GVK::NoteDynamicHit(*first_raw, 5);
    Check(first_raw->use_hits.load() == base_hits + 5, "a hit adds its draw count");

    Gcn::Regs regs;
    regs.SetDefaults();

    // Below the dominance threshold the recorded snapshot stays.
    GVK::NoteDynamicMismatch(*first_raw, regs, 0x2000, 63);
    Check(GVK::FindPipeline(vs, ps, statics, 0) == first_raw,
          "a mismatch below 64 draws keeps the snapshot");
    // Reaching 64 draws of one state (more than the entry's hits) replaces it.
    GVK::NoteDynamicMismatch(*first_raw, regs, 0x2000, 1);
    const GVK::PublishedPipeline* const refreshed = GVK::FindPipeline(vs, ps, statics, 0);
    Check(refreshed != nullptr && refreshed != first_raw,
          "a dominant mismatch refreshes the exact entry");
    Check(refreshed != nullptr && refreshed->dynamic_base_hash == 0x2000,
          "the refreshed entry names the dominant dynamic state");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> candidates{};
    Check(GVK::FindCandidates(vs, ps, candidates) == 1 && candidates[0] == refreshed,
          "the refresh updates the template variant");
    Check(refreshed != nullptr && refreshed->use_hits.load() == first_raw->use_hits.load(),
          "the refresh keeps the hit count");

    // The adaptive budget is 32 refreshes per key: the 33rd dominant state is ignored.
    for (u32 i = 0; i < 31; ++i) {
        const GVK::PublishedPipeline* const before = GVK::FindPipeline(vs, ps, statics, 0);
        GVK::NoteDynamicMismatch(*before, regs, 0x3000 + i, 64);
        Check(GVK::FindPipeline(vs, ps, statics, 0) != before,
              "another dominant state refreshes until the budget is spent");
    }
    const GVK::PublishedPipeline* const last = GVK::FindPipeline(vs, ps, statics, 0);
    Check(last != nullptr && last->dynamic_base_hash == 0x3000 + 30,
          "the last budgeted refresh names its dynamic state");
    GVK::NoteDynamicMismatch(*last, regs, 0x9999, 512);
    Check(GVK::FindPipeline(vs, ps, statics, 0) == last,
          "a mismatch past kMajorityRefreshLimit leaves the entry");

    // A repeated identical PassEnv takes the lock-free fast path; an update still lands.
    GVK::PassEnv env{};
    env.table_epoch = 0x11;
    env.scene_size = 0x2D0;
    env.caps.inherited_queries = true;
    GVK::PublishPassEnv(env);
    GVK::PassEnv read{};
    Check(GVK::ReadPassEnv(read) && read.table_epoch == 0x11,
          "the first environment is readable");
    GVK::PublishPassEnv(env);
    GVK::PassEnv read_same{};
    Check(GVK::ReadPassEnv(read_same) && read_same.table_epoch == 0x11 &&
              read_same.caps.inherited_queries,
          "an identical environment stays readable through the fast path");
    env.table_epoch = 0x12;
    GVK::PublishPassEnv(env);
    GVK::PassEnv read_new{};
    Check(GVK::ReadPassEnv(read_new) && read_new.table_epoch == 0x12,
          "an updated environment is published");
    GVK::Shutdown();
}

/// A DCB chunk rollover advances the walk state and keeps the shadow, but drops the format hints
/// that described the old chunk; the table's no-activate creation must not move the active
/// stream.
void TestDcbStreamPreserveShadowOnRollover() {
    GVK::DcbStreamTable table;
    bool created = false;
    GVK::DcbStream* const a = table.Select(0x5000, &created);
    Check(created && &table.Active() == a, "the rollover test selects its stream");
    a->walk_begin = 0x5000;
    a->walk_end = 0x6000;
    a->walk_cursor = 0x5010;
    a->shadow.vs_program.address = 0x100;
    a->shadow.ps_program.address = 0x200;
    a->shadow.reg_array[0xA000] = 0x42;
    a->last_formats_hash = 0xF00D;
    a->last_inherited_hash = 0xBEEF;
    a->known.fill(~0ull);
    a->clear_state_seen = true;
    a->written_snapshot_words.push_back(0xA000);

    GVK::AdvanceStreamChunk(*a, 0x7000, 0x8000, 0x7010);
    Check(a->walk_begin == 0x7000 && a->walk_end == 0x8000 && a->walk_cursor == 0x7000,
          "the rollover starts at the new begin pointer");
    Check(a->shadow.vs_program.address == 0x100 && a->shadow.ps_program.address == 0x200,
          "the programs survive the rollover");
    Check(a->shadow.reg_array[0xA000] == 0x42, "the shadow values survive the rollover");
    Check(a->last_formats_hash == 0 && a->last_inherited_hash == 0,
          "the old chunk's format hints do not survive the rollover");
    Check(!a->clear_state_seen && !a->Has(0xA000) && a->written_snapshot_words.empty(),
          "the new chunk starts with nothing known");

    GVK::DcbStream* const active_before = table.active;
    bool created_b = false;
    GVK::DcbStream* const b = table.FindOrCreateNoActivate(0x9000, &created_b);
    Check(created_b && b != nullptr && b->dcb == 0x9000,
          "the no-activate path creates the stream");
    Check(table.active == active_before, "the no-activate path leaves the active stream alone");
    Check(table.FindOrCreateNoActivate(0x9000) == b, "a second call finds the same stream");
    Check(table.active == active_before, "finding it still does not activate it");
}

/// The snapshot must cover every word the six state functions read; a fresh register file with
/// only the snapshot (and the program pointers the recorder copies separately) gives the same
/// static/inherited/dynamic hashes and the same attachment formats.
void TestPipelineRegSnapshot() {
    const MockInstance instance;
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    regs.vs_program.address = 0x123456;
    regs.ps_program.address = 0x654321;
    regs.primitive_type = Gcn::PrimitiveType::TriangleList;
    regs.reg_array[0xA205] = 0x00032445; // PA_SU_SC_MODE_CNTL (polygon mode, culling)
    regs.reg_array[0xA204] = 0x00003F7F; // PA_CL_CLIP_CNTL
    regs.reg_array[0xA003] = 0x1;        // DB_RENDER_OVERRIDE
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_control.rop3 = Gcn::ColorControl::LogicOp::Copy;
    regs.color_control.degamma_enable = true;
    regs.reg_array[0xA2D6] = 0x3; // VGT_LS_HS_CONFIG
    regs.reg_array[0xA1C5] = 0x5; // SPI_SHADER_COL_FORMAT
    regs.color_target_mask.raw = 0xFF;
    regs.color_shader_mask.raw = 0xFF;
    for (u32 i = 0; i < 2; ++i) {
        Gcn::ColorBuffer& cb = regs.color_buffers[i];
        cb.base_address = 0x100 + i;
        cb.info.format = u32(Gcn::DataFormat::Format8_8_8_8);
        cb.info.number_type = u32(Gcn::NumberFormat::Unorm);
        cb.attrib.num_fragments_log2 = 2; // 4 samples
        cb.pitch.tile_max = 0xFF;
        cb.slice.tile_max = 0xFF;
        cb.cmask_base_address = 0x200 + i;
        cb.fmask_base_address = 0x300 + i;
    }
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    regs.depth_buffer.z_info.num_samples = 2;
    regs.depth_buffer.z_read_base = 0x1000;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.stencil_read_base = 0x2000;
    regs.depth_buffer.depth_size.pitch_tile_max = 0xFF;
    regs.depth_buffer.depth_size.height_tile_max = 0xFF;
    regs.screen_scissor.top_left_x = -8;
    regs.screen_scissor.top_left_y = -4;
    regs.screen_scissor.bottom_right_x = 1920;
    regs.screen_scissor.bottom_right_y = 1080;
    regs.window_offset.window_x_offset = 16;
    regs.window_offset.window_y_offset = 8;
    regs.window_scissor.top_left_x = 1;
    regs.window_scissor.top_left_y = 2;
    regs.window_scissor.bottom_right_x = 1919;
    regs.window_scissor.bottom_right_y = 1079;
    regs.generic_scissor.top_left_x = 3;
    regs.generic_scissor.top_left_y = 4;
    regs.generic_scissor.bottom_right_x = 1918;
    regs.generic_scissor.bottom_right_y = 1078;
    regs.viewports[0].xscale = 960.0f;
    regs.viewports[0].xoffset = 960.0f;
    regs.viewports[0].yscale = -540.0f;
    regs.viewports[0].yoffset = 540.0f;
    regs.viewports[0].zscale = 0.5f;
    regs.viewports[0].zoffset = 0.5f;
    regs.viewports[1].xscale = 320.0f;
    regs.viewports[1].xoffset = 320.0f;
    regs.viewport_scissors[0].top_left_x = 5;
    regs.viewport_scissors[0].top_left_y = 6;
    regs.viewport_scissors[0].bottom_right_x = 1917;
    regs.viewport_scissors[0].bottom_right_y = 1077;
    regs.viewport_depths[0].zmin = 0.25f;
    regs.viewport_depths[0].zmax = 0.75f;
    regs.reg_array[0xA206] = 0x73; // PA_CL_VTE_CNTL
    regs.reg_array[0xA292] = 0x2;  // PA_SC_MODE_CNTL_0
    regs.reg_array[0xA200] = 0x1F; // DB_DEPTH_CONTROL
    regs.depth_render_control.depth_clear_enable = true;
    regs.depth_render_control.stencil_clear_enable = true;
    regs.depth_bounds_min = 0.125f;
    regs.depth_bounds_max = 0.875f;
    regs.reg_array[0xA282] = 0x10; // PA_SU_LINE_CNTL
    regs.poly_offset.depth_bias = 1.5f;
    regs.poly_offset.front_scale = 2.0f;
    regs.poly_offset.front_offset = 3.0f;
    regs.poly_offset.back_scale = 4.0f;
    regs.poly_offset.back_offset = 5.0f;
    regs.stencil_control.stencil_fail_front = Gcn::StencilFunc::Keep;
    regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::ReplaceOp;
    regs.stencil_ref_front.stencil_test_val = 0x11;
    regs.stencil_ref_front.stencil_mask = 0x22;
    regs.stencil_ref_front.stencil_write_mask = 0x33;
    regs.stencil_ref_front.stencil_op_val = 0x44;
    regs.stencil_ref_back.stencil_test_val = 0x55;
    regs.stencil_ref_back.stencil_mask = 0x66;
    regs.stencil_ref_back.stencil_write_mask = 0x77;
    regs.stencil_ref_back.stencil_op_val = 0x88;
    regs.blend_constants = {0.1f, 0.2f, 0.3f, 0.4f};
    regs.enable_primitive_restart = 1;
    regs.primitive_restart_index = 0xFFFF;

    const u32 prim = u32(regs.primitive_type);
    const u64 statics = GVK::HashGamePipelineStaticState(regs, prim);
    const u64 plain = GVK::HashGamePipelineStaticStateNoFormats(regs, prim);
    const u64 inherited = GVK::HashInheritedPassState(regs);
    const u64 dynamic = GVK::HashDynamicBaseState(regs);

    GVK::PipelineRegSnapshot snap;
    GVK::CaptureRegSnapshot(regs, snap);
    Check(GVK::InSnapshotRanges(0xA000) && GVK::InSnapshotRanges(0xA1C4) &&
              GVK::InSnapshotRanges(0xC242) && GVK::InSnapshotRanges(0xA318) &&
              !GVK::InSnapshotRanges(0xA0FF),
          "the snapshot ranges name the state words and leave the gaps between them alone");

    Gcn::Regs applied;
    applied.SetDefaults();
    GVK::ApplyRegSnapshot(snap, applied);
    applied.vs_program = regs.vs_program;
    applied.ps_program = regs.ps_program;
    Check(GVK::HashGamePipelineStaticState(applied, prim) == statics,
          "the snapshot reproduces the static hash");
    Check(GVK::HashGamePipelineStaticStateNoFormats(applied, prim) == plain,
          "the snapshot reproduces the no-formats hash");
    Check(GVK::HashInheritedPassState(applied) == inherited,
          "the snapshot reproduces the inherited pass hash");
    Check(GVK::HashDynamicBaseState(applied) == dynamic,
          "the snapshot reproduces the dynamic base hash");
    Vulkan::PipelineRenderingFormats from_regs;
    Vulkan::PipelineRenderingFormats from_snap;
    Check(GVK::BuildFormatsFromRegsImpl(instance, regs, from_regs) &&
              GVK::BuildFormatsFromRegsImpl(instance, applied, from_snap) &&
              GVK::SameRenderingFormats(from_regs, from_snap),
          "the snapshot reproduces the attachment formats");

    // Written words the static hash consumes must agree; unwritten ones come from the snapshot.
    std::array<u64, kKnownWords> written{};
    Check(GVK::SnapshotMatchesWrittenStatics(snap, regs, written, Gcn::Regs::NumRegs),
          "an empty written set never contradicts the snapshot");
    written[0xA1E0 / 64] |= u64{1} << (0xA1E0 % 64);
    written[0xC242 / 64] |= u64{1} << (0xC242 % 64);
    written[0xA318 / 64] |= u64{1} << (0xA318 % 64);
    written[0xA1C4 / 64] |= u64{1} << (0xA1C4 % 64);
    written[0xA203 / 64] |= u64{1} << (0xA203 % 64);
    Check(GVK::SnapshotMatchesWrittenStatics(snap, regs, written, Gcn::Regs::NumRegs),
          "matching written statics agree with the snapshot");
    Gcn::Regs mutated;
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.reg_array[0xA1E0] ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs),
          "a written blend control that differs breaks the match");
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.reg_array[0xC242] ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs),
          "a written primitive type that differs breaks the match");
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.reg_array[0xA1C4] ^= 0x40;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs),
          "a written SPI_SHADER_Z_FORMAT that differs breaks the match");
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.reg_array[0xA203] ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs),
          "a written DB_SHADER_CONTROL that differs breaks the match");
    // An unwritten differing word is supplied by the snapshot and must not reject.
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.reg_array[0xA204] ^= 0xFF;
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs),
          "an unwritten static word is not compared");

    // BB_GAME_VK_DIRECT_STATICS_MASK: dynamic/unused bits are masked and match HashStatics.
    const u64 masked_statics = GVK::HashGamePipelineStaticState(regs, prim, true);
    auto set_written = [&](u32 word) { written[word / 64] |= u64{1} << (word % 64); };
    set_written(0xA205);
    set_written(0xA204);
    set_written(0xA003);
    set_written(0xA318 + 4);
    set_written(0xA318 + 2 * 15 + 4);
    set_written(0xA010);
    set_written(0xA011);

    // 1. PA_SU_SC_MODE_CNTL: cull/front_face/offset are dynamic; PolyMode/provoking are static.
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.polygon_control.cull_front ^= 1;
    mutated.polygon_control.front_face =
        mutated.polygon_control.front_face == Gcn::FrontFace::Clockwise
            ? Gcn::FrontFace::CounterClockwise
            : Gcn::FrontFace::Clockwise;
    mutated.polygon_control.enable_polygon_offset_front ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, false),
          "unmasked rejects dynamic PA_SU_SC_MODE_CNTL");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked accepts dynamic PA_SU_SC_MODE_CNTL");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true) == masked_statics,
          "masked HashStatics ignores dynamic PA_SU_SC_MODE_CNTL");
    mutated.polygon_control.provoking_vtx_last =
        mutated.polygon_control.provoking_vtx_last == Gcn::ProvokingVtxLast::Last
            ? Gcn::ProvokingVtxLast::First
            : Gcn::ProvokingVtxLast::Last;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked still rejects provoking_vtx_last");

    // 2. PA_CL_CLIP_CNTL: dx_rasterization_kill/clip_disable are dynamic; clip_space is static.
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.clipper_control.dx_rasterization_kill ^= 1;
    mutated.clipper_control.clip_disable ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, false),
          "unmasked rejects dynamic PA_CL_CLIP_CNTL");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked accepts dynamic PA_CL_CLIP_CNTL");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true) == masked_statics,
          "masked HashStatics ignores dynamic PA_CL_CLIP_CNTL");
    mutated.clipper_control.zclip_near_disable ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked still rejects ZclipEnable change");

    // 3. DB_RENDER_OVERRIDE: fast_z_disable is unused; disable_viewport_clamp is static.
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.depth_render_override.fast_z_disable ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, false),
          "unmasked rejects non-clamp DB_RENDER_OVERRIDE");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked accepts non-clamp DB_RENDER_OVERRIDE");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true) == masked_statics,
          "masked HashStatics ignores non-clamp DB_RENDER_OVERRIDE");
    mutated.depth_render_override.disable_viewport_clamp ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked still rejects disable_viewport_clamp");

    // 4. CB_COLOR<i>_INFO: bound fast_clear & unbound slot are masked; bound format is not.
    std::memcpy(&mutated, &regs, sizeof(mutated));
    mutated.color_buffers[0].info.fast_clear ^= 1;
    mutated.color_buffers[2].info.format ^= 1; // slot 2 is unbound
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, false),
          "unmasked rejects bound fast_clear / unbound CB_COLOR_INFO");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked accepts bound fast_clear and unbound CB_COLOR_INFO");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true) == masked_statics,
          "masked HashStatics ignores bound fast_clear and unbound CB_COLOR_INFO");
    mutated.color_buffers[0].info.format ^= 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true),
          "masked still rejects bound CB_COLOR0_INFO format");

    // 5. Inactive DB_Z_INFO / DB_STENCIL_INFO (z_read_base == 0, stencil_read_base == 0).
    Gcn::Regs no_db = regs;
    no_db.depth_buffer.z_read_base = 0;
    no_db.depth_buffer.stencil_read_base = 0;
    GVK::PipelineRegSnapshot no_db_snap{};
    GVK::CaptureRegSnapshot(no_db, no_db_snap);
    const u64 no_db_statics = GVK::HashGamePipelineStaticState(no_db, prim, true);
    mutated = no_db;
    mutated.reg_array[0xA010] ^= 0x1000000u;
    mutated.reg_array[0xA011] ^= 0x1u;
    Check(!GVK::SnapshotMatchesWrittenStatics(no_db_snap, mutated, written, Gcn::Regs::NumRegs,
                                              false),
          "unmasked rejects inactive DB_Z_INFO/DB_STENCIL_INFO");
    Check(GVK::SnapshotMatchesWrittenStatics(no_db_snap, mutated, written, Gcn::Regs::NumRegs,
                                             true),
          "masked accepts inactive DB_Z_INFO/DB_STENCIL_INFO");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true) == no_db_statics,
          "masked HashStatics ignores inactive DB_Z_INFO/DB_STENCIL_INFO");
}

/// The adaptive refresh (NoteDynamicMismatch) replaces the chosen variant without a publication
/// through PublishPipeline: the seed cache's generation key must notice it as well.
void TestDirectoryAdaptiveRefreshGeneration() {
    GVK::Initialize();
    constexpr u64 vs = 0x91000;
    constexpr u64 ps = 0x92000;
    auto entry = MakeEntry(vs, ps, 0xE1, 0xE2, 0xE3, 0xE4, 0xD1, true);
    const GVK::PublishedPipeline* const raw = entry.get();
    GVK::PublishPipeline(std::move(entry));
    Check(GVK::FindPipeline(vs, ps, 0xE1, 0) == raw, "the refresh test finds its entry");
    const u64 generation = GVK::DirectoryGeneration();
    Gcn::Regs live{};
    live.SetDefaults();
    live.blend_constants[0] = 0.5f; // a dynamic word inside the snapshot
    const u64 live_hash = GVK::HashDynamicBaseState(live);
    GVK::NoteDynamicMismatch(*raw, live, live_hash, 64);
    Check(GVK::DirectoryGeneration() > generation,
          "an adaptive refresh bumps the directory generation");
    const GVK::PublishedPipeline* const refreshed = GVK::FindPipeline(vs, ps, 0xE1, 0);
    Check(refreshed != nullptr && refreshed != raw && refreshed->dynamic_base_hash == live_hash,
          "the refreshed entry replaces the exact key");
    GVK::Shutdown();
}

void TestDirectoryMultiVariant() {
    GVK::Initialize();
    constexpr u64 vs = 0x60000;
    constexpr u64 ps = 0x70000;
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> published{};
    for (u32 i = 0; i < GVK::kMaxTemplateVariants; ++i) {
        auto entry = MakeEntry(vs, ps, 0x1000 + i, 0x2000 + i, 0x3000 + i, 0x4000 + i,
                               0x5000 + i, true);
        published[i] = entry.get();
        GVK::PublishPipeline(std::move(entry));
    }
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> found{};
    Check(GVK::FindCandidates(vs, ps, found) == GVK::kMaxTemplateVariants,
          "every distinct variant is a candidate");
    for (u32 i = 0; i < GVK::kMaxTemplateVariants; ++i) {
        Check(found[i] == published[i], "the candidates keep publication order");
    }
    Check(GVK::FindTemplate(vs, ps, 0x2000) == nullptr,
          "a multi-variant pair is not a unique template");

    auto seventh = MakeEntry(vs, ps, 0x1000 + GVK::kMaxTemplateVariants,
                             0x2000 + GVK::kMaxTemplateVariants,
                             0x3000 + GVK::kMaxTemplateVariants,
                             0x4000 + GVK::kMaxTemplateVariants,
                             0x5000 + GVK::kMaxTemplateVariants, true);
    GVK::PublishPipeline(std::move(seventh));
    Check(GVK::FindCandidates(vs, ps, found) == 0,
          "an overflowed pair refuses every candidate");
    Check(GVK::FindTemplate(vs, ps, 0x2000) == nullptr,
          "an overflowed pair is not a unique template");
    GVK::Shutdown();
}

/// The span delta is committed at accepted draws only: writes after the last draw (or of a
/// rejected one) belong to the GPU thread's own walk, and last-write-wins must dedupe.
void TestSpanDeltaTracker() {
    GVK::SpanDeltaTracker delta;
    std::vector<std::pair<u32, u32>> out;
    bool has_index_base = false;
    u64 index_base = 0;
    bool has_index_type = false;
    u32 index_type = 0;
    bool has_num_instances = false;
    u32 num_instances = 1;
    bool has_target_hint_reg = false;
    delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                   has_num_instances, num_instances, has_target_hint_reg);
    Check(out.empty() && !has_index_base && !has_index_type && !has_num_instances,
          "an empty tracker finalizes to nothing");

    delta.RecordWrite(0xA200, 1);
    delta.RecordWrite(0xA1E0, 5);
    delta.RecordWrite(0xA200, 2); // last write wins
    delta.NoteIndexBase(0x123456789ull);
    delta.CommitDraw();
    // After the last accepted draw: these are outside the span.
    delta.RecordWrite(0xA200, 3);
    delta.NoteIndexType(1);
    delta.NoteNumInstances(7);

    delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                   has_num_instances, num_instances, has_target_hint_reg);
    Check(out.size() == 2, "only committed writes are replayed");
    Check(out.size() == 2 && out[0].first == 0xA1E0 && out[0].second == 5 &&
              out[1].first == 0xA200 && out[1].second == 2,
          "the delta is last-write-wins and word-ordered");
    Check(has_index_base && index_base == 0x123456789ull,
          "a committed draw commits the index base");
    Check(!has_index_type && !has_num_instances,
          "pending index type/instances after the last draw are not committed");

    delta.Clear();
    delta.RecordWrite(0xA282, 9);
    delta.CommitDraw();
    delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                   has_num_instances, num_instances, has_target_hint_reg);
    Check(out.size() == 1 && out[0].first == 0xA282 && out[0].second == 9 && !has_index_base,
          "Clear forgets the previous span's state");

    // The 40-bit base travels through has_index_base/index_base, not through the raw 0xA1F9
    // word: its upper 24 bits are not address bits, so a delta only needs the composed value.
    delta.Clear();
    delta.NoteIndexBase(0x12C01E0210ull);
    delta.CommitDraw();
    delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                   has_num_instances, num_instances, has_target_hint_reg);
    Check(out.empty(), "an index base adds no raw register word to the delta");
    Check(has_index_base && index_base == 0x12C01E0210ull,
          "the full 40-bit index base survives without a 0xA1F9 write");
}

/// BB_GAME_VK_DIRECT_DELTA_FAST must reproduce the classic vector copy plus std::stable_sort
/// exactly: one value per word (the last write), ascending word order, same flags.
void TestSpanDeltaTrackerFastFinalize() {
    const auto finalize = [](GVK::SpanDeltaTracker& delta, bool fast,
                             std::vector<std::pair<u32, u32>>& out) {
        bool has_index_base = false;
        u64 index_base = 0;
        bool has_index_type = false;
        u32 index_type = 0;
        bool has_num_instances = false;
        u32 num_instances = 1;
        bool has_target_hint_reg = false;
        delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                       has_num_instances, num_instances, has_target_hint_reg, fast);
    };

    GVK::SpanDeltaTracker empty;
    std::vector<std::pair<u32, u32>> fast_out;
    std::vector<std::pair<u32, u32>> slow_out;
    finalize(empty, true, fast_out);
    Check(fast_out.empty(), "an empty tracker finalizes to nothing on the fast path");
    finalize(empty, false, slow_out);
    Check(fast_out == slow_out, "both finalize paths agree on an empty tracker");

    // Duplicates in one commit and across commits, out of word order, plus the top word.
    const std::array<std::pair<u32, u32>, 9> writes{{
        {0xC242, 7},
        {0xA1E0, 5},
        {0xC242, 9},
        {0xA000, 1},
        {0xA1E0, 6},
        {Gcn::Regs::NumRegs - 1, 0x5A5A},
        {0xA000, 2},
        {0xA205, 3},
        {0xA1E0, 0x11},
    }};
    GVK::SpanDeltaTracker delta;
    for (std::size_t i = 0; i < writes.size(); ++i) {
        delta.RecordWrite(writes[i].first, writes[i].second);
        if (i == 4) {
            delta.CommitDraw();
        }
    }
    delta.CommitDraw();
    finalize(delta, true, fast_out);
    finalize(delta, false, slow_out);
    Check(fast_out == slow_out, "the fast delta equals the stable-sort delta");
    Check(fast_out.size() == 5 && fast_out.front().first == 0xA000 &&
              fast_out.front().second == 2 && fast_out.back().first == Gcn::Regs::NumRegs - 1 &&
              fast_out.back().second == 0x5A5A,
          "the fast delta keeps last-write-wins in ascending word order");

    // A word outside the register file is not a stream write: both paths must ignore it.
    delta.RecordWrite(Gcn::Regs::NumRegs, 0xDEAD);
    Check(delta.pending_writes.empty(), "an out-of-range register word is dropped");

    // A second span must reuse the dense scratch without leaking the previous span's words
    // (the generation stamp is the only thing that separates them).
    delta.Clear();
    delta.RecordWrite(0xA200, 0x77);
    delta.RecordWrite(0xA1E0, 0x88);
    delta.RecordWrite(0xA200, 0x99);
    delta.CommitDraw();
    finalize(delta, true, fast_out);
    finalize(delta, true, fast_out);
    finalize(delta, false, slow_out);
    Check(fast_out == slow_out, "the reused fast scratch equals the stable-sort delta");
    Check(fast_out.size() == 2 && fast_out[0].first == 0xA1E0 &&
              fast_out[0].second == 0x88 && fast_out[1].first == 0xA200 &&
              fast_out[1].second == 0x99,
          "the reused fast scratch carries only the second span's words");

    // A second finalize of a cleared tracker must not leak the previous span's words.
    delta.Clear();
    finalize(delta, true, fast_out);
    Check(fast_out.empty(), "Clear empties the fast path's reuse scratch");
}

/// BB_GAME_VK_DIRECT_SEED_CACHE keys on the stream's seed_version: every input the template
/// seed and its hashes depend on must bump it, and nothing else may.
void TestDcbStreamSeedVersion() {
    GVK::DcbStream stream;
    Check(stream.seed_version == 0, "a fresh stream starts at version 0");
    stream.MarkKnown(0xA200, 1); // DB_DEPTH_CONTROL: a snapshot word
    Check(stream.seed_version == 1,
          "the first write of a snapshot word invalidates the seed");
    stream.MarkKnown(0xA200, 1);
    Check(stream.seed_version == 1, "rewriting a known snapshot word keeps the seed");
    stream.MarkKnown(0xA1F9, 2); // VGT_DMA_BASE_HI/VGT_DMA_BASE: per-draw, not snapshot words
    Check(stream.seed_version == 1, "a per-draw word does not invalidate the seed");
    Check(stream.Has(0xA1F9) && stream.Has(0xA1FA), "the per-draw words are known");
    stream.MarkKnown(0xA1FB, 1); // an unknown, non-snapshot word
    Check(stream.seed_version == 1, "an unknown non-snapshot word does not invalidate");
    Check(stream.Has(0xA1FB), "the written word is known");

    const u64 before_reset = stream.seed_version;
    GVK::ResetStreamCursor(stream, 0x1000, 0x2000, 0x1010);
    Check(stream.seed_version == before_reset + 1, "a stream reset invalidates the seed");
    Check(stream.written_snapshot_words.empty() && !stream.Has(0xA200),
          "the reset forgets the known and written snapshot words");
    GVK::AdvanceStreamChunk(stream, 0x3000, 0x4000, 0x3010);
    Check(stream.seed_version == before_reset + 2, "a chunk rollover invalidates the seed");

    // The cache also holds the stream's identity: an evicted entry may be replaced at the same
    // address, and only a unique serial tells the two apart.
    GVK::DcbStreamTable table;
    GVK::DcbStream* const first = table.Select(0x5000);
    GVK::DcbStream* const second = table.Select(0x6000);
    Check(first->serial != 0 && second->serial != 0 && first->serial != second->serial,
          "created streams get unique serials");
}

/// Granular static_regs_version vs dynamic_version and DrawCache key/tag validation.
void TestGranularSeedAndDrawCache() {
    Check(GVK::StaticSeedWordMask(0xA200) == 0u,
          "DB_DEPTH_CONTROL (0xA200) is purely dynamic and does not affect static seed");
    Check(GVK::StaticSeedWordMask(0xA205, true) == 0x000800F8u,
          "PA_SU_SC_MODE_CNTL (0xA205) masks out cull/front-face dynamic bits");
    Check(GVK::StaticSeedWordMask(0xA205, false) == ~0u,
          "PA_SU_SC_MODE_CNTL (0xA205) keeps all bits when mask_statics is false");
    Check(GVK::StaticSeedWordMask(0xA203) == ~0u,
          "DB_SHADER_CONTROL (0xA203) is a full static seed word");
    Check(GVK::StaticSeedWordMask(0xA318 + 4) == ~0u && GVK::StaticSeedWordMask(0xA318 + 1) == 0u,
          "CB_COLOR0 info (+4) is static while pitch (+1) is not");

    GVK::DcbStream stream;
    Check(stream.static_regs_version == 0 && stream.dynamic_version == 0,
          "fresh stream starts with granular versions at 0");
    stream.MarkKnown(0xA200, 1); // DB_DEPTH_CONTROL: dynamic snapshot word
    Check(stream.static_regs_version == 0 && stream.dynamic_version == 1,
          "dynamic snapshot word bumps dynamic_version, not static_regs_version");
    stream.MarkKnown(0xA203, 1); // DB_SHADER_CONTROL: static snapshot word
    Check(stream.static_regs_version == 1 && stream.dynamic_version == 1,
          "static snapshot word bumps static_regs_version");
    stream.MarkKnown(0xA203, 1);
    Check(stream.static_regs_version == 1 && stream.dynamic_version == 1,
          "rewriting known word does not bump granular versions");

    GVK::DrawCache::Key a{};
    a.vs = 0x1000;
    a.ps = 0x2000;
    a.material_hash = 0x12345678ull;
    GVK::DrawCache::Key b = a;
    Check(GVK::DrawCache::KeysEqual(a, b), "identical DrawCache keys match");
    b.material_hash = 0x87654321ull;
    Check(!GVK::DrawCache::KeysEqual(a, b), "changed material_hash invalidates DrawCache key");

    GVK::DrawResTags tags;
    tags.Add(0, 1);
    Check(tags.count == 0 && tags.StillValid(), "tag 0 is ignored and always valid");
    for (u32 i = 1; i <= GVK::DrawResTags::kMaxTags; ++i) {
        tags.Add(i, 1);
    }
    Check(!tags.overflow && tags.count == GVK::DrawResTags::kMaxTags,
          "DrawResTags holds up to kMaxTags (16) without overflow");
    tags.Add(GVK::DrawResTags::kMaxTags + 1, 1);
    Check(tags.overflow && !tags.StillValid(), "17th image tag marks overflow");

    GVK::DrawResTags range_tags;
    range_tags.Add(GVK::ResCache::kMaxImageTag + 1, 1);
    Check(range_tags.overflow && !range_tags.StillValid(),
          "out-of-range image tag marks overflow");

    GVK::HostRowIndices hi;
    Check(hi.CanHostPrep() && hi.CanCacheInDrawCache(),
          "fresh HostRowIndices allows HostPrep and DrawCache");
    hi.ordinal_overflow = true;
    Check(!hi.CanHostPrep() && hi.CanCacheInDrawCache(),
          "ordinal_overflow blocks HostPrep but allows DrawCache");
    hi.ordinal_overflow = false;
    hi.has_storage_image = true;
    Check(!hi.CanHostPrep() && hi.CanCacheInDrawCache(),
          "has_storage_image blocks HostPrep but allows DrawCache");
    hi.has_pending = true;
    Check(!hi.CanHostPrep() && !hi.CanCacheInDrawCache(),
          "has_pending blocks both HostPrep and DrawCache");
}

void TestDrawCacheOptAndTwoWayResCache() {
    // 1. ResCache 2-way: find two image keys and two sampler keys that map to the same set.
    auto res_cache = std::make_unique<GVK::ResCache>();
    const GVK::ResCache::Epoch epoch{1, 1, 1};
    GVK::ResCache::ImageKey ik0{{1, 2, 3, 4, 5, 6, 7, 8}, 0x100, 1, 0, false};
    const u32 target_iset = GVK::ResCache::ImageSet(ik0);
    GVK::ResCache::ImageKey ik1 = ik0;
    for (u32 x = 2; x < 100000; ++x) {
        ik1.dwords[0] = x;
        if (GVK::ResCache::ImageSet(ik1) == target_iset) {
            break;
        }
    }
    GVK::ResCache::ImageKey ik2 = ik0;
    for (u32 x = ik1.dwords[0] + 1; x < 200000; ++x) {
        ik2.dwords[0] = x;
        if (GVK::ResCache::ImageSet(ik2) == target_iset) {
            break;
        }
    }
    Check(GVK::ResCache::ImageSet(ik1) == target_iset &&
              GVK::ResCache::ImageSet(ik2) == target_iset,
          "found colliding ResCache image keys for 2-way test");
    res_cache->StoreImage(ik0, epoch, 0, 0, 10, false, 1);
    res_cache->StoreImage(ik1, epoch, 0, 0, 20, false, 2);
    u64 seq = 0;
    bool is_null = true;
    Check(res_cache->LookupImage(ik0, epoch, seq, is_null) && seq == 10,
          "2-way ResCache retains first colliding image");
    Check(res_cache->LookupImage(ik1, epoch, seq, is_null) && seq == 20,
          "2-way ResCache retains second colliding image");
    // Touch ik0 so ik1 becomes LRU, then store ik2 -> ik1 evicted, ik0 and ik2 remain.
    (void)res_cache->LookupImage(ik0, epoch, seq, is_null);
    res_cache->StoreImage(ik2, epoch, 0, 0, 30, false, 3);
    Check(res_cache->LookupImage(ik0, epoch, seq, is_null) && seq == 10,
          "2-way ResCache keeps MRU image on 3rd store");
    Check(!res_cache->LookupImage(ik1, epoch, seq, is_null),
          "2-way ResCache evicts LRU image on 3rd store");
    Check(res_cache->LookupImage(ik2, epoch, seq, is_null) && seq == 30,
          "2-way ResCache stores 3rd image");

    GVK::ResCache::SamplerKey sk0{{1, 2, 3, 4}, 0x200, 0, 1, false};
    const u32 target_sset = GVK::ResCache::SamplerSet(sk0);
    GVK::ResCache::SamplerKey sk1 = sk0;
    for (u32 x = 2; x < 100000; ++x) {
        sk1.raw4[0] = x;
        if (GVK::ResCache::SamplerSet(sk1) == target_sset) {
            break;
        }
    }
    Check(GVK::ResCache::SamplerSet(sk1) == target_sset,
          "found colliding ResCache sampler keys for 2-way test");
    res_cache->StoreSampler(sk0, epoch, 11, 4);
    res_cache->StoreSampler(sk1, epoch, 22, 5);
    Check(res_cache->LookupSampler(sk0, epoch, seq) && seq == 11,
          "2-way ResCache retains first colliding sampler");
    Check(res_cache->LookupSampler(sk1, epoch, seq) && seq == 22,
          "2-way ResCache retains second colliding sampler");

    // 2. WitnessMemo 512x4 and DrawCache 1024x8 dimensions & multi-pass storage.
    Check(GVK::WitnessMemo::kSets == 512 && GVK::WitnessMemo::kWays == 4,
          "WitnessMemo is 512x4");
    Check(GVK::DrawCache::kSets == 1024 && GVK::DrawCache::kWays == 8,
          "DrawCache is 1024x8");
    auto draw_cache = std::make_unique<GVK::DrawCache>();
    GVK::PublishedPipeline pub_a{};
    pub_a.formats_hash = 0xAAAA;
    GVK::PublishedPipeline pub_b{};
    pub_b.formats_hash = 0xBBBB;
    GVK::DrawCache::Key dk{};
    dk.vs = 0x1000;
    dk.ps = 0x2000;
    dk.material_hash = 0x5555;
    auto dset = draw_cache->SetAt(GVK::DrawCache::SetIndex(dk));
    dset[0].valid = true;
    dset[0].key = dk;
    dset[0].pub = &pub_a;
    dset[1].valid = true;
    dset[1].key = dk;
    dset[1].pub = &pub_b;
    const GVK::PublishedPipeline* found_b = nullptr;
    for (u32 w = 0; w < GVK::DrawCache::kWays; ++w) {
        if (dset[w].valid && GVK::DrawCache::KeysEqual(dset[w].key, dk) &&
            dset[w].pub->formats_hash == 0xBBBB) {
            found_b = dset[w].pub;
            break;
        }
    }
    Check(found_b == &pub_b, "DrawCache set can hold multiple passes with same key");
}

/// The streaming digest the recorder folds in while it walks: an overwrite of the ring buffer
/// after publication must not change the digest the span committed.
void TestIncrementalPacketHash() {
    const auto header = [](BbCp::Op op, u32 body_words) {
        return (3u << 30) | ((body_words - 1) << 16) | (u32(op) << 8);
    };
    std::array<u32, 16> buffer{};
    u32 at = 0;
    const auto put = [&](u32 packet_header, std::initializer_list<u32> body) {
        buffer[at++] = packet_header;
        for (const u32 word : body) {
            buffer[at++] = word;
        }
    };
    put(header(BbCp::Op::DrawIndex2, 4), {0x0000A1FAu, 0x00100000u, 0x20u, 0x30u});
    put(header(BbCp::Op::SetContextReg, 2), {0x0000A318u, 0x12345678u});
    put(header(BbCp::Op::DrawIndex2, 4), {0x0000A1FAu, 0x00200000u, 0x40u, 0x50u});
    const u32 count = at;
    const std::array<u32, 16> original = buffer;

    u64 incremental = GVK::kPacketHashInit;
    incremental = GVK::HashPacketDwordsStep(incremental, buffer.data(), 5);
    incremental = GVK::HashPacketDwordsStep(incremental, buffer.data() + 5, 3);
    incremental = GVK::HashPacketDwordsStep(incremental, buffer.data() + 8, 5);
    const u64 digest = GVK::HashPacketDwords(buffer.data(), count);
    Check(incremental == digest,
          "stepping the digest packet by packet equals hashing the whole run");

    // The ring buffer rolls over and a later frame's packets land in the same words.
    for (u32& word : buffer) {
        word ^= 0xDEADBEEFu;
    }
    Check(GVK::HashPacketDwords(original.data(), count) == digest,
          "the original run still hashes to the committed digest");
    Check(GVK::HashPacketDwords(buffer.data(), count) != digest,
          "the overwritten words hash to another digest");
    Check(incremental != GVK::HashPacketDwords(buffer.data(), count),
          "the committed digest is not the overwritten frame's digest");
}

/// A target-hint register write only counts up to the last accepted draw; the uncommitted tail
/// belongs to the GPU thread's own walk.
void TestTargetHintFlagTracking() {
    Check(GVK::IsTargetHintReg(0xA010), "DB_Z_INFO is a target hint");
    Check(GVK::IsTargetHintReg(0xA318), "CB_COLOR0_BASE is a target hint");
    Check(GVK::IsTargetHintReg(0xA31F), "CB_COLOR0_CMASK is a target hint");
    Check(GVK::IsTargetHintReg(0xA381) && GVK::IsTargetHintReg(0xA388),
          "CB_COLOR7 base and cmask are target hints");
    Check(!GVK::IsTargetHintReg(0xA08E) && !GVK::IsTargetHintReg(0xA200) &&
              !GVK::IsTargetHintReg(0xA320),
          "a mask, a blend word or a colour size is not a target hint");

    GVK::SpanDeltaTracker delta;
    std::vector<std::pair<u32, u32>> out;
    const auto finalize = [&delta, &out] {
        bool has_index_base = false;
        u64 index_base = 0;
        bool has_index_type = false;
        u32 index_type = 0;
        bool has_num_instances = false;
        u32 num_instances = 1;
        bool has_target_hint_reg = false;
        delta.Finalize(out, has_index_base, index_base, has_index_type, index_type,
                       has_num_instances, num_instances, has_target_hint_reg);
        return has_target_hint_reg;
    };
    delta.NoteTargetHintReg();
    Check(!finalize(), "a hint after the last accepted draw is outside the span");
    delta.CommitDraw();
    Check(finalize(), "an accepted draw commits the hint flag");
    delta.Clear();
    Check(!finalize(), "Clear forgets the hint flag");
}

/// The prep pool never reuses a chunk a pre-dispatch already read before its tick finished, and
/// a new reservation starts a clean generation.
void TestPrepPoolPreDispatchLifetime() {
    GVK::PrepChunkPool pool;
    pool.Initialize();
    u32 first = ~0u;
    Check(pool.Reserve(4, first) && first == 0, "the first reservation claims chunk 0");
    const u32 c = first / GVK::kPrepChunkSlots;
    Check(pool.chunks[c].gen.load() == 1, "claiming a chunk bumps its generation");
    Check(pool.chunks[c].dispatched_tick.load() == 0,
          "a fresh reservation has no dispatch hint");

    {
        std::scoped_lock lk{pool.LockFor(c)};
        pool.chunks[c].dispatched_tick.store(42, std::memory_order_release);
    }
    pool.Discard(first, 4);
    Check(pool.chunks[c].tick.load() == 42,
          "a discarded pre-dispatched chunk waits for its dispatch tick");
    pool.RetireUpTo(41);
    Check(pool.chunks[c].tick.load() == 42, "retiring below the pre-dispatch keeps the chunk");
    u32 other = ~0u;
    pool.cursor.store(c);
    Check(pool.Reserve(4, other), "another chunk is free while the pre-dispatch runs");
    Check(other != first, "the pre-dispatched chunk is not reused before its tick");
    pool.RetireUpTo(42);
    Check(pool.chunks[c].tick.load() == 0, "the completed pre-dispatch frees the chunk");
    pool.cursor.store(c);
    u32 reused = ~0u;
    Check(pool.Reserve(4, reused) && reused == first, "the freed chunk is reused");
    Check(pool.chunks[c].gen.load() == 2, "reuse bumps the generation");
    Check(pool.chunks[c].dispatched_tick.load() == 0, "reuse clears the dispatch hint");

    // The later execution submission must not free the chunk before a pre-dispatch that read it.
    {
        std::scoped_lock lk{pool.LockFor(c)};
        pool.chunks[c].dispatched_tick.store(9, std::memory_order_release);
    }
    pool.TrackSubmitted(first, 4, 5);
    Check(pool.chunks[c].tick.load() == 9,
          "a submission earlier than the pre-dispatch keeps the later tick");
    pool.RetireUpTo(9);
    Check(pool.chunks[c].tick.load() == 0, "the later of both ticks frees the chunk");

    // Re-dispatch under a different pass environment: a chunk the previous wave already read is
    // NOT "already dispatched" for the new epoch, and the hint must never shrink to the re-dispatch
    // wave's (possibly earlier) tick, or Discard would free the inputs under the older dispatch.
    u32 redispatch = ~0u;
    pool.cursor.store(c);
    Check(pool.Reserve(4, redispatch) && redispatch == first,
          "the freed chunk is free for a re-dispatch");
    {
        std::scoped_lock lk{pool.LockFor(c)};
        auto& slot = pool.chunks[c];
        slot.dispatched_tick.store(50, std::memory_order_release);
        slot.dispatched_table_epoch = 7;
        slot.dispatched_invalidation_epoch = 11;
        Check(GVK::PrepChunkPool::NeedsDispatchLocked(slot, 9, 12, vk::DescriptorSet{}),
              "another pass environment needs a re-dispatch");
        Check(!GVK::PrepChunkPool::NeedsDispatchLocked(slot, 7, 11, vk::DescriptorSet{}),
              "the same pass environment is already dispatched");
        const u64 existing = slot.dispatched_tick.load(std::memory_order_relaxed);
        slot.dispatched_table_epoch = 9;
        slot.dispatched_invalidation_epoch = 12;
        slot.dispatched_tick.store(std::max(u64{30}, existing), std::memory_order_release);
        Check(slot.dispatched_tick.load(std::memory_order_relaxed) == 50,
              "an earlier re-dispatch wave does not lower the tick");
        slot.dispatched_tick.store(
            std::max(u64{70}, slot.dispatched_tick.load(std::memory_order_relaxed)),
            std::memory_order_release);
        Check(slot.dispatched_tick.load(std::memory_order_relaxed) == 70,
              "a later re-dispatch wave raises the tick");
    }
    pool.Discard(redispatch, 4);
    Check(pool.chunks[c].tick.load() == 70,
          "the re-dispatched chunk is parked on the later tick");
    pool.RetireUpTo(69);
    Check(pool.chunks[c].tick.load() == 70, "retiring below keeps the re-dispatched chunk");
    pool.RetireUpTo(70);
    Check(pool.chunks[c].tick.load() == 0, "the completed re-dispatch frees the chunk");
    pool.Reset();

    // Two recording threads race Reserve/Discard against each other's retirement frontier: a
    // chunk may never be handed out twice while its generation is the one being recorded, and no
    // claim may leak a chunk (0 free, 0 live bits at the end).
    GVK::PrepChunkPool stress;
    stress.Initialize();
    std::mutex claims_mutex;
    std::unordered_set<u64> claims;
    std::atomic<u32> errors{0};
    const auto worker = [&](u32 id) {
        for (u32 i = 1; i <= 2000; ++i) {
            u32 slot = ~0u;
            if (!stress.Reserve(4, slot)) {
                stress.RetireUpTo(GVK::kRecordingTick - 1);
                continue;
            }
            const u32 chunk = slot / GVK::kPrepChunkSlots;
            const u64 tick = u64(id) * 1000000ull + i; // both threads' waves stay ordered
            u32 gen = 0;
            {
                std::scoped_lock lk{stress.LockFor(chunk)};
                auto& entry = stress.chunks[chunk];
                gen = entry.gen.load(std::memory_order_relaxed);
                if (entry.tick.load(std::memory_order_relaxed) != GVK::kRecordingTick ||
                    entry.live_mask.load(std::memory_order_relaxed) != 0xFu) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                // Simulate the GPU thread marking the chunk for a pre-dispatch wave.
                entry.dispatched_tick.store(tick, std::memory_order_release);
            }
            {
                std::scoped_lock lock{claims_mutex};
                // Two claims of one chunk with one generation can only happen if the chunk was
                // handed out while the recording that owned it was still live.
                if (!claims.insert((u64{chunk} << 32) | gen).second) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            stress.Discard(slot, 4);
            stress.RetireUpTo(tick);
        }
    };
    std::thread first_worker{worker, 1};
    std::thread second_worker{worker, 2};
    first_worker.join();
    second_worker.join();
    Check(errors.load() == 0, "no chunk is double-reserved while live in the stress run");
    stress.RetireUpTo(GVK::kRecordingTick - 1);
    u32 leaked = 0;
    for (u32 i = 0; i < GVK::kPrepNumChunks; ++i) {
        if (stress.chunks[i].tick.load(std::memory_order_acquire) != 0 ||
            stress.chunks[i].live_mask.load(std::memory_order_acquire) != 0) {
            ++leaked;
        }
    }
    Check(leaked == 0, "the concurrent pool leaks no chunk");
    stress.Reset();
}

/// BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT's slot-list ring: segments fill linearly, advance only
/// when the next segment is retired, refuse while every segment is still in flight, and recover
/// once the completion frontier covers the segment about to be rewritten.
void TestCpuDeckOptPack() {
    // 1. Compact DrawCache (256x4): SetIndex masking & LRU eviction.
    {
        auto compact = std::make_unique<GVK::DrawCache>(true);
        Check(compact->num_sets == GVK::DrawCache::kCompactSets &&
                  compact->num_ways == GVK::DrawCache::kCompactWays,
              "compact DrawCache is 256x4");
        Check(compact->entries.size() == 256u * 4u, "compact DrawCache allocates 1024 entries");
        GVK::DrawCache::Key k{};
        k.vs = 0x1000;
        k.ps = 0x2000;
        k.material_hash = 0xDEAD;
        const u32 set_idx = GVK::DrawCache::SetIndex(k, compact->num_sets);
        Check(set_idx < GVK::DrawCache::kCompactSets, "compact SetIndex masked to < 256");
        auto set = compact->SetAt(set_idx);
        Check(set.size() == 4, "compact SetAt returns 4 ways");
    }
    // 2. Compute SH SetShReg (sh_off >= 0x200) does not break span when allow_compute_sh_in_pass=true,
    //    while DispatchDirect still breaks span.
    {
        GVK::DcbStream stream{};
        const std::array<u32, 2> compute_sh_body{0x200u, 0x12345678u};
        Check(GVK::BreaksSpanForStream(stream, BbCp::Op::SetShReg, compute_sh_body.data(),
                                       u32(compute_sh_body.size()), false, false, false, false,
                                       false),
              "default: compute SetShReg >= 0x200 breaks span");
        Check(!GVK::BreaksSpanForStream(stream, BbCp::Op::SetShReg, compute_sh_body.data(),
                                        u32(compute_sh_body.size()), false, false, false, false,
                                        true),
              "cpu_deck_opt: compute SetShReg >= 0x200 keeps span open");
        const std::array<u32, 3> dispatch_body{1u, 1u, 1u};
        Check(GVK::BreaksSpanForStream(stream, BbCp::Op::DispatchDirect, dispatch_body.data(),
                                       u32(dispatch_body.size()), false, false, false, false,
                                       true),
              "cpu_deck_opt: DispatchDirect still breaks span");
    }
    // 3. Lock-free host_prepped seqlock check.
    {
        GVK::PrepChunkPool::Chunk slot{};
        const vk::DescriptorSet ds{};
        slot.tick.store(GVK::kRecordingTick, std::memory_order_relaxed);
        slot.dispatched_table_epoch = 7;
        slot.dispatched_invalidation_epoch = 11;
        slot.dispatched_ready_set = ds;
        slot.host_resolve_snapshot = 42;
        slot.host_prepped.store(true, std::memory_order_relaxed);
        slot.host_prep_seq.store(2, std::memory_order_relaxed);

        Check(GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 11, ds, 42),
              "lock-free host_prepped matches when seq even & epochs match");
        Check(!GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 8, 11, ds, 42),
              "lock-free host_prepped rejects mismatched table_epoch");
        Check(!GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 11, ds, 43),
              "lock-free host_prepped rejects mismatched resolve_snapshot");
        slot.host_prep_seq.store(3, std::memory_order_relaxed);
        Check(!GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 11, ds, 42),
              "lock-free host_prepped rejects odd seqlock");
        slot.host_prep_seq.store(4, std::memory_order_relaxed);
        slot.host_prepped.store(false, std::memory_order_relaxed);
        Check(!GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 11, ds, 42),
              "lock-free host_prepped rejects host_prepped=false");
        slot.host_prepped.store(true, std::memory_order_relaxed);
        slot.tick.store(5, std::memory_order_relaxed);
        Check(!GVK::PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 11, ds, 42),
              "lock-free host_prepped rejects non-recording tick");
    }
}

void TestSlotListSegmentRing() {
    GVK::SlotListRing ring;
    u32 first = ~0u;
    u32 segment = ~0u;
    Check(!ring.TryAlloc(0, 100, 0, first, segment), "a zero-length slot list is refused");
    Check(!ring.TryAlloc(GVK::kSlotListSegmentCapacity + 1, 100, 0, first, segment),
          "a slot list wider than one segment is refused");
    Check(ring.TryAlloc(10, 100, 0, first, segment) && first == 0 && segment == 0,
          "the first allocation starts segment 0");
    Check(ring.TryAlloc(GVK::kSlotListSegmentCapacity - 10, 100, 0, first, segment) &&
              first == 10 && segment == 0,
          "a segment fills up to its capacity without advancing");
    Check(ring.TryAlloc(1, 200, 0, first, segment) &&
              first == GVK::kSlotListSegmentCapacity && segment == 1,
          "a full segment advances to the next, retired one");
    Check(ring.seg_ticks[0] == 100 && ring.seg_ticks[1] == 200,
          "each segment records the tick of the wave that wrote it");

    // Fill every remaining segment without a completion: 16 in-flight segments mean no list.
    for (u32 s = 2; s < GVK::kSlotListSegments; ++s) {
        Check(ring.TryAlloc(GVK::kSlotListSegmentCapacity, 200 + s, 0, first, segment) &&
                  segment == s && first == s * GVK::kSlotListSegmentCapacity,
              "every free segment is entered in order");
    }
    const u32 cursor_before = ring.seg_cursor;
    const u32 offset_before = ring.seg_offset;
    Check(!ring.TryAlloc(1, 400, 0, first, segment),
          "all segments in flight: a new wave is refused");
    Check(ring.seg_cursor == cursor_before && ring.seg_offset == offset_before,
          "a refused allocation leaves the ring's position alone");
    Check(!ring.TryAlloc(1, 400, 99, first, segment),
          "a completion below the first segment's tick still refuses");
    Check(ring.TryAlloc(1, 400, 100, first, segment) && first == 0 && segment == 0,
          "the completion frontier frees the first segment");
    Check(ring.seg_ticks[0] == 400 && ring.seg_ticks[1] == 200,
          "a reused segment starts a new fill pass with its own tick");
}

/// Per-span index ranges: adjacent and overlapping byte ranges coalesce, disjoint ones stay
/// separate without a limit, out-of-order ranges are inserted sorted, and a range ending at
/// UINT64_MAX does not wrap.
void TestIndexRangeTracking() {
    std::vector<GVK::SpanIndexBlockRange> ranges{};
    constexpr u32 shift = 16; // 64 KiB blocks
    Check(ranges.empty(), "a span with no indexed draw tracks no index range");
    GVK::NoteSpanIndexRange(ranges, 0x10000, 0x10000, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == 1 && ranges[0].end_block == 2,
          "one range covers [va, va + size)");
    GVK::NoteSpanIndexRange(ranges, 0x20000, 0x8000, shift);
    Check(ranges.size() == 1 && ranges[0].end_block == 3, "an adjacent range merges");
    GVK::NoteSpanIndexRange(ranges, 0x18000, 0x10000, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == 1 && ranges[0].end_block == 3,
          "an overlapping range merges");
    GVK::NoteSpanIndexRange(ranges, 0x40000, 0x10000, shift);
    Check(ranges.size() == 2 && ranges[1].first_block == 4 && ranges[1].end_block == 5,
          "a disjoint range is inserted");
    GVK::NoteSpanIndexRange(ranges, 0x30000, 0x10000, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == 1 && ranges[0].end_block == 5,
          "a bridging range folds both ranges into one");
    GVK::NoteSpanIndexRange(ranges, 0x90000, 0, shift);
    Check(ranges.size() == 1, "a zero-size range is ignored");

    ranges.clear();
    GVK::NoteSpanIndexRange(ranges, 0x50000, 0x10000, shift);
    GVK::NoteSpanIndexRange(ranges, 0x10000, 0x10000, shift);
    GVK::NoteSpanIndexRange(ranges, 0x30000, 0x10000, shift);
    Check(ranges.size() == 3 && ranges[0].first_block == 1 && ranges[0].end_block == 2 &&
              ranges[1].first_block == 3 && ranges[1].end_block == 4 &&
              ranges[2].first_block == 5 && ranges[2].end_block == 6,
          "out-of-order ranges are inserted in sorted order");
    GVK::NoteSpanIndexRange(ranges, 0x20000, 0x30000, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == 1 && ranges[0].end_block == 6,
          "an out-of-order range bridging several intervals coalesces them");

    ranges.clear();
    const u64 intervals[] = {0x10000, 0x30000, 0x50000};
    for (const u64 va : intervals) {
        GVK::NoteSpanIndexRange(ranges, va, 0x10000, shift);
    }
    Check(ranges.size() == 3, "three disjoint ranges stay separate");
    GVK::NoteSpanIndexRange(ranges, 0x20000, 0x30000, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == 1 && ranges[0].end_block == 6,
          "a bridge that touches every interval coalesces all of them");

    ranges.clear();
    for (u32 i = 0; i < 96; ++i) {
        // Descending insertion forces every range through the sorted insert, not the back merge.
        const u32 block = 2 * (96 - 1 - i) + 1;
        GVK::NoteSpanIndexRange(ranges, u64(block) << shift, 0x1000, shift);
    }
    bool ordered = ranges.size() == 96;
    for (u32 i = 0; ordered && i < 96; ++i) {
        ordered = ranges[i].first_block == 2 * i + 1 && ranges[i].end_block == 2 * i + 2;
    }
    Check(ordered, "96 disjoint ranges are all kept, sorted, with no overflow");
    ranges.clear();
    for (u32 i = 0; i < 128; ++i) {
        GVK::NoteSpanIndexRange(ranges, u64(2 * i + 1) << shift, 0x1000, shift);
    }
    Check(ranges.size() == 128, "128 disjoint ranges appended in order are all kept");

    ranges.clear();
    GVK::NoteSpanIndexRange(ranges, ~u64{0} - 15, 64, shift);
    Check(ranges.size() == 1 && ranges[0].first_block == ((~u64{0} - 15) >> shift) &&
              ranges[0].end_block == ((~u64{0}) >> shift) + 1,
          "a range ending at UINT64_MAX does not wrap its end block");
    GVK::NoteSpanIndexRange(ranges, ~u64{0}, 1, shift);
    Check(ranges.size() == 1 && ranges[0].end_block == ((~u64{0}) >> shift) + 1,
          "a one-byte range at UINT64_MAX stays inside the last block");
}

/// DRAW_INDEX_OFFSET_2's body is (VGT_DMA_MAX_SIZE, index offset, index count, draw initiator);
/// the draw's indices start at `index_base + index_offset * index_size`. Reading the first word
/// (the max size) resolved the index buffer thousands of indices past its start, which drew the
/// garbage geometry every D1-recorded static mesh showed. A truncated body names no offset.
void TestDrawIndexOffset2() {
    const u32 body[4] = {1000, 12, 300, 2};
    Check(GVK::DrawIndexOffset2Offset(body, 4) == 12,
          "DRAW_INDEX_OFFSET_2 takes its index offset from body[1], not max size from body[0]");
    Check(GVK::DrawIndexOffset2Offset(body, 2) == 12,
          "a two-word DRAW_INDEX_OFFSET_2 body still names its index offset");
    const u32 truncated[1] = {1000};
    Check(GVK::DrawIndexOffset2Offset(truncated, 1) == 0,
          "a DRAW_INDEX_OFFSET_2 body shorter than two words names offset 0");
}

/// SpanIndexRangeBytes: the tracked block range is turned into a byte window for
/// HasGpuWrittenInRange; a range that reaches the top of the address space must saturate instead
/// of wrapping (a wrapped size made the check cover a tiny, wrong window).
void TestSpanIndexRangeBytes() {
    constexpr u32 shift = 16;
    GVK::SpanIndexBlockRange range{4, 6};
    Check(GVK::SpanIndexRangeBytes(range, shift) == 2 * 0x10000,
          "a normal block range covers blocks << shift bytes");
    range = {4, 4};
    Check(GVK::SpanIndexRangeBytes(range, shift) == 0, "an empty block range is zero bytes");
    range = {0, ~u64{0}};
    Check(GVK::SpanIndexRangeBytes(range, shift) == ~u64{0},
          "a range over the whole address space saturates instead of wrapping to zero");
    range = {~u64{0} >> shift, (~u64{0} >> shift) + 1};
    Check(GVK::SpanIndexRangeBytes(range, shift) == 0xFFFF,
          "the last block saturates to the bytes left above its address");
    range = {0, ~u64{0}};
    Check(GVK::SpanIndexRangeBytes(range, 0) == ~u64{0},
          "shift zero keeps the whole u64 range without overflow");
}

/// SpanIntersectsSubmitRange: a submission closes an open span only when their byte ranges really
/// overlap; a span that starts before it and continues into it must not be missed, and a wrapped
/// end at the top of the address space must not look disjoint.
void TestSubmitRangeIntersection() {
    Check(GVK::SpanIntersectsSubmitRange(0x100, 8, 0x110, 4),
          "a span starting before the submission and continuing into it intersects");
    Check(GVK::SpanIntersectsSubmitRange(0x110, 4, 0x100, 8),
          "a span starting inside the submission intersects");
    Check(!GVK::SpanIntersectsSubmitRange(0x100, 4, 0x110, 4),
          "touching ranges with no shared byte do not intersect");
    Check(!GVK::SpanIntersectsSubmitRange(0x200, 4, 0x100, 4),
          "a span after the submission does not intersect");
    Check(!GVK::SpanIntersectsSubmitRange(0x100, 0, 0x100, 4),
          "an empty span intersects nothing");
    const u64 top = ~u64{0} - 3;
    Check(GVK::SpanIntersectsSubmitRange(top, 1, top, 1),
          "a one-dword span at the top of the address space still intersects itself");
    Check(!GVK::SpanIntersectsSubmitRange(top, 1, 0, 1),
          "a span at the top does not wrap around onto address zero");
}

/// BB_GAME_VK_DIRECT_DEPTH_MASK: a pass instance that omits an inactive depth/stencil makes the
/// secondary's inheritance omit it too; a bound, tested, written or depth-bounds-checked target
/// keeps the key's formats.
void TestDepthMaskFormats() {
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.depth_control.depth_enable = 0;
    regs.depth_control.stencil_enable = 0;
    regs.depth_control.depth_bounds_enable = 0;
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    regs.depth_buffer.z_read_base = 0x1000;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Invalid;
    regs.depth_buffer.stencil_read_base = 0;

    Vulkan::PipelineRenderingFormats formats{};
    formats.num_color_attachments = 1;
    formats.color_formats[0] = vk::Format::eR8G8B8A8Unorm;
    formats.color_samples[0] = vk::SampleCountFlagBits::e1;
    formats.rasterization_samples = vk::SampleCountFlagBits::e1;
    formats.depth_format = vk::Format::eD32Sfloat;

    Check(!GVK::RegsBindDepthAttachment(regs),
          "disabling depth and stencil leaves the attachment unbound");
    Check(GVK::SafeDepthInheritanceEnabled() && !GVK::DepthMaskEnabled(),
          "safe depth inheritance keeps depth masking off by default");
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.depth_format == vk::Format::eD32Sfloat,
          "default safe depth inheritance preserves the pipeline key depth format");

    GVK::SetDepthMaskOverrideForTest(1);
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.depth_format == vk::Format::eUndefined,
          "an inactive depth format is masked out of the inheritance when enabled");
    Check(formats.num_color_attachments == 1 &&
              formats.color_formats[0] == vk::Format::eR8G8B8A8Unorm,
          "the colour attachments stay");

    formats.depth_format = vk::Format::eD32Sfloat;
    formats.stencil_format = vk::Format::eD32SfloatS8Uint;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.stencil_read_base = 0x2000;
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.depth_format == vk::Format::eUndefined &&
              formats.stencil_format == vk::Format::eUndefined,
          "an inactive depth/stencil pair is masked together");

    formats.depth_format = vk::Format::eD32Sfloat;
    formats.stencil_format = vk::Format::eD32SfloatS8Uint;
    regs.depth_control.depth_enable = 1;
    Check(GVK::RegsBindDepthAttachment(regs), "a tested depth buffer is bound");
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.depth_format == vk::Format::eD32Sfloat,
          "depth testing keeps the depth format");
    regs.depth_control.depth_enable = 0;
    regs.depth_control.stencil_enable = 1;
    Check(GVK::RegsBindDepthAttachment(regs), "a tested stencil buffer is bound");
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.stencil_format == vk::Format::eD32SfloatS8Uint,
          "stencil testing keeps the stencil format");
    regs.depth_control.stencil_enable = 0;
    regs.depth_control.depth_bounds_enable = 1;
    GVK::MaskGameVkDepthFormats(regs, formats);
    Check(formats.depth_format == vk::Format::eD32Sfloat &&
              formats.stencil_format == vk::Format::eD32SfloatS8Uint,
          "depth bounds testing keeps both formats");
    GVK::SetDepthMaskOverrideForTest(-1);
}

void TestDepthOnlyFmtAllowAllMasked() {
    Gcn::Regs regs;
    regs.SetDefaults();
    regs.depth_control.depth_enable = 0;
    regs.depth_control.stencil_enable = 0;
    regs.depth_control.depth_bounds_enable = 0;
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    regs.depth_buffer.z_read_base = 0x1000;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.stencil_read_base = 0x2000;

    Vulkan::PipelineRenderingFormats formats{};
    formats.num_color_attachments = 0;
    formats.rasterization_samples = vk::SampleCountFlagBits::e1;
    formats.depth_format = vk::Format::eD32SfloatS8Uint;
    formats.stencil_format = vk::Format::eD32SfloatS8Uint;

    const vk::SampleCountFlagBits pre_mask_samples = formats.rasterization_samples;
    GVK::SetDepthMaskOverrideForTest(1);
    GVK::MaskGameVkDepthFormats(regs, formats);
    GVK::SetDepthMaskOverrideForTest(-1);
    Check(formats.depth_format == vk::Format::eUndefined &&
              formats.stencil_format == vk::Format::eUndefined,
          "zero-color inactive depth/stencil is masked to undefined");
    Check(GVK::DepthOnlyFmtEnabled() == GVK::Enabled(),
          "BB_GAME_VK_DIRECT_DEPTH_ONLY_FMT defaults to on with BB_GAME_VK_DIRECT");
    Check(!GVK::AllowAllMaskedDepthFormats(pre_mask_samples, formats, false),
          "all_masked is rejected when DEPTH_ONLY_FMT is off");
    Check(GVK::AllowAllMaskedDepthFormats(pre_mask_samples, formats, true),
          "all_masked 1x pass is allowed when DEPTH_ONLY_FMT is on");
    Check(!GVK::AllowAllMaskedDepthFormats(vk::SampleCountFlagBits::e4, formats, true),
          "all_masked MSAA pass stays rejected even when DEPTH_ONLY_FMT is on");

    Vulkan::PipelineRenderingFormats active_depth = formats;
    active_depth.depth_format = vk::Format::eD32Sfloat;
    Check(!GVK::AllowAllMaskedDepthFormats(vk::SampleCountFlagBits::e1, active_depth, true),
          "non-masked depth format is not classified as all_masked");
}

void TestPrepArenaWithoutDevice() {
    GVK::PrepArenaShutdown(); // idempotent; the arena is uninitialized either way
    Check(!GVK::PrepArenaAvailable(), "the prep arena is unavailable without an Instance");
    u32 first = 0xDEADBEEF;
    Check(!GVK::ReserveChunk(8, first), "ReserveChunk refuses without the arena");
    Check(first == 0xDEADBEEF, "a refused reservation leaves the caller's slot alone");
    GVK::DiscardChunk(0, 8);
    GVK::FlushInputs(0, 8);
    GVK::TrackSubmittedRange(0, 8, 1);
    GVK::RetireUpTo(1);
    Check(GVK::RowsBaseBda() == 0, "no rows base without the arena");
    GVK::PrepArenaShutdown();
}

/// The chunk pool must hand out fixed chunks without a FIFO head-of-line block: a pinned chunk
/// (never taken, never discarded) only loses its own kPrepChunkSlots slots, and a
/// half-discarded chunk must stay live until its remaining slots are given back.
void TestPrepChunkPool() {
    GVK::PrepChunkPool pool;
    Check(!pool.Initialized(), "a fresh chunk pool is uninitialized");
    u32 first = ~0u;
    Check(!pool.Reserve(GVK::kPrepChunkSlots, first), "an uninitialized pool refuses");
    pool.Initialize();
    Check(pool.Initialized(), "the chunk pool initializes");

    Check(pool.Reserve(GVK::kPrepChunkSlots, first) && first == 0,
          "the first reservation names chunk 0");
    std::vector<u32> firsts;
    firsts.reserve(GVK::kPrepNumChunks - 1);
    for (u32 i = 1; i < GVK::kPrepNumChunks; ++i) {
        u32 slot = ~0u;
        const bool ok = pool.Reserve(GVK::kPrepChunkSlots, slot);
        Check(ok && slot == i * GVK::kPrepChunkSlots, "every other chunk is free");
        firsts.push_back(slot);
    }
    for (const u32 slot : firsts) {
        pool.TrackSubmitted(slot, GVK::kPrepChunkSlots, 1);
    }
    pool.RetireUpTo(1);

    // Chunk 0 stays at kRecordingTick forever: reservations must walk past it, not wait for it.
    for (u32 cycle = 0; cycle < 3; ++cycle) {
        const u64 tick = 2 + cycle;
        std::vector<u32> again;
        again.reserve(GVK::kPrepNumChunks - 1);
        bool disjoint = true;
        for (u32 i = 0; i < GVK::kPrepNumChunks - 1; ++i) {
            u32 slot = ~0u;
            const bool ok = pool.Reserve(GVK::kPrepChunkSlots, slot);
            Check(ok, "a pinned chunk does not block later reservations");
            disjoint = disjoint && ok && slot >= GVK::kPrepChunkSlots;
            again.push_back(slot);
        }
        Check(disjoint, "no reservation reuses the pinned chunk's slots");
        for (const u32 slot : again) {
            pool.TrackSubmitted(slot, GVK::kPrepChunkSlots, tick);
        }
        pool.RetireUpTo(tick);
    }

    // A span's unused tail is discarded while its draws' slots stay live: the chunk must remain
    // pinned until the live part is given back too.
    GVK::PrepChunkPool tail;
    tail.Initialize();
    u32 tail_first = ~0u;
    Check(tail.Reserve(GVK::kPrepChunkSlots, tail_first) && tail_first == 0,
          "the tail test reserves chunk 0");
    tail.Discard(tail_first + 10, GVK::kPrepChunkSlots - 10);
    for (u32 i = 1; i < GVK::kPrepNumChunks; ++i) {
        u32 slot = ~0u;
        Check(tail.Reserve(GVK::kPrepChunkSlots, slot), "the other chunks are reserved");
    }
    u32 next = ~0u;
    Check(!tail.Reserve(GVK::kPrepChunkSlots, next),
          "a half-live chunk stays pinned after its tail is discarded");
    tail.Discard(tail_first, 10);
    Check(tail.Reserve(GVK::kPrepChunkSlots, next) && next == tail_first,
          "clearing the live part frees the chunk");

    // Exhaustion and recovery: discarding frees exactly one chunk, and a submitted chunk is
    // reusable once its predicate says the tick finished.
    GVK::PrepChunkPool exhaust;
    exhaust.Initialize();
    std::vector<u32> all;
    all.reserve(GVK::kPrepNumChunks);
    for (u32 i = 0; i < GVK::kPrepNumChunks; ++i) {
        u32 slot = ~0u;
        const bool ok = exhaust.Reserve(GVK::kPrepChunkSlots, slot);
        Check(ok && slot == i * GVK::kPrepChunkSlots, "chunks are handed out in order");
        all.push_back(slot);
    }
    u32 refused = ~0u;
    Check(!exhaust.Reserve(GVK::kPrepChunkSlots, refused),
          "a fully live pool refuses another reservation");
    exhaust.Discard(all[7], GVK::kPrepChunkSlots);
    u32 reused = ~0u;
    Check(exhaust.Reserve(GVK::kPrepChunkSlots, reused) && reused == all[7],
          "a discarded chunk is reclaimed");
    exhaust.TrackSubmitted(reused, GVK::kPrepChunkSlots, 42);
    Check(!exhaust.Reserve(GVK::kPrepChunkSlots, reused), "the submitted chunk is in flight");
    exhaust.RetireIf([](u64 tick) { return tick == 42; });
    Check(exhaust.Reserve(GVK::kPrepChunkSlots, reused) && reused == all[7],
          "a retired chunk is reusable");
    exhaust.Reset();
    Check(!exhaust.Initialized() && !exhaust.Reserve(GVK::kPrepChunkSlots, reused),
          "Reset releases the pool");
}

void TestRecorderHooksWithoutDevice() {
    Check(!GVK::Enabled(), "BB_GAME_VK_DIRECT is off in the test environment");
    GVK::RecorderShutdown(); // not initialized: a no-op
    GVK::Report();

    const u32 packet[2] = {0, 0};
    GVK::ObserveDcbDraw(0x1000, 0x10, 0x2000, 0x3000, 0x2000, 0);
    GVK::ObserveImportedDraw(packet, 0, 0, 0, 0);
    GVK::ObserveRunAnchor(packet);
    GVK::CloseDcbSpan(0x1000);
    GVK::CloseAddrSpan(packet);
    GVK::OnSubmitGfx(0x2000, 4);

    GVK::RecordedSpan span{};
    Check(!GVK::TryTakeSpan(0x1234, nullptr, 0x100, span), "an empty directory takes no span");
    span.slot_chunks.push_back(GVK::SlotChunk{1, 1});
    GVK::ReleaseUnusedSpan(span);
    Check(span.slot_chunks.empty() && span.owner == nullptr,
          "ReleaseUnusedSpan clears an unowned span");
    GVK::ReleaseUnusedSpan(span); // idempotent
}

void TestRangeSkipSubmitList() {
    GVK::SubmitSpanList list;
    GVK::SubmitSpanEntry entry{};
    entry.start_off = 4;
    entry.dwords = 3;
    entry.first_word = 0xC0032D00u;
    entry.last_word = 0x12345678u;
    entry.span.draws = 2;
    list.entries.push_back(std::move(entry));

    const u32 packets[3] = {0xC0032D00u, 0xDEADBEEFu, 0x12345678u};
    u32 next = 0;
    GVK::RecordedSpan out{};
    Check(!GVK::TryTakeSubmitSpan(list, next, 2, packets, 3, out),
          "range-skip list matches only the recorded dword offset");
    Check(!GVK::TryTakeSubmitSpan(list, next, 4, packets, 2, out),
          "range-skip list refuses a span longer than the packets left");
    Check(GVK::TryTakeSubmitSpan(list, next, 4, packets, 3, out),
          "range-skip list takes the span at its offset");
    Check(out.draws == 2 && next == 1, "range-skip list moves the span and advances the cursor");
    Check(!GVK::TryTakeSubmitSpan(list, next, 4, packets, 3, out),
          "a taken range-skip span is not taken twice");

    GVK::SubmitSpanList bad;
    GVK::SubmitSpanEntry bad_entry{};
    bad_entry.start_off = 0;
    bad_entry.dwords = 2;
    bad_entry.first_word = 0xAAAAAAAAu;
    bad_entry.last_word = 0xBBBBBBBBu;
    bad.entries.push_back(std::move(bad_entry));
    u32 bad_next = 0;
    Check(!GVK::TryTakeSubmitSpan(bad, bad_next, 0, packets, 3, out),
          "range-skip list rejects a rewritten ring buffer by its first/last word");
}

/// The affine packet digest: splitting a run at any point of any length is bit-identical, a
/// trailing zero dword still changes it, and a high-bit flip is visible.
void TestHashPacketDwordsAssociativity() {
    std::array<u32, 37> words{};
    u64 seed = 0x1234'5678'9ABC'DEF0ull;
    for (u32& word : words) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        word = u32(seed >> 32);
    }
    const std::array<u32, 7> splits{1, 2, 3, 4, 5, 7, 16};
    for (u32 n = 1; n <= words.size(); ++n) {
        const u64 whole = GVK::HashPacketDwords(words.data(), n);
        u64 word_by_word = GVK::kPacketHashInit;
        for (u32 i = 0; i < n; ++i) {
            word_by_word = GVK::HashPacketDwordsStep(word_by_word, words.data() + i, 1);
        }
        Check(word_by_word == whole, "a word-by-word step equals the whole run");
        for (const u32 split : splits) {
            if (split == 0 || split >= n) {
                continue;
            }
            u64 incremental =
                GVK::HashPacketDwordsStep(GVK::kPacketHashInit, words.data(), split);
            incremental =
                GVK::HashPacketDwordsStep(incremental, words.data() + split, n - split);
            Check(incremental == whole, "any split of the run hashes the same");
        }
    }
    Check(GVK::HashPacketDwordsStep(GVK::kPacketHashInit, nullptr, 0) ==
              GVK::kPacketHashInit,
          "stepping no dwords keeps the state");

    std::array<u32, 6> tail{};
    for (u32 i = 0; i < 5; ++i) {
        tail[i] = words[i];
    }
    tail[5] = 0;
    Check(GVK::HashPacketDwords(tail.data(), 6) != GVK::HashPacketDwords(tail.data(), 5),
          "a trailing zero dword changes the digest");
    tail[5] = words[5];
    Check(GVK::HashPacketDwords(tail.data(), 6) != GVK::HashPacketDwords(tail.data(), 5),
          "a trailing non-zero dword changes the digest");
    std::array<u32, 5> flipped = {};
    for (u32 i = 0; i < 5; ++i) {
        flipped[i] = words[i];
    }
    const u64 baseline = GVK::HashPacketDwords(flipped.data(), 5);
    flipped[2] ^= 0x8000'0000u;
    Check(GVK::HashPacketDwords(flipped.data(), 5) != baseline,
          "a high-bit flip changes the digest");
}

/// The smart pass-range filter: a CB_TARGET_MASK write that keeps every target enabled (only the
/// channel masks move through the dynamic write mask) and a DB_RENDER_CONTROL write that keeps
/// bits 0..3 do not split a span; switching a target on/off and the clear controls still do, and
/// the break buckets count exactly the breaks.
void TestBreaksSpanSmartPassFiltering() {
    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    stream.shadow.reg_array[0xA08E] = 0x0000'000Fu; // target 0 enabled (nibble 0 = F)
    stream.shadow.reg_array[0xA000] = 0x0000'000Fu; // depth and stencil clears
    stream.MarkKnown(0xA08E, 1);
    stream.MarkKnown(0xA000, 1);
    const auto breaks = [&](u32 index, u32 value, bool allow_dynamic_write_mask) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, body, 2,
                                        allow_dynamic_write_mask);
    };
    const auto bucket = [&](u32 index, u32 value, bool allow_dynamic_write_mask) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanPassRangeBucket(stream, BbCp::Op::SetContextReg, body, 2,
                                              allow_dynamic_write_mask);
    };

    // Same enabled target, other channel bits: only the dynamic colour write mask changes.
    Check(!breaks(0x008E, 0x0000'0003u, true),
          "a target-mask channel change keeps the span with the dynamic write mask");
    Check(breaks(0x008E, 0x0000'0003u, false),
          "without the dynamic write mask a target-mask change breaks the span");
    Check(bucket(0x008E, 0x0000'0003u, true) == -1,
          "the kept target-mask change names no bucket");

    // Switching target 0 off or target 1 on is a target-binding change.
    Check(breaks(0x008E, 0x0000'0000u, true),
          "disabling a colour target breaks the span");
    Check(bucket(0x008E, 0x0000'0000u, true) == 3,
          "a disabled colour target names the cb_tmask bucket");
    Check(breaks(0x008E, 0x0000'00F0u, true),
          "enabling another colour target breaks the span");
    Check(bucket(0x008E, 0x0000'00F0u, true) == 3,
          "an enabled colour target names the cb_tmask bucket");

    // DB_RENDER_CONTROL: bits 0..3 matter, the rest does not.
    Check(!breaks(0x0000, 0xFFFF'FFFFu, false),
          "a render-control write keeping the clear/copy bits keeps the span");
    Check(bucket(0x0000, 0xFFFF'FFFFu, false) == -1,
          "the kept render-control write names no bucket");
    Check(breaks(0x0000, 0xFFFF'FFFEu, false),
          "toggling depth_clear_enable breaks the span");
    Check(bucket(0x0000, 0xFFFF'FFFEu, false) == 0,
          "toggling depth_clear_enable names the db_ctl bucket");
    Check(breaks(0x0000, 0xFFFF'FFFDu, false),
          "toggling stencil_clear_enable breaks the span");

    // An unknown render-control word cannot be compared: the write still breaks.
    GVK::DcbStream unknown;
    unknown.shadow.SetDefaults();
    unknown.shadow.reg_array[0xA000] = 0x0000'000Fu;
    const u32 unchanged[2] = {0x0000, 0x0000'000Fu};
    Check(GVK::BreaksSpanForStream(unknown, BbCp::Op::SetContextReg, unchanged, 2),
          "an unknown render-control word breaks the span");
}

/// BB_PASS_DB_CTL_FILTER: a falling DB_RENDER_CONTROL clear bit and any CB_SHADER_MASK change
/// stay inside a span; a rising clear or a changed copy/resummarize/decompress bit still breaks.
void TestBreaksSpanDbCtlFilter() {
    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    stream.shadow.reg_array[0xA000] = 0x0000'0003; // depth + stencil clear
    stream.shadow.reg_array[0xA08F] = 0x0000'00FF;
    stream.MarkKnown(0xA000, 1);
    stream.MarkKnown(0xA08F, 1);
    const auto breaks = [&](u32 index, u32 value, bool db_ctl) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, body, 2, false, db_ctl);
    };

    Check(breaks(0x008F, 0x0000'000F, false),
          "without the filter a shader mask change breaks the span");
    Check(!breaks(0x008F, 0x0000'000F, true),
          "a shader mask change keeps the span with the filter");
    // A two-word packet: the unchanged CB_TARGET_MASK and the tolerated CB_SHADER_MASK change.
    stream.shadow.reg_array[0xA08E] = 0x0000'000F;
    stream.MarkKnown(0xA08E, 1);
    const u32 multi[3] = {0x008E, 0x0000'000F, 0x0000'000F};
    Check(!GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, multi, 3, false, true),
          "a packet whose only change is the shader mask keeps the span");
    Check(GVK::BreaksSpanForStream(stream, BbCp::Op::SetContextReg, multi, 3, false, false),
          "the same packet without the filter breaks the span");

    Check(breaks(0x0000, 0x0000'0001, false),
          "without the filter a falling clear bit breaks the span");
    Check(!breaks(0x0000, 0x0000'0001, true),
          "dropping stencil_clear after the pass began keeps the span");
    Check(!breaks(0x0000, 0x0000'0002, true), "dropping depth_clear keeps the span");
    Check(!breaks(0x0000, 0x0000'0000, true), "dropping both clear bits keeps the span");
    Check(!breaks(0x0000, 0x0000'0023, true),
          "a compress-disable bit change keeps the span (the default filter ignores it too)");
    Check(!breaks(0x0000, 0x0000'0083, true), "a copy-centroid bit change keeps the span");

    stream.shadow.reg_array[0xA000] = 0x0000'0000;
    Check(breaks(0x0000, 0x0000'0001, true), "a rising depth_clear bit breaks the span");
    stream.shadow.reg_array[0xA000] = 0x0000'0002;
    Check(breaks(0x0000, 0x0000'0001, true),
          "a stencil_clear that rises while depth_clear falls is a new clear and breaks");
    stream.shadow.reg_array[0xA000] = 0x0000'0004; // depth_copy
    Check(breaks(0x0000, 0x0000'0008, true), "a copy-bit change breaks the span");
    stream.shadow.reg_array[0xA000] = 0x0000'0000;
    Check(breaks(0x0000, 0x0000'0010, true), "a resummarize change breaks the span");
    Check(breaks(0x0000, 0x0000'0200, true), "a decompress change breaks the span");

    const auto bucket = [&](u32 index, u32 value, bool db_ctl) {
        const u32 body[2] = {index, value};
        return GVK::BreaksSpanPassRangeBucket(stream, BbCp::Op::SetContextReg, body, 2, false,
                                              db_ctl);
    };
    Check(bucket(0x008F, 0x0000'000F, true) == -1,
          "a kept shader mask change names no break bucket");
    stream.shadow.reg_array[0xA000] = 0x0000'0003;
    Check(bucket(0x0000, 0x0000'0001, true) == -1,
          "a falling clear bit names no break bucket");
}

/// The open pass's stored state loses only its clear flags and clear values: has_depth and
/// has_stencil share their bytes with is_clear and must survive, as do views, layouts, extents.
void TestNormalizeOpenRenderState() {
    Vulkan::RenderState state{};
    state.num_color_attachments = 3;
    state.num_layers = 2;
    state.width = 640;
    state.height = 360;
    for (u32 i = 0; i < state.color_attachments.size(); ++i) {
        auto& color = state.color_attachments[i];
        color.image_view = vk::ImageView(reinterpret_cast<VkImageView>(uintptr_t(0x1000 + i)));
        color.image_layout = vk::ImageLayout::eColorAttachmentOptimal;
        color.clear_value = {1, 2, 3, 4};
        color.is_clear = i < 3 ? 1u : 0u;
    }
    auto& ds = state.depth_stencil_attachment;
    ds.image_view = vk::ImageView(reinterpret_cast<VkImageView>(uintptr_t(0x2000)));
    ds.image_layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    ds.clear_value = {0x3F80'0000u, 0x7u, 0x11u, 0x22u};
    ds.has_depth = 1;
    ds.depth_clear = 1;
    ds.has_stencil = 1;
    ds.stencil_clear = 1;
    const Vulkan::RenderState before = state;

    Vulkan::NormalizeOpenRenderState(state);
    for (u32 i = 0; i < state.color_attachments.size(); ++i) {
        const auto& color = state.color_attachments[i];
        Check(color.is_clear == 0 && color.clear_value == std::array<u32, 4>{},
              "a colour attachment keeps only its view and layout");
        Check(color.image_view == before.color_attachments[i].image_view &&
                  color.image_layout == before.color_attachments[i].image_layout,
              "normalizing keeps the colour view and layout");
    }
    Check(ds.depth_clear == 0 && ds.stencil_clear == 0 &&
              ds.clear_value == std::array<u32, 4>{},
          "the depth/stencil clear flags and values are cleared");
    Check(ds.has_depth == 1 && ds.has_stencil == 1,
          "has_depth and has_stencil share bytes with is_clear and must survive");
    Check(ds.image_view == before.depth_stencil_attachment.image_view &&
              ds.image_layout == before.depth_stencil_attachment.image_layout,
          "normalizing keeps the depth view and layout");
    Check(state.num_color_attachments == 3 && state.num_layers == 2 && state.width == 640 &&
              state.height == 360,
          "normalizing keeps the attachment count and extents");
}

/// BB_SCHED_CLEAR_NORM: the game keeps the clear bits in DB_RENDER_CONTROL across a pass's
/// draws. BeginRendering stores the open state with the clears consumed, so the next draw's
/// still-clearing state must match it (the pass stays open and its depth/stencil are not cleared
/// again) and only a difference outside the consumed clears may break the pass.
void TestOpenPassClearNormMatchesLaterDraw() {
    Check(Vulkan::Scheduler::ClearNormEnabled(),
          "clear normalization is enabled in the test environment");
    Vulkan::RenderState state{};
    state.num_color_attachments = 2;
    state.num_layers = 1;
    state.width = 1920;
    state.height = 1080;
    for (u32 i = 0; i < 2; ++i) {
        auto& color = state.color_attachments[i];
        color.image_view = vk::ImageView(reinterpret_cast<VkImageView>(uintptr_t(0x5000 + i)));
        color.image_layout = vk::ImageLayout::eColorAttachmentOptimal;
        color.is_clear = 1;
        color.clear_value = {0x3F80'0000u + i, 0, 0, 0};
    }
    auto& ds = state.depth_stencil_attachment;
    ds.image_view = vk::ImageView(reinterpret_cast<VkImageView>(uintptr_t(0x6000)));
    ds.image_layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    ds.has_depth = 1;
    ds.depth_clear = 1;
    ds.has_stencil = 1;
    ds.stencil_clear = 1;
    ds.clear_value = {0x3F80'0000u, 0};

    // What Scheduler::BeginRendering stores for the instance it just began.
    const Vulkan::RenderState open = Vulkan::Scheduler::OpenState(state);
    Check(open.depth_stencil_attachment.depth_clear == 0 &&
              open.depth_stencil_attachment.stencil_clear == 0 &&
              open.depth_stencil_attachment.has_depth == 1 && open.color_attachments[1].is_clear == 0 &&
              open.color_attachments[1].image_view == state.color_attachments[1].image_view,
          "the open state keeps the attachments but not the consumed clears");

    // The second draw of the pass: the registers still ask for the same clears; clear values no
    // attachment reads any more must not matter either.
    Vulkan::RenderState second = state;
    second.color_attachments[1].clear_value[2] = 0xDEAD'BEEFu;
    Check(Vulkan::Scheduler::SameOpenState(open, second),
          "a second draw with the same clear bits joins the open pass (no break, no re-clear)");

    // The clears alone never name a different pass (one draw's state has them, another's not).
    Vulkan::RenderState cleared_once = state;
    cleared_once.color_attachments[0].is_clear = 0;
    cleared_once.depth_stencil_attachment.depth_clear = 0;
    Check(Vulkan::Scheduler::SameOpenState(open, cleared_once),
          "a state without the clear bits still names the same open pass");

    // A real difference (another view) does break the pass.
    Vulkan::RenderState other = second;
    other.depth_stencil_attachment.image_view =
        vk::ImageView(reinterpret_cast<VkImageView>(uintptr_t(0x7000)));
    Check(!Vulkan::Scheduler::SameOpenState(open, other),
          "another attachment still breaks the pass");
}

/// The prep ring's active retirement list: a chunk parked on a submission or pre-dispatch tick
/// stays pinned until RetireUpTo/RetireIf covers it, then is reusable; no full-ring scan is
/// needed and the list does not grow across cycles.
void TestPrepChunkPoolActiveRetire() {
    GVK::PrepChunkPool pool;
    pool.Initialize();
    constexpr u32 slots = 4;
    constexpr u32 chunk_slots = GVK::kPrepChunkSlots;
    const auto chunk_of = [](u32 slot) { return slot / chunk_slots; };
    u32 first = ~0u;
    Check(pool.Reserve(slots, first), "the active-retire test reserves a chunk");
    u32 c = chunk_of(first);

    // A pre-dispatched chunk discarded with no tick yet (never submitted) frees immediately.
    pool.Discard(first, slots);
    Check(pool.chunks[c].tick.load() == 0,
          "a never-dispatched discarded chunk frees immediately");

    // A pre-dispatched wave parks the chunk on its dispatch tick: it is not handed out again
    // until that tick completes, and the probe walks past it.
    pool.cursor.store(c);
    Check(pool.Reserve(slots, first) && chunk_of(first) == c,
          "the freed chunk is reserved again");
    {
        std::scoped_lock lk{pool.LockFor(c)};
        pool.chunks[c].dispatched_tick.store(42, std::memory_order_release);
    }
    pool.Discard(first, slots);
    Check(pool.chunks[c].tick.load() == 42,
          "a discarded pre-dispatched chunk waits for its dispatch tick");
    pool.cursor.store(c);
    u32 other = ~0u;
    Check(pool.Reserve(slots, other) && chunk_of(other) != c,
          "a parked chunk is not handed out");
    pool.Discard(other, slots);

    pool.RetireUpTo(41);
    Check(pool.chunks[c].tick.load() == 42, "retiring below the tick keeps the chunk");
    pool.RetireUpTo(42);
    Check(pool.chunks[c].tick.load() == 0, "the completed pre-dispatch frees the chunk");

    // TrackSubmitted parks on max(submission, dispatch); RetireIf frees it.
    for (u64 tick = 100; tick < 103; ++tick) {
        pool.cursor.store(c);
        Check(pool.Reserve(slots, first) && chunk_of(first) == c,
              "the chunk is reused across cycles");
        {
            std::scoped_lock lk{pool.LockFor(c)};
            pool.chunks[c].dispatched_tick.store(tick + 1, std::memory_order_release);
        }
        pool.TrackSubmitted(first, slots, tick);
        Check(pool.chunks[c].tick.load() == tick + 1,
              "the later of submission and pre-dispatch is the wait tick");
        pool.RetireIf([tick](u64 free_tick) { return free_tick <= tick; });
        Check(pool.chunks[c].tick.load() == tick + 1,
              "a predicate below the wait tick keeps the chunk");
        pool.RetireIf([tick](u64 free_tick) { return free_tick <= tick + 1; });
        Check(pool.chunks[c].tick.load() == 0, "the predicate frees the chunk");
        std::scoped_lock lk{pool.retire_mutex};
        Check(pool.retire_list.empty(), "the retirement list is empty after every retire");
    }

    // An unready chunk keeps its entry on the active list, and the frontier then frees it.
    pool.cursor.store(c);
    Check(pool.Reserve(slots, first) && chunk_of(first) == c, "a final cycle reserves the chunk");
    pool.TrackSubmitted(first, slots, 500);
    pool.RetireIf([](u64 tick) { return tick < 100; });
    {
        std::scoped_lock lk{pool.retire_mutex};
        Check(pool.retire_list.size() == 1, "an unready entry stays on the retirement list");
    }
    pool.RetireUpTo(500);
    Check(pool.chunks[c].tick.load() == 0, "the frontier frees the last parked chunk");
    {
        std::scoped_lock lk{pool.retire_mutex};
        Check(pool.retire_list.empty(), "the last entry leaves the retirement list");
    }
    pool.Reset();
}

Gcn::Buffer MakeVertexSharp(u64 base, u32 stride, u32 num_records, Gcn::DataFormat dfmt,
                            Gcn::NumberFormat nfmt) {
    Gcn::Buffer sharp{};
    sharp.base_address = base;
    sharp.stride = stride;
    sharp.num_records = num_records;
    sharp.data_format = u32(dfmt);
    sharp.num_format = u32(nfmt);
    return sharp;
}

void TestBuildHwVertexInput() {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    const std::array<GVK::WitnessAttribute, 4> attrs{{
        {.semantic = 0, .instance_data = u8(InstanceIdType::None)},
        {.semantic = 1, .instance_data = u8(InstanceIdType::OverStepRate0)},
        {.semantic = 2, .instance_data = u8(InstanceIdType::OverStepRate1)},
        {.semantic = 3, .instance_data = u8(InstanceIdType::Plain)},
    }};
    const std::array<Gcn::Buffer, 4> sharps{{
        MakeVertexSharp(0x100000, 32, 100, Gcn::DataFormat::Format32_32_32,
                        Gcn::NumberFormat::Float),
        MakeVertexSharp(0x200000, 16, 10, Gcn::DataFormat::Format8_8_8_8,
                        Gcn::NumberFormat::Unorm),
        MakeVertexSharp(0, 64, 0, Gcn::DataFormat::Format16_16_16_16, Gcn::NumberFormat::Snorm),
        MakeVertexSharp(0x300000, 0, 128, Gcn::DataFormat::Format32_32, Gcn::NumberFormat::Uint),
    }};
    GVK::HwVertexInputDesc out{};
    Check(GVK::BuildHwVertexInput(attrs, sharps, 4, 8, 2048, out),
          "BuildHwVertexInput accepts valid vertex/instance/null attributes");
    Check(out.count == 4, "BuildHwVertexInput outputs 4 attributes");
    Check(out.attrs[0].location == 0 && out.attrs[0].binding == 0 &&
              out.attrs[0].format == vk::Format::eR32G32B32Sfloat && out.attrs[0].offset == 0,
          "attr 0 format/location/binding");
    Check(out.bindings[0].binding == 0 && out.bindings[0].stride == 32 &&
              out.bindings[0].inputRate == vk::VertexInputRate::eVertex &&
              out.bindings[0].divisor == 1,
          "binding 0 vertex rate");
    Check(out.vas[0] == 0x100000 && out.sizes[0] == 3200, "binding 0 VA and size");

    Check(out.attrs[1].format == vk::Format::eR8G8B8A8Unorm, "attr 1 R8G8B8A8Unorm");
    Check(out.bindings[1].inputRate == vk::VertexInputRate::eInstance &&
              out.bindings[1].divisor == 4,
          "binding 1 OverStepRate0 divisor");
    Check(out.vas[1] == 0x200000 && out.sizes[1] == 160, "binding 1 VA and size");

    Check(out.attrs[2].format == vk::Format::eR16G16B16A16Snorm, "attr 2 R16G16B16A16Snorm");
    Check(out.bindings[2].inputRate == vk::VertexInputRate::eInstance &&
              out.bindings[2].divisor == 8,
          "binding 2 OverStepRate1 divisor");
    Check(out.vas[2] == 0 && out.sizes[2] == 0, "binding 2 null buffer VA/size zero");

    Check(out.attrs[3].format == vk::Format::eR32G32Uint, "attr 3 R32G32Uint");
    Check(out.bindings[3].stride == 0 &&
              out.bindings[3].inputRate == vk::VertexInputRate::eInstance &&
              out.bindings[3].divisor == 1,
          "binding 3 Plain instance rate with zero stride");
    Check(out.vas[3] == 0x300000 && out.sizes[3] == 128,
          "binding 3 zero-stride size equals num_records");

    // Rejects: unsupported format (FormatInvalid), stride > max, zero divisor, >256 MiB, wrap.
    {
        auto bad_sharps = sharps;
        bad_sharps[0].data_format = u32(Gcn::DataFormat::FormatInvalid);
        Check(!GVK::BuildHwVertexInput(attrs, bad_sharps, 4, 8, 2048, out),
              "BuildHwVertexInput rejects FormatInvalid");
    }
    {
        auto bad_sharps = sharps;
        bad_sharps[0].stride = 2049;
        Check(!GVK::BuildHwVertexInput(attrs, bad_sharps, 4, 8, 2048, out),
              "BuildHwVertexInput rejects stride > max_vertex_stride");
    }
    {
        Check(!GVK::BuildHwVertexInput(attrs, sharps, 0, 8, 2048, out),
              "BuildHwVertexInput rejects zero instance divisor");
    }
    {
        auto bad_sharps = sharps;
        bad_sharps[0].stride = 1024;
        bad_sharps[0].num_records = 300000; // > 256 MiB
        Check(!GVK::BuildHwVertexInput(attrs, bad_sharps, 4, 8, 2048, out),
              "BuildHwVertexInput rejects buffer > 256 MiB");
    }
    {
        auto bad_attrs = attrs;
        bad_attrs[0].semantic = 5;
        Check(!GVK::BuildHwVertexInput(bad_attrs, sharps, 4, 8, 2048, out),
              "BuildHwVertexInput rejects non-sequential semantic");
    }
}

void TestHwVbCacheAndInPlaceRanges() {
    GVK::HwVbCache cache{};
    const auto fake_buf = [](u64 id) {
        return vk::Buffer(reinterpret_cast<VkBuffer>(static_cast<std::uintptr_t>(id)));
    };
    vk::Buffer out_buf{};
    u64 out_off = 0;

    Check(!cache.Lookup(0x100000, 4096, 1, out_buf, out_off), "empty HwVbCache misses");
    Check(!cache.Lookup(0, 4096, 1, out_buf, out_off), "zero va misses");
    Check(!cache.Lookup(0x100000, 0, 1, out_buf, out_off), "zero size misses");

    const vk::Buffer b1 = fake_buf(0x1111);
    const vk::Buffer b2 = fake_buf(0x2222);
    cache.Insert(0x100000, 4096, 1, b1, 0x200);
    Check(cache.Lookup(0x100000, 4096, 1, out_buf, out_off) && out_buf == b1 && out_off == 0x200,
          "HwVbCache hits matching (va, size, source_version)");
    Check(!cache.Lookup(0x100000, 4096, 2, out_buf, out_off),
          "HwVbCache misses on bumped source_version");
    Check(!cache.Lookup(0x100000, 8192, 1, out_buf, out_off),
          "HwVbCache misses on different size");

    // Updating the same (va, size) under a newer source_version replaces the stale slot.
    cache.Insert(0x100000, 4096, 2, b2, 0x400);
    Check(cache.Lookup(0x100000, 4096, 2, out_buf, out_off) && out_buf == b2 && out_off == 0x400,
          "HwVbCache hits updated source_version");
    Check(!cache.Lookup(0x100000, 4096, 1, out_buf, out_off),
          "old source_version no longer hits after replacement");

    // 2-way set eviction: pick three keys landing in the same set.
    const u32 target_set = GVK::HwVbCache::SetIndex(0x200000, 1024);
    std::array<u64, 3> same_set_vas{};
    u32 found = 0;
    for (u64 va = 0x200000; found < 3; va += 0x1000) {
        if (GVK::HwVbCache::SetIndex(va, 1024) == target_set) {
            same_set_vas[found++] = va;
        }
    }
    cache.Insert(same_set_vas[0], 1024, 5, fake_buf(1), 0x10);
    cache.Insert(same_set_vas[1], 1024, 5, fake_buf(2), 0x20);
    Check(cache.Lookup(same_set_vas[0], 1024, 5, out_buf, out_off) && out_off == 0x10,
          "2-way set holds way 0");
    Check(cache.Lookup(same_set_vas[1], 1024, 5, out_buf, out_off) && out_off == 0x20,
          "2-way set holds way 1");
    cache.Insert(same_set_vas[2], 1024, 5, fake_buf(3), 0x30);
    Check(cache.Lookup(same_set_vas[2], 1024, 5, out_buf, out_off) && out_off == 0x30,
          "3rd key in same set is cached");
    const bool hit0 = cache.Lookup(same_set_vas[0], 1024, 5, out_buf, out_off);
    const bool hit1 = cache.Lookup(same_set_vas[1], 1024, 5, out_buf, out_off);
    Check(hit0 != hit1, "3rd key in 2-way set evicts exactly one prior way");

    // RecordedSpan::in_place_ranges coalesces index + hardware VB ranges.
    GVK::RecordedSpan span{};
    constexpr u32 kShift = 16; // 64 KiB blocks
    GVK::NoteSpanIndexRange(span.in_place_ranges, 0x100000, 0x4000, kShift); // IB: block 16
    GVK::NoteSpanIndexRange(span.in_place_ranges, 0x200000, 0x8000, kShift); // VB0: block 32
    GVK::NoteSpanIndexRange(span.in_place_ranges, 0x210000, 0x2000, kShift); // VB1: block 33 (adj)
    span.has_in_place = true;
    Check(span.has_in_place && span.in_place_ranges.size() == 2,
          "in_place_ranges coalesces adjacent VB blocks separately from IB");
    Check(span.in_place_ranges[0].first_block == 16 && span.in_place_ranges[0].end_block == 17,
          "IB block range preserved");
    Check(span.in_place_ranges[1].first_block == 32 && span.in_place_ranges[1].end_block == 34,
          "adjacent VB blocks coalesced");
    Check(GVK::SpanIndexRangeBytes(span.in_place_ranges[1], kShift) == 0x20000,
          "coalesced VB byte window matches");
}

void TestResCacheEpochInvalidation() {
    using namespace BbResources::ReadyValues;
    ResetImageWriteGensForUnitTest();
    GVK::ResCache cache{};

    const GVK::ResCache::ImageKey img_key{
        {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80}, 0x1111, 2, 1, false};
    const GVK::ResCache::ImageKey other_img_key{
        {0x11, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80}, 0x1111, 2, 1, false};
    const GVK::ResCache::SamplerKey samp_key{{0x1, 0x2, 0x3, 0x4}, 0x2222, 0x5, 1, true};

    const GVK::ResCache::Epoch epoch0{
        .table_epoch = Vulkan::V2Ready::CurrentEpoch(),
        .invalidation_epoch = Vulkan::V2Ready::InvalidationEpoch(),
        .release_epoch = 1,
    };
    u64 seq = 0;
    bool is_null = true;
    Check(!cache.LookupImage(img_key, epoch0, seq, is_null), "res cache image initial miss");
    Check(!cache.LookupSampler(samp_key, epoch0, seq), "res cache sampler initial miss");

    // Store image tagged with image_index 7 (image_tag = 8) and another with image_tag = 0.
    const u64 gen7 = ImageWriteGen(8);
    cache.StoreImage(img_key, epoch0, 8, gen7, 42, false);
    cache.StoreImage(other_img_key, epoch0, 0, 0, 99, false);
    cache.StoreSampler(samp_key, epoch0, 77);

    Check(cache.LookupImage(img_key, epoch0, seq, is_null) && seq == 42 && !is_null,
          "res cache image hit preserves required_seq");
    Check(cache.LookupImage(other_img_key, epoch0, seq, is_null) && seq == 99 && !is_null,
          "res cache untagged image hit preserves required_seq");
    Check(cache.LookupSampler(samp_key, epoch0, seq) && seq == 77,
          "res cache sampler hit preserves required_seq");

    // Spec key mismatch must miss.
    GVK::ResCache::ImageKey diff_spec = img_key;
    diff_spec.spec_key = 0x9999;
    Check(!cache.LookupImage(diff_spec, epoch0, seq, is_null),
          "res cache image misses on different spec_key");

    // Writing render target image_index 7 invalidates only img_key, not other_img_key or sampler.
    NoteImageWritten(7);
    Check(!cache.LookupImage(img_key, epoch0, seq, is_null),
          "res cache tagged image invalidated by NoteImageWritten");
    Check(cache.LookupImage(other_img_key, epoch0, seq, is_null) && seq == 99,
          "res cache untagged image survives NoteImageWritten");
    Check(cache.LookupSampler(samp_key, epoch0, seq) && seq == 77,
          "res cache sampler survives NoteImageWritten");

    // NoteMemoEpoch (e.g. NextRegSeq / published_seq) does NOT invalidate ResCache.
    NoteMemoEpoch();
    Check(cache.LookupImage(other_img_key, epoch0, seq, is_null) && seq == 99,
          "res cache survives NoteMemoEpoch");
    Check(cache.LookupSampler(samp_key, epoch0, seq) && seq == 77,
          "res cache sampler survives NoteMemoEpoch");

    // InvalidationEpoch bump invalidates everything.
    GVK::ResCache::Epoch epoch1 = epoch0;
    ++epoch1.invalidation_epoch;
    Check(!cache.LookupImage(other_img_key, epoch1, seq, is_null),
          "res cache image invalidated by InvalidationEpoch");
    Check(!cache.LookupSampler(samp_key, epoch1, seq),
          "res cache sampler invalidated by InvalidationEpoch");

    // TableEpoch bump invalidates everything.
    cache.StoreSampler(samp_key, epoch1, 123);
    Check(cache.LookupSampler(samp_key, epoch1, seq) && seq == 123,
          "res cache sampler re-stored at epoch1");
    GVK::ResCache::Epoch epoch2 = epoch1;
    ++epoch2.table_epoch;
    Check(!cache.LookupSampler(samp_key, epoch2, seq),
          "res cache sampler invalidated by table_epoch");

    // Bindless release_epoch bump invalidates everything.
    cache.StoreSampler(samp_key, epoch2, 456);
    GVK::ResCache::Epoch epoch3 = epoch2;
    ++epoch3.release_epoch;
    Check(!cache.LookupSampler(samp_key, epoch3, seq),
          "res cache sampler invalidated by release_epoch");
}

void TestPipeMemoGenerationInvalidation() {
    GVK::Initialize();
    GVK::PipeMemo memo{};

    auto pub = std::make_unique<GVK::PublishedPipeline>();
    pub->vs_pgm_addr = 0x910000;
    pub->ps_pgm_addr = 0x920000;
    pub->static_regs_hash = 0xdeadbeef;
    pub->fetch_addr = 0x930000;
    pub->formats_hash = 0x940000;
    pub->motion_vectors = false;
    pub->eligible = true;
    const GVK::PublishedPipeline* const raw_pub = pub.get();
    GVK::PublishPipeline(std::move(pub));

    const u64 gen0 = GVK::DirectoryGeneration();
    const GVK::PipeMemo::ExactKey ekey{0x910000, 0x920000, 0, 0, 0, 0xdeadbeef, 0x930000, 0x940000, false};
    const GVK::PublishedPipeline* out_pub = nullptr;
    Check(!memo.LookupExact(ekey, gen0, out_pub), "pipe memo exact initial miss");
    memo.StoreExact(ekey, gen0, raw_pub);
    Check(memo.LookupExact(ekey, gen0, out_pub) && out_pub == raw_pub,
          "pipe memo exact hit at same DirectoryGeneration");

    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> cands{};
    cands[0] = raw_pub;
    memo.StoreCandidates(0x910000, 0x920000, 0, 0, 0, gen0, cands, 1);
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> out_cands{};
    u32 out_count = 0;
    Check(memo.LookupCandidates(0x910000, 0x920000, 0, 0, 0, gen0, out_cands, out_count) &&
              out_count == 1 && out_cands[0] == raw_pub,
          "pipe memo candidates hit at same DirectoryGeneration");

    // Publishing another pipeline bumps DirectoryGeneration and invalidates both memos.
    auto pub2 = std::make_unique<GVK::PublishedPipeline>();
    pub2->vs_pgm_addr = 0x950000;
    pub2->ps_pgm_addr = 0x960000;
    pub2->eligible = true;
    GVK::PublishPipeline(std::move(pub2));

    const u64 gen1 = GVK::DirectoryGeneration();
    Check(gen1 != gen0, "PublishPipeline bumps DirectoryGeneration");
    Check(!memo.LookupExact(ekey, gen1, out_pub),
          "pipe memo exact invalidated by DirectoryGeneration");
    Check(!memo.LookupCandidates(0x910000, 0x920000, 0, 0, 0, gen1, out_cands, out_count),
          "pipe memo candidates invalidated by DirectoryGeneration");
    GVK::Initialize();
}

void TestZeroAbCountersSnapshotAndReset() {
    (void)GVK::TakeZeroAbSnapshot();
    GVK::NoteZeroAbFrame();
    GVK::NoteZeroAbFrame();
    GVK::NoteZeroAbSpanDraws(10);
    GVK::NoteZeroAbSpanDraws(5);
    GVK::NoteZeroAbInlineDraw();
    GVK::NoteZeroAbSpecialFilter();
    GVK::NoteZeroAbIndirectDraw();
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecWitness);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecCe);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecStatics);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecFetch);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecVfetch);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecIndex);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecNocandMultistage);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecNocandNonready);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecNocandReady);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecMultistageRow);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::RecOther);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::ExecMemVb);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::ExecMemIb);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::ExecOther);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::ExecEvicted);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::SpanNotTaken);
    GVK::NoteZeroAbInlineReason(GVK::ZeroAbInlineReason::NotRecorded);

    const std::array<u64, 2> span_addrs{0x10001000ULL, 0x10001040ULL};
    GVK::NoteZeroAbSpanFate(span_addrs, GVK::ZeroAbInlineReason::ExecEvicted);
    Check(GVK::ResolveZeroAbInlineReason(span_addrs[0], nullptr) ==
              GVK::ZeroAbInlineReason::ExecEvicted,
          "zero-ab fate table resolves span addr 0");
    Check(GVK::ResolveZeroAbInlineReason(span_addrs[1], nullptr) ==
              GVK::ZeroAbInlineReason::ExecEvicted,
          "zero-ab fate table resolves span addr 1");
    Check(GVK::ResolveZeroAbInlineReason(span_addrs[0], nullptr) ==
              GVK::ZeroAbInlineReason::NotRecorded,
          "zero-ab fate table consumes entry");

    const GVK::ZeroAbCountersSnapshot snap = GVK::TakeZeroAbSnapshot();
    Check(snap.frames == 2, "zero-ab frames");
    Check(snap.span_draws == 15, "zero-ab span draws");
    Check(snap.inline_draws == 1, "zero-ab inline draws");
    Check(snap.special_filter == 1, "zero-ab special filter");
    Check(snap.rec_witness == 1, "zero-ab rec_witness");
    Check(snap.rec_ce == 1, "zero-ab rec_ce");
    Check(snap.rec_statics == 1, "zero-ab rec_statics");
    Check(snap.rec_fetch == 1, "zero-ab rec_fetch");
    Check(snap.rec_vfetch == 1, "zero-ab rec_vfetch");
    Check(snap.rec_index == 1, "zero-ab rec_index");
    Check(snap.rec_indirect == 1, "zero-ab rec_indirect");
    Check(snap.rec_nocand_multistage == 1, "zero-ab rec_nocand_multistage");
    Check(snap.rec_nocand_nonready == 1, "zero-ab rec_nocand_nonready");
    Check(snap.rec_nocand_ready == 1, "zero-ab rec_nocand_ready");
    Check(snap.rec_multistage_row == 1, "zero-ab rec_multistage_row");
    Check(snap.rec_other == 1, "zero-ab rec_other");
    Check(snap.exec_mem_vb == 1, "zero-ab exec_mem_vb");
    Check(snap.exec_mem_ib == 1, "zero-ab exec_mem_ib");
    Check(snap.exec_other == 1, "zero-ab exec_other");
    Check(snap.exec_evicted == 1, "zero-ab exec_evicted");
    Check(snap.span_not_taken == 1, "zero-ab span_not_taken");
    Check(snap.not_recorded == 1, "zero-ab not_recorded");

    const GVK::ZeroAbCountersSnapshot zero = GVK::TakeZeroAbSnapshot();
    Check(zero.frames == 0 && zero.span_draws == 0 && zero.inline_draws == 0 &&
              zero.special_filter == 0 && zero.rec_witness == 0 && zero.rec_ce == 0 &&
              zero.rec_statics == 0 && zero.rec_fetch == 0 && zero.rec_vfetch == 0 &&
              zero.rec_index == 0 && zero.rec_indirect == 0 && zero.rec_nocand_multistage == 0 &&
              zero.rec_nocand_nonready == 0 && zero.rec_nocand_ready == 0 &&
              zero.rec_multistage_row == 0 && zero.rec_other == 0 && zero.exec_mem_vb == 0 &&
              zero.exec_mem_ib == 0 && zero.exec_other == 0 && zero.exec_evicted == 0 &&
              zero.span_not_taken == 0 && zero.not_recorded == 0,
          "zero-ab snapshot resets counters");
}

void TestMultistagePrepInputAndDirectory() {
    Gcn::Regs regs{};
    regs.SetDefaults();
    for (u32 i = 0; i < 16; ++i) {
        regs.vs_program.user_data[i] = 0x100u + i;
        regs.ps_program.user_data[i] = 0x200u + i;
        regs.hs_program.user_data[i] = 0x300u + i;
        regs.es_program.user_data[i] = 0x400u + i;
        regs.gs_program.user_data[i] = 0x500u + i;
        regs.ls_program.user_data[i] = 0x600u + i;
    }

    Shader::AbiV2::ReadyGpuPrepInput input{};
    // EsGs: Vertex = ES, Geometry = GS
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::EsGs;
    GVK::FillReadyPrepInputFromRegs(regs, 42, 7, 3, 0xAu, 12, true, input);
    Check(input.plan_id == 42 && input.row_id == 7 && input.table_epoch == 3 &&
              input.table_masks == 0xAu && input.page_shift == 12 && input.aux_stage_mask == 0 &&
              (input.flags & GVK::kInputMultistageFlag) != 0u,
          "multistage prep input header fields");
    Check(input.vs_ud[0] == 0x400u && input.vs_ud[15] == 0x40Fu, "EsGs vs_ud comes from ES");
    Check(input.ps_ud[0] == 0x200u && input.ps_ud[15] == 0x20Fu, "EsGs ps_ud comes from PS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotHull][0] == 0, "EsGs hull aux_ud zeroed");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain][0] == 0, "EsGs domain aux_ud zeroed");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry][0] == 0x500u &&
              input.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry][15] == 0x50Fu,
          "EsGs geometry aux_ud comes from GS");

    // LsHs: Vertex = LS, Hull = HS, Domain = VS
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::LsHs;
    GVK::FillReadyPrepInputFromRegs(regs, 43, 8, 4, 0xBu, 12, false, input);
    Check(input.vs_ud[0] == 0x600u, "LsHs vs_ud comes from LS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotHull][0] == 0x300u,
          "LsHs hull aux_ud comes from HS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain][0] == 0x100u,
          "LsHs domain aux_ud comes from VS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry][0] == 0,
          "LsHs geometry aux_ud zeroed on reuse");

    // LsHsEsGs: Vertex = LS, Hull = HS, Domain = ES, Geometry = GS
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::LsHsEsGs;
    GVK::FillReadyPrepInputFromRegs(regs, 44, 9, 5, 0xCu, 12, false, input);
    Check(input.vs_ud[0] == 0x600u, "LsHsEsGs vs_ud comes from LS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotHull][0] == 0x300u,
          "LsHsEsGs hull aux_ud comes from HS");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain][0] == 0x400u,
          "LsHsEsGs domain aux_ud comes from ES");
    Check(input.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry][0] == 0x500u,
          "LsHsEsGs geometry aux_ud comes from GS");

    // Vs with zero_input=false clears stale aux_ud and stale motion_param
    input.motion_param = 0xDEADBEEFu;
    regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    GVK::FillReadyPrepInputFromRegs(regs, 45, 10, 6, 0xDu, 12, false, input);
    Check(input.vs_ud[0] == 0x100u && input.aux_ud[0][0] == 0 && input.aux_ud[1][0] == 0 &&
              input.aux_ud[2][0] == 0 && (input.flags & GVK::kInputMultistageFlag) == 0u &&
              input.motion_param == 0u,
          "Vs clears stale aux_ud and motion_param on slot reuse");

    // Directory keying by (vs, ps, hs, ds, gs)
    GVK::Initialize();
    auto e_vs = MakeEntry(0xA000, 0xB000, 0x1111, 0x2222, 0x3333, 0x4444, 0x5555, true);
    auto e_lshs = MakeEntry(0xA000, 0xB000, 0x1111, 0x2222, 0x3333, 0x4444, 0x5555, true);
    e_lshs->multistage = true;
    e_lshs->hs_pgm_addr = 0xC000;
    e_lshs->ds_pgm_addr = 0xD000;
    auto e_esgs = MakeEntry(0xA000, 0xB000, 0x1111, 0x2222, 0x3333, 0x4444, 0x5555, true);
    e_esgs->multistage = true;
    e_esgs->gs_pgm_addr = 0xE000;
    const auto* raw_vs = e_vs.get();
    const auto* raw_lshs = e_lshs.get();
    const auto* raw_esgs = e_esgs.get();
    GVK::PublishPipeline(std::move(e_vs));
    GVK::PublishPipeline(std::move(e_lshs));
    GVK::PublishPipeline(std::move(e_esgs));
    Check(GVK::FindPipeline(0xA000, 0xB000, 0x1111, 0, false, 0, 0, 0) == raw_vs,
          "directory finds single-stage entry");
    Check(GVK::FindPipeline(0xA000, 0xB000, 0x1111, 0, false, 0xC000, 0xD000, 0) == raw_lshs,
          "directory finds LsHs entry");
    Check(GVK::FindPipeline(0xA000, 0xB000, 0x1111, 0, false, 0, 0, 0xE000) == raw_esgs,
          "directory finds EsGs entry");
    std::array<const GVK::PublishedPipeline*, GVK::kMaxTemplateVariants> cands{};
    Check(GVK::FindCandidates(0xA000, 0xB000, cands, 0xC000, 0xD000, 0) == 1 &&
              cands[0] == raw_lshs,
          "template table isolates LsHs candidates");
    Check(GVK::FindCandidates(0xA000, 0xB000, cands, 0, 0, 0xE000) == 1 && cands[0] == raw_esgs,
          "template table isolates EsGs candidates");

    // VGT_LS_HS_CONFIG masking under STATICS_MASK: ignored when !hs_en, bits 0..19 checked when
    // hs_en=1 (bits 20..31 are reserved padding).
    Gcn::Regs snap_regs{};
    snap_regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::EsGs;
    snap_regs.ls_hs_config.num_patches = 4;
    snap_regs.ls_hs_config.hs_input_control_points = 3;
    GVK::PipelineRegSnapshot esgs_snap{};
    GVK::CaptureRegSnapshot(snap_regs, esgs_snap);
    Gcn::Regs live_regs = snap_regs;
    live_regs.ls_hs_config.num_patches = 8;
    std::array<u64, (0xD000 + 63) / 64> written{};
    written[0xA2D6 / 64] |= u64{1} << (0xA2D6 % 64);
    Check(!GVK::SnapshotMatchesWrittenStatics(esgs_snap, live_regs, written, 0xD000, false),
          "unmasked SnapshotMatchesWrittenStatics rejects ls_hs mismatch when !hs_en");
    Check(GVK::SnapshotMatchesWrittenStatics(esgs_snap, live_regs, written, 0xD000, true),
          "masked SnapshotMatchesWrittenStatics ignores ls_hs when !hs_en");

    snap_regs.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::LsHs;
    GVK::PipelineRegSnapshot lshs_snap{};
    GVK::CaptureRegSnapshot(snap_regs, lshs_snap);
    live_regs = snap_regs;
    live_regs.reg_array[0xA2D6] |= 0xFFF00000u; // reserved bits 20..31
    Check(GVK::SnapshotMatchesWrittenStatics(lshs_snap, live_regs, written, 0xD000, true),
          "masked SnapshotMatchesWrittenStatics ignores reserved ls_hs bits when hs_en=1");
    live_regs.ls_hs_config.num_patches = 8;
    Check(!GVK::SnapshotMatchesWrittenStatics(lshs_snap, live_regs, written, 0xD000, true),
          "masked SnapshotMatchesWrittenStatics still rejects num_patches change when hs_en=1");

    GVK::Shutdown();
}

} // namespace

void TestGpuVbIbRangeAndTables() {
    std::vector<GVK::SpanByteRange> ranges;
    GVK::NoteSpanByteRange(ranges, 0, 128);
    GVK::NoteSpanByteRange(ranges, 0x1000, 0);
    Check(ranges.empty(), "zero va or size is ignored in NoteSpanByteRange");

    GVK::NoteSpanByteRange(ranges, 0x1000200, 0x100);
    GVK::NoteSpanByteRange(ranges, 0x1005000, 0x200);
    Check(ranges.size() == 2, "separate ranges inside one 64 KiB block stay separate");

    GVK::NoteSpanByteRange(ranges, 0x1000300, 0x100); // adjacent to 0x1000200..0x1000300
    Check(ranges.size() == 2 && ranges[0].begin == 0x1000200 && ranges[0].end == 0x1000400,
          "adjacent exact ranges coalesce");

    GVK::NoteSpanByteRange(ranges, 0x1000380, 0x4D00); // bridges both ranges
    Check(ranges.size() == 1 && ranges[0].begin == 0x1000200 && ranges[0].end == 0x1005200,
          "bridging exact range merges existing intervals");

    GVK::NoteSpanByteRange(ranges, ~u64{0} - 16, 64);
    Check(ranges.size() == 2 && ranges[1].end == ~u64{0},
          "NoteSpanByteRange saturates at UINT64_MAX");

    GVK::ResetGpuWrittenTablesForTest();
    GVK::NoteGpuWrittenVbRange(0x1000200, 0x1000400);
    Check(GVK::IsGpuWrittenVbRange(0x1000000, 64),
          "same 4 KiB page as GPU-written VB matches");
    Check(!GVK::IsGpuWrittenVbRange(0x1005000, 64),
          "different 4 KiB page in same 64 KiB block does not false-collide");
    Check(!GVK::IsGpuWrittenIbRange(0x1000200, 64),
          "GPU-written VB table does not pollute IB table");

    GVK::NoteGpuWrittenIbRange(0x2000800, 0x2002800);
    Check(GVK::IsGpuWrittenIbRange(0x2001000, 64) && GVK::IsGpuWrittenIbRange(0x2002000, 64),
          "multi-page GPU-written IB range marks all spanned 4 KiB pages");
    Check(!GVK::IsGpuWrittenIbRange(0x2003000, 64),
          "page after GPU-written IB range does not match");
    GVK::ResetGpuWrittenTablesForTest();

    // Test GpuMemory mirror resolution for GPU-written VB/IB HW_VFETCH.
    BbLayer::GpuMemory& mem = BbLayer::GpuMemory::Get();
    const u32 shift = mem.BlockShift();
    const u64 block_bytes = u64{1} << shift;
    const u64 mirror_base = u64{0x400} << shift;
    const u64 mirror_blocks = 2;
    const u64 mirror_size = mirror_blocks * block_bytes;
    const VkBuffer fake_buf = reinterpret_cast<VkBuffer>(uintptr_t(0x12345678));
    mem.AddMirror(mirror_base, mirror_size, fake_buf, 0xABCD0000ull, nullptr);
    mem.MarkValid(0x400, 0x402);

    vk::Buffer out_buf{};
    u64 out_off = 0;
    u64 out_ver = 0;
    Check(GVK::TryResolveMirrorBufferForTest(mirror_base + 0x200, block_bytes, out_buf, out_off,
                                             out_ver),
          "TryResolveMirrorBuffer resolves valid multi-block mirror range");
    Check(VkBuffer(out_buf) == fake_buf && out_off == 0x200 && out_ver == mem.ValidVersion(),
          "TryResolveMirrorBuffer returns mirror handle, offset, and valid version");

    Check(!GVK::TryResolveMirrorBufferForTest(mirror_base + mirror_size - 0x100, 0x200, out_buf,
                                              out_off, out_ver),
          "TryResolveMirrorBuffer rejects range extending past mirror end");
    Check(!GVK::TryResolveMirrorBufferForTest(~u64{0} - 16, 64, out_buf, out_off, out_ver),
          "TryResolveMirrorBuffer rejects va + size overflow");

    mem.MarkInvalid(0x401, 0x402);
    Check(!GVK::TryResolveMirrorBufferForTest(mirror_base + 0x200, block_bytes, out_buf, out_off,
                                              out_ver),
          "TryResolveMirrorBuffer rejects range with an invalid block");
    Check(GVK::TryResolveMirrorBufferForTest(mirror_base + 0x200, 0x100, out_buf, out_off, out_ver),
          "TryResolveMirrorBuffer still accepts range wholly inside valid block");

    mem.MarkInvalid(0x400, 0x402);
    mem.RemoveMirror(mirror_base);
}

void TestStaticsExtMasking() {
    Gcn::Regs regs{};
    regs.SetDefaults();
    regs.vs_program.address = 0x1000;
    regs.ps_program.address = 0x2000;
    regs.primitive_type = Gcn::PrimitiveType::TriangleList;
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_control.rop3 = Gcn::ColorControl::LogicOp::Copy;
    regs.color_target_mask.raw = 0xFu;
    regs.color_shader_mask.raw = 0xFu;
    regs.color_buffers[0].base_address = 0x1000;
    regs.color_buffers[0].info.format = u32(Gcn::DataFormat::Format8_8_8_8);
    regs.color_buffers[0].attrib.raw = 0x1CEu;
    regs.depth_buffer.z_read_base = 0x2000;
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;

    GVK::PipelineRegSnapshot snap{};
    GVK::CaptureRegSnapshot(regs, snap);
    std::vector<u64> written((Gcn::Regs::NumRegs + 63) / 64, ~u64{0});
    const u32 prim = u32(regs.primitive_type);

    GVK::DynamicDeviceCaps caps{};
    caps.dynamic_depth_clip_enable = true;
    caps.dynamic_depth_clip_negative_one_to_one = true;
    caps.dynamic_depth_clamp_enable = true;
    GVK::SetDynamicDeviceCaps(caps);

    const u64 base_hash = GVK::HashGamePipelineStaticState(regs, prim, true, true);

    // 1. CB_COLOR_CONTROL: degamma_enable and non-Disable mode are masked; Disable and rop3 stay.
    Gcn::Regs mutated = regs;
    mutated.color_control.degamma_enable ^= 1;
    mutated.color_control.mode = Gcn::ColorControl::OperationMode::EliminateFastClear;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              false),
          "statics_ext=0 rejects degamma_enable/non-Disable CB_COLOR_CONTROL");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                             true),
          "statics_ext=1 accepts degamma_enable/non-Disable CB_COLOR_CONTROL");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true, true) == base_hash,
          "statics_ext=1 HashStatics ignores degamma_enable/non-Disable CB_COLOR_CONTROL");
    mutated.color_control.mode = Gcn::ColorControl::OperationMode::Disable;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              true),
          "statics_ext=1 still rejects Disable CB_COLOR_CONTROL");

    // 2. CB_COLOR0_ATTRIB: tile_mode_index/fmask_tile_mode_index masked; num_fragments_log2 kept.
    mutated = regs;
    mutated.color_buffers[0].attrib.raw = 0x1ADu;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              false),
          "statics_ext=0 rejects CB_COLOR0_ATTRIB tile_mode_index");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                             true),
          "statics_ext=1 accepts CB_COLOR0_ATTRIB tile_mode_index");
    mutated.color_buffers[0].attrib.num_fragments_log2 = 2;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              true),
          "statics_ext=1 still rejects CB_COLOR0_ATTRIB num_fragments_log2");

    // 3. Active DB_Z_INFO: tile_mode_index/allow_expclear masked; format/num_samples kept.
    mutated = regs;
    mutated.reg_array[0xA010] ^= 0x08100000u;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              false),
          "statics_ext=0 rejects active DB_Z_INFO non-format bits");
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                             true),
          "statics_ext=1 accepts active DB_Z_INFO non-format bits");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true, true) == base_hash,
          "statics_ext=1 HashStatics ignores active DB_Z_INFO non-format bits");
    mutated.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z16;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              true),
          "statics_ext=1 still rejects active DB_Z_INFO format");

    // 4. PA_CL_CLIP_CNTL & DB_RENDER_OVERRIDE with dynamic_state_3 caps.
    mutated = regs;
    mutated.clipper_control.clip_space = Gcn::ClipSpace::MinusWToW;
    mutated.clipper_control.zclip_near_disable ^= 1;
    mutated.depth_render_override.disable_viewport_clamp ^= 1;
    Check(GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                             true),
          "statics_ext=1 accepts dynamic clip_space, zclip, and depth_clamp");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true, true) == base_hash,
          "statics_ext=1 HashStatics ignores dynamic clip_space, zclip, and depth_clamp");
    mutated.clipper_control.user_clip_plane_enable = 1;
    Check(!GVK::SnapshotMatchesWrittenStatics(snap, mutated, written, Gcn::Regs::NumRegs, true,
                                              true),
          "statics_ext=1 still rejects user_clip_plane_enable");

    // 5. Depth-only / no-color-exports (ps == 0): CB_COLOR_CONTROL.mode=Disable, CB_TARGET_MASK,
    // and CB_COLOR* are ignored.
    Gcn::Regs depth_only = regs;
    depth_only.ps_program.address = 0;
    GVK::PipelineRegSnapshot depth_snap{};
    GVK::CaptureRegSnapshot(depth_only, depth_snap);
    const u64 depth_hash = GVK::HashGamePipelineStaticState(depth_only, prim, true, true);
    mutated = depth_only;
    mutated.color_control.mode = Gcn::ColorControl::OperationMode::Disable;
    mutated.color_target_mask.raw = 0;
    mutated.color_shader_mask.raw = 0;
    mutated.color_buffers[0].base_address = 0;
    mutated.color_buffers[0].info.format = 0;
    mutated.reg_array[0xA1C4] ^= 1u; // SPI_SHADER_Z_FORMAT
    mutated.reg_array[0xA1B3] ^= 1u; // SPI_PS_INPUT_ENA
    mutated.reg_array[0xA1E0] ^= 1u; // CB_BLEND0_CONTROL
    Check(!GVK::SnapshotMatchesWrittenStatics(depth_snap, mutated, written, Gcn::Regs::NumRegs,
                                              true, false),
          "statics_ext=0 rejects CB state when ps == 0");
    Check(GVK::SnapshotMatchesWrittenStatics(depth_snap, mutated, written, Gcn::Regs::NumRegs, true,
                                             true),
          "statics_ext=1 ignores CB state when ps == 0");
    Check(GVK::HashGamePipelineStaticState(mutated, prim, true, true) == depth_hash,
          "statics_ext=1 HashStatics ignores CB state when ps == 0");

    GVK::SetDynamicDeviceCaps({});
}

void TestWitnessExtNoFetch() {
    GVK::Initialize();

    const u64 vs = 0x10d1b00d00ull;
    const u64 ps = 0x10d1b00f00ull;

    GVK::ProgramWitness vs_pw;
    vs_pw.valid = true;
    GVK::PublishProgramWitness(vs, vs_pw);

    GVK::ProgramWitness ps_pw;
    ps_pw.valid = true;
    GVK::PublishProgramWitness(ps, ps_pw);

    // NotePublishPipeline hashes FetchWitnessSpec(nullptr) when a pipeline has no fetch shader.
    // Simulate that published witness for both ps == 0 and ps != 0.
    const u64 null_fspec = GVK::NullFetchWitnessSpecForTest();
    Check(null_fspec != 0, "FetchWitnessSpec(nullptr) is non-zero");

    // Compute what NotePublishPipeline stores in entry->witness for fetch_addr == 0 by enabling
    // witness_ext temporarily (which matches FetchWitnessSpec(nullptr)), then test both 0 and 1.
    GVK::SetWitnessExtOverrideForTest(1);
    u64 expected_depth_only = 0;
    Check(GVK::TryComputeDrawWitnessForTest(vs, 0, 0, {}, {}, expected_depth_only),
          "witness_ext=1 computes depth-only (ps=0, fetch=0) witness");
    u64 expected_color = 0;
    Check(GVK::TryComputeDrawWitnessForTest(vs, ps, 0, {}, {}, expected_color),
          "witness_ext=1 computes color (ps!=0, fetch=0) witness");

    // Default (witness_ext=0): fetch_addr == 0 used 0 instead of FetchWitnessSpec(nullptr).
    GVK::SetWitnessExtOverrideForTest(0);
    u64 old_depth_only = 0;
    Check(GVK::TryComputeDrawWitnessForTest(vs, 0, 0, {}, {}, old_depth_only),
          "witness_ext=0 computes depth-only witness");
    Check(old_depth_only != expected_depth_only,
          "witness_ext=0 mismatches FetchWitnessSpec(nullptr) for ps=0, fetch=0");
    u64 old_color = 0;
    Check(GVK::TryComputeDrawWitnessForTest(vs, ps, 0, {}, {}, old_color),
          "witness_ext=0 computes color witness");
    Check(old_color != expected_color,
          "witness_ext=0 mismatches FetchWitnessSpec(nullptr) for ps!=0, fetch=0");

    // With fetch_addr != 0, FetchWitness overrides fetch_spec_hash regardless of witness_ext.
    const u64 fetch_addr = 0x20001000ull;
    GVK::FetchWitness fw;
    fw.fetch_spec_hash = 0x123456789abcdef0ull;
    fw.valid = true;
    GVK::PublishFetchWitness(fetch_addr, std::move(fw));

    u64 with_fetch_off = 0;
    u64 with_fetch_on = 0;
    GVK::SetWitnessExtOverrideForTest(0);
    Check(GVK::TryComputeDrawWitnessForTest(vs, 0, fetch_addr, {}, {}, with_fetch_off),
          "witness_ext=0 with fetch_addr!=0 succeeds");
    GVK::SetWitnessExtOverrideForTest(1);
    Check(GVK::TryComputeDrawWitnessForTest(vs, 0, fetch_addr, {}, {}, with_fetch_on),
          "witness_ext=1 with fetch_addr!=0 succeeds");
    Check(with_fetch_off == with_fetch_on, "fetch_addr!=0 is unaffected by witness_ext");

    GVK::SetWitnessExtOverrideForTest(-1);
    Check(GVK::WitnessExtEnabled() == GVK::Enabled(),
          "BB_GAME_VK_DIRECT_WITNESS_EXT defaults to on with BB_GAME_VK_DIRECT");
    GVK::Shutdown();
}

void TestHostPrepV2ChunkIsolation() {
    GVK::PrepChunkPool pool;
    pool.Initialize();
    GVK::SpanSlots slots;

    u32 first0 = 0;
    Check(pool.Reserve(GVK::kPrepChunkSlots, first0), "reserve first chunk");
    slots.Begin(first0);
    Check(!slots.NeedsHostPrepSplit(true, 10, 1, 2, vk::DescriptorSet{}),
          "empty chunk never splits");

    // Fill 5 host_ok draws under snapshot 10.
    slots.host_ok = true;
    slots.host_resolve_snapshot = 10;
    slots.host_inv_epoch = 1;
    slots.host_table_epoch = 2;
    for (u32 i = 0; i < 5; ++i) {
        Check(!slots.NeedsHostPrepSplit(true, 10, 1, 2, vk::DescriptorSet{}),
              "matching snapshot/epoch does not split");
        slots.Advance();
    }

    // Snapshot changes to 11: must split, keeping the 5 draws host_prepped under snapshot 10.
    Check(slots.NeedsHostPrepSplit(true, 11, 1, 2, vk::DescriptorSet{}),
          "resolve_snapshot change splits host_ok chunk");
    {
        const u32 c0 = slots.first / GVK::kPrepChunkSlots;
        std::scoped_lock lk{pool.LockFor(c0)};
        pool.chunks[c0].host_prepped = true;
        pool.chunks[c0].host_resolve_snapshot = slots.host_resolve_snapshot;
        pool.chunks[c0].dispatched_invalidation_epoch = slots.host_inv_epoch;
        pool.chunks[c0].dispatched_table_epoch = slots.host_table_epoch;
    }
    pool.Discard(slots.first + slots.used, slots.Tail());
    GVK::SlotChunk sealed0{};
    Check(slots.SealTail(sealed0) && sealed0.first_slot == first0 && sealed0.count == 5,
          "sealed snapshot-10 chunk keeps 5 slots");
    Check(pool.chunks[first0 / GVK::kPrepChunkSlots].tick.load() == GVK::kRecordingTick,
          "discarding tail keeps live 5-slot chunk alive");
    Check(!GVK::PrepChunkPool::NeedsDispatchLocked(
              pool.chunks[first0 / GVK::kPrepChunkSlots], 2, 1, vk::DescriptorSet{}, 10),
          "sealed snapshot-10 chunk skips GPU prep");

    // Open chunk 1 under snapshot 11 for 3 host_ok draws.
    u32 first1 = 0;
    Check(pool.Reserve(GVK::kPrepChunkSlots, first1) && first1 != first0, "reserve chunk 1");
    slots.Begin(first1);
    slots.host_ok = true;
    slots.host_resolve_snapshot = 11;
    slots.host_inv_epoch = 1;
    slots.host_table_epoch = 2;
    for (u32 i = 0; i < 3; ++i) {
        slots.Advance();
    }

    // A single non-host-eligible draw (Pending / multistage / storage) arrives: must split!
    Check(slots.NeedsHostPrepSplit(false, 0, 0, 0, vk::DescriptorSet{}),
          "non-eligible draw splits open host_ok chunk");
    pool.Discard(slots.first + slots.used, slots.Tail());
    GVK::SlotChunk sealed1{};
    Check(slots.SealTail(sealed1) && sealed1.first_slot == first1 && sealed1.count == 3,
          "sealed chunk 1 keeps 3 host_ok slots");

    // Isolate the single non-eligible draw in chunk 2 (host_ok = false).
    u32 first2 = 0;
    Check(pool.Reserve(GVK::kPrepChunkSlots, first2), "reserve chunk 2 for non-eligible draw");
    slots.Begin(first2);
    slots.host_ok = false;
    slots.Advance();
    Check(!slots.NeedsHostPrepSplit(false, 0, 0, 0, vk::DescriptorSet{}),
          "consecutive non-eligible draw stays in non-host_ok chunk");

    // Next host_eligible draw arrives: must split the non-host_ok chunk immediately!
    Check(slots.NeedsHostPrepSplit(true, 11, 1, 2, vk::DescriptorSet{}),
          "host_eligible draw splits non-host_ok chunk");
    pool.Discard(slots.first + slots.used, slots.Tail());
    GVK::SlotChunk sealed2{};
    Check(slots.SealTail(sealed2) && sealed2.first_slot == first2 && sealed2.count == 1,
          "non-eligible draw is isolated to 1 slot");

    // Verify HostRowIndices keeps has_pending = false when ordinal_overflow is set,
    // and allows HostPrep only when allow_ord8 (HOST_PREP_V2) is true.
    GVK::HostRowIndices idx{};
    idx.ordinal_overflow = true;
    Check(!idx.has_pending && idx.ordinal_overflow && !idx.CanHostPrep(false) &&
              idx.CanHostPrep(true),
          "ordinal >= 8 sets ordinal_overflow without has_pending and allows HostPrepV2");

    // Clean up remaining live chunks.
    pool.Discard(sealed0.first_slot, sealed0.count);
    pool.Discard(sealed1.first_slot, sealed1.count);
    pool.Discard(sealed2.first_slot, sealed2.count);
    Check(pool.chunks[first0 / GVK::kPrepChunkSlots].tick.load() == 0,
          "chunk 0 freed after discard");
    Check(pool.chunks[first1 / GVK::kPrepChunkSlots].tick.load() == 0,
          "chunk 1 freed after discard");
    Check(pool.chunks[first2 / GVK::kPrepChunkSlots].tick.load() == 0,
          "chunk 2 freed after discard");
}

void TestHostPrepMultiAuxIndicesAndOffsets() {
    GVK::HostRowIndices hi;
    for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
        for (u32 i = 0; i < Shader::AbiV2::ReadyAuxStageImages; ++i) {
            Check(hi.aux_images[a][i] == 0xFFFFu, "aux_images default to ReadyNoIndex");
            Check(hi.aux_samplers[a][i] == 0xFFFFu, "aux_samplers default to ReadyNoIndex");
        }
    }
    hi.aux_images[Shader::AbiV2::ReadyAuxSlotHull][0] = 42;
    hi.aux_images[Shader::AbiV2::ReadyAuxSlotDomain][3] = 77;
    hi.aux_samplers[Shader::AbiV2::ReadyAuxSlotGeometry][7] = 19;
    Check(hi.CanHostPrep(true), "populated aux indices keep CanHostPrep");

    Check(GVK::MultiRowPtr(0) == nullptr, "MultiRowPtr is null without device");
    Check(GVK::MultiVerifyRowPtr(0) == nullptr, "MultiVerifyRowPtr is null without device");
    Check(GVK::MultiVerifyRowsBaseBda() == 0, "MultiVerifyRowsBaseBda is 0 without device");
    GVK::FlushMultiRows(0, 1);
    GVK::FlushMultiVerifyRows(0, 1);

    Check(Shader::AbiV2::ReadyGpuRowExtOffset(true) ==
              sizeof(Shader::AbiV2::ReadyGpuMultiDrawRow),
          "multistage ext offset matches ReadyGpuMultiDrawRow size");
    Check(Shader::AbiV2::ReadyGpuRowBytes(true, true) ==
              sizeof(Shader::AbiV2::ReadyGpuMultiDrawRow) + sizeof(Shader::AbiV2::ReadyFlatExtArgs),
          "multistage nested_srt row bytes include ReadyFlatExtArgs");
}

void TestMixedHooksGapDrawAndRewind() {
    GVK::DcbStream ref{};
    ref.shadow.SetDefaults();
    GVK::HookDirectStream hd{};
    std::array<u32, 32> dcb{};
    const u64 begin = reinterpret_cast<u64>(dcb.data());
    const u64 end = begin + dcb.size() * 4;
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = begin;

    // 1. Hooked SetContextReg at offset 0 (3 dwords): 0xA00D = 0x00020002
    dcb[0] = 0xC0016900u; // SetContextReg, 2 body dwords
    dcb[1] = 0xA00Du - 0xA000u;
    dcb[2] = 0x00020002u;
    GVK::HookDirectWriteReg(hd, begin, end, begin, 12u, 0xA00Du, 0x00020002u, &ref, 1);
    ref.shadow.reg_array[0xA00Du] = 0x00020002u;
    ref.MarkKnown(0xA00Du, 1);

    // 2. Unhooked gap SetContextReg at offset 3 (3 dwords): 0xA08Eu = 0x0000000Fu
    //    plus unhooked DrawIndexAuto at offset 6 (3 dwords)
    dcb[3] = 0xC0016900u;
    dcb[4] = 0xA08Eu - 0xA000u;
    dcb[5] = 0x0000000Fu;
    dcb[6] = 0xC0012D00u; // DrawIndexAuto, 2 body dwords
    dcb[7] = 24u;
    dcb[8] = 2u;
    ref.shadow.reg_array[0xA08Eu] = 0x0000000Fu;
    ref.MarkKnown(0xA08Eu, 1);
    ref.shadow.reg_array[BbCp::Reg::VgtNumIndices] = 24u;
    ref.shadow.reg_array[BbCp::Reg::VgtDrawInitiator] = 2u;
    ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
    ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);

    const u64 after_draw = begin + 9u * 4u;
    ref.walk_cursor = after_draw;
    Check(GVK::VerifyHookDirectAgainstStream(hd, ref, begin, end, after_draw, true),
          "mixed hook + unhooked DrawIndexAuto gap verifies with 0 mismatches");
    Check(hd.expected_next_cmdptr == after_draw, "cursor tracks after gap + draw");

    // 3. Buffer rewind (cmdptr < expected_next_cmdptr) with stale earlier packet at offset 0
    dcb[2] = 0x00400040u;
    const u64 rewind_ptr = begin + 3u * 4u;
    ref.walk_cursor = rewind_ptr;
    Check(GVK::VerifyHookDirectAgainstStream(hd, ref, begin, end, rewind_ptr, false),
          "rewind does not re-walk stale [begin, rewind_ptr) packets");
    Check(hd.expected_next_cmdptr == rewind_ptr, "rewind sets expected_next_cmdptr = rewind_ptr");
}

void TestPrepBarrierNarrowAndLookahead() {
    // 1. PrepTransferTracker & MakePrepBeforeBarrier (P1: BB_GAME_VK_PREP_BARRIER_NARROW).
    {
        GVK::PrepTransferTracker tracker;
        Check(!tracker.IsDirty(), "tracker starts clean");
        Check(tracker.Consume(false), "narrow=off always requests transfer barrier");
        Check(!tracker.Consume(true), "narrow=on skips transfer barrier when clean");

        tracker.Note();
        Check(tracker.IsDirty(), "Note() sets dirty flag");
        Check(tracker.Consume(true), "narrow=on requests transfer barrier once when dirty");
        Check(!tracker.IsDirty(), "Consume(true) clears dirty flag");
        Check(!tracker.Consume(true), "second Consume(true) skips transfer barrier");

        tracker.Note();
        tracker.Clear();
        Check(!tracker.IsDirty(), "Clear() resets dirty flag (e.g. FlushBarriers)");
        Check(!tracker.Consume(true), "Consume(true) after Clear() skips transfer barrier");

        const vk::MemoryBarrier2 narrow_b = GVK::MakePrepBeforeBarrier(false);
        Check((narrow_b.srcStageMask & vk::PipelineStageFlagBits2::eTransfer) ==
                  vk::PipelineStageFlags2{},
              "narrow before-barrier omits eTransfer");
        Check((narrow_b.srcStageMask & vk::PipelineStageFlagBits2::eComputeShader) !=
                  vk::PipelineStageFlags2{},
              "narrow before-barrier keeps eComputeShader");
        Check((narrow_b.srcAccessMask & vk::AccessFlagBits2::eTransferWrite) ==
                  vk::AccessFlags2{},
              "narrow before-barrier omits eTransferWrite");

        const vk::MemoryBarrier2 full_b = GVK::MakePrepBeforeBarrier(true);
        Check((full_b.srcStageMask & vk::PipelineStageFlagBits2::eTransfer) !=
                  vk::PipelineStageFlags2{},
              "dirty before-barrier includes eTransfer");
        Check((full_b.srcAccessMask & vk::AccessFlagBits2::eTransferWrite) !=
                  vk::AccessFlags2{},
              "dirty before-barrier includes eTransferWrite");
    }

    // 2. Lookahead chunk collection + PrepChunkPool filtering (P2: BB_GAME_VK_DIRECT_PREDISPATCH_LOOKAHEAD).
    {
        GVK::PrepChunkPool pool;
        pool.Initialize();
        std::vector<GVK::PendingPrepChunk> lookahead;
        // Without device initialization, CollectPublishedPrepChunks is a safe no-op.
        GVK::CollectPublishedPrepChunks(pool, lookahead);
        Check(lookahead.empty(), "CollectPublishedPrepChunks is empty when no spans published");

        u32 first_a = 0;
        u32 first_b = 0;
        Check(pool.Reserve(16, first_a) && pool.Reserve(16, first_b), "reserve two chunks");
        const u32 ca = first_a / GVK::kPrepChunkSlots;
        const u32 cb = first_b / GVK::kPrepChunkSlots;
        const vk::DescriptorSet ds{};
        // Chunk A is validly host-prepped; Chunk B is stale (needs GPU prep dispatch).
        {
            std::scoped_lock lk{pool.LockFor(ca)};
            pool.chunks[ca].dispatched_table_epoch = 5;
            pool.chunks[ca].dispatched_invalidation_epoch = 2;
            pool.chunks[ca].dispatched_ready_set = ds;
            pool.chunks[ca].host_resolve_snapshot = 10;
            pool.chunks[ca].host_prepped.store(true, std::memory_order_relaxed);
            pool.chunks[ca].host_prep_seq.store(2, std::memory_order_release);
        }
        {
            std::scoped_lock lk{pool.LockFor(cb)};
            pool.chunks[cb].dispatched_table_epoch = 4; // stale epoch
            pool.chunks[cb].dispatched_invalidation_epoch = 2;
            pool.chunks[cb].dispatched_ready_set = ds;
            pool.chunks[cb].host_resolve_snapshot = 10;
            pool.chunks[cb].host_prepped.store(true, std::memory_order_relaxed);
            pool.chunks[cb].host_prep_seq.store(2, std::memory_order_release);
        }
        {
            std::scoped_lock lk{pool.LockFor(ca)};
            Check(!GVK::PrepChunkPool::NeedsDispatchLocked(pool.chunks[ca], 5, 2, ds, 10),
                  "lookahead skips validly host-prepped chunk");
        }
        {
            std::scoped_lock lk{pool.LockFor(cb)};
            Check(GVK::PrepChunkPool::NeedsDispatchLocked(pool.chunks[cb], 5, 2, ds, 10),
                  "lookahead selects stale chunk for GPU prep");
            pool.chunks[cb].host_prepped.store(false, std::memory_order_relaxed);
            pool.chunks[cb].dispatched_table_epoch = 5;
            pool.chunks[cb].dispatched_invalidation_epoch = 2;
            pool.chunks[cb].dispatched_ready_set = ds;
            pool.chunks[cb].dispatched_tick.store(99, std::memory_order_release);
            Check(!GVK::PrepChunkPool::NeedsDispatchLocked(pool.chunks[cb], 5, 2, ds, 10),
                  "after lookahead dispatch, future batch sees chunk as already dispatched");
        }
        pool.Discard(first_a, 16);
        pool.Discard(first_b, 16);
        pool.RetireUpTo(99);
    }
}

void TestExecHashExt() {
    Check(!GVK::ExecHashExtEnabled(), "BB_GAME_VK_DIRECT_EXEC_HASH_EXT defaults to off");

    Gcn::Regs a;
    a.SetDefaults();
    a.stage_enable.raw = Gcn::ShaderStageEnable::VgtStages::Vs;
    a.vs_program.address = 0x10;
    a.ps_program.address = 0x20;
    a.color_shader_mask.raw = 0xF;
    a.color_control.mode = Gcn::ColorControl::OperationMode::Disable;
    a.color_target_mask.raw = 0xF;

    Gcn::Regs b;
    std::memcpy(&b, &a, sizeof(b));
    b.color_target_mask.raw = 0xDEADBEEFu;

    const u32 prim = u32(Gcn::PrimitiveType::TriangleList);
    Check(GVK::HashGamePipelineStaticState(a, prim, true, true, false) !=
              GVK::HashGamePipelineStaticState(b, prim, true, true, false),
          "exec_hash_ext=0 still hashes color_target_mask when color is disabled");
    Check(GVK::HashGamePipelineStaticState(a, prim, true, true, true) ==
              GVK::HashGamePipelineStaticState(b, prim, true, true, true),
          "exec_hash_ext=1 ignores color_target_mask when color_control.mode == Disable");
}

void TestStage5DynamicStateHashesMixedWordsAndSpanOcclusion() {
    // 1. Span occlusion packet classification (ZPASS_DONE / PIXEL_PIPE_STAT_DUMP):
    const std::array<u32, 3> zpass_valid{
        BbCp::EventWrite::ZpassDone | (BbCp::EventWrite::IndexZpassDone << 8),
        0x12340000u,
        0x00000001u,
    };
    const std::array<u32, 3> zpass_null{
        BbCp::EventWrite::ZpassDone | (BbCp::EventWrite::IndexZpassDone << 8),
        0u,
        0u,
    };
    u64 decoded_va = 0;
    Check(GVK::IsOcclusionEventWrite(zpass_valid.data(), 3, &decoded_va) &&
              decoded_va == 0x112340000ull,
          "ZPASS_DONE decodes its 48-bit counter address");
    Check(!GVK::IsOcclusionEventWrite(zpass_null.data(), 3),
          "ZPASS_DONE with null address is rejected");
    Check(GVK::BreaksSpan(BbCp::Op::EventWrite, zpass_valid.data(), 3, false),
          "ZPASS_DONE breaks a span when allow_occlusion_in_span is false");
    Check(!GVK::BreaksSpan(BbCp::Op::EventWrite, zpass_valid.data(), 3, true),
          "ZPASS_DONE stays inside a span when allow_occlusion_in_span is true");

    GVK::DcbStream stream;
    stream.shadow.SetDefaults();
    Check(!GVK::BreaksSpanForStream(stream, BbCp::Op::EventWrite, zpass_valid.data(), 3, false,
                                    false, false, false, true, true),
          "BreaksSpanForStream keeps valid ZPASS_DONE inside a continuing span");
    Check(GVK::BreaksSpanForStream(stream, BbCp::Op::EventWrite, zpass_null.data(), 3, false,
                                   false, false, false, true, true),
          "BreaksSpanForStream still breaks on a malformed null-VA ZPASS_DONE");

    // 2. Dynamic topology override: intra-class TriangleList <-> TriangleStrip keeps static hash
    //    invariant while updating dynamic hash!
    GVK::SetDynamicTopologyOverrideForTest(1);
    {
        Gcn::Regs r_list{};
        r_list.SetDefaults();
        r_list.primitive_type = Gcn::PrimitiveType::TriangleList;
        Gcn::Regs r_strip = r_list;
        r_strip.primitive_type = Gcn::PrimitiveType::TriangleStrip;
        Gcn::Regs r_line = r_list;
        r_line.primitive_type = Gcn::PrimitiveType::LineList;

        const u64 s_list =
            GVK::HashGamePipelineStaticState(r_list, u32(r_list.primitive_type));
        const u64 s_strip =
            GVK::HashGamePipelineStaticState(r_strip, u32(r_strip.primitive_type));
        const u64 s_line =
            GVK::HashGamePipelineStaticState(r_line, u32(r_line.primitive_type));
        Check(s_list == s_strip,
              "intra-class TriangleList and TriangleStrip share one static pipeline hash");
        Check(s_list != s_line,
              "cross-class TriangleList and LineList produce distinct static pipeline hashes");
        Check(GVK::HashDynamicBaseState(r_list) != GVK::HashDynamicBaseState(r_strip),
              "dynamic base hash distinguishes TriangleList from TriangleStrip");
    }
    GVK::SetDynamicTopologyOverrideForTest(-1);

    // 3. Dynamic CB_TARGET_MASK under TmaskInPassActive (SetTmaskInPassSupported(true)):
    GVK::SetTmaskInPassSupported(true);
    if (GVK::TmaskInPassActive()) {
        Gcn::Regs a{};
        a.SetDefaults();
        a.ps_program.user_data[0] = 1u;
        a.reg_array[0x2C08] = 0x1000u; // non-null PS
        for (u32 i = 0; i < 6; ++i) {
            a.color_buffers[i].base_address = 0x10000u + i * 0x1000u;
            a.color_buffers[i].info.format = 10u; // Format8_8_8_8
        }
        a.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
        a.color_target_mask.raw = 0x000000FFu; // 2 targets active (< 5)

        Gcn::Regs b = a;
        b.color_target_mask.raw = 0x00000000u; // 0 targets active (occlusion box draw!)

        Gcn::Regs c = a;
        c.color_target_mask.raw = 0x00FFFFF0u; // 5 targets active (>= 5 motion threshold!)

        const u32 prim = u32(Gcn::PrimitiveType::TriangleList);
        Check(GVK::HashGamePipelineStaticState(a, prim) ==
                  GVK::HashGamePipelineStaticState(b, prim),
              "CB_TARGET_MASK 0xFF -> 0x00 keeps static pipeline hash invariant under TMASK_IN_PASS");
        Check(GVK::HashGamePipelineStaticState(a, prim) !=
                  GVK::HashGamePipelineStaticState(c, prim),
              "crossing the 5-MRT motion threshold changes the static pipeline hash");
        Check(GVK::HashDynamicBaseState(a) != GVK::HashDynamicBaseState(b),
              "CB_TARGET_MASK 0xFF -> 0x00 moves the dynamic base hash under TMASK_IN_PASS");
        Check(GVK::HashInheritedPassState(a) == GVK::HashInheritedPassState(b),
              "inherited pass state ignores CB_TARGET_MASK=0 toggle under TMASK_IN_PASS");

        GVK::PipelineRegSnapshot snap{};
        GVK::CapturePipelineRegSnapshot(a, snap);
        GVK::DcbStream s_tmask{};
        s_tmask.shadow = b;
        s_tmask.MarkKnown(0xA08E, 1, nullptr, false, true, false);
        Check(GVK::SnapshotMatchesWrittenStatics(snap, s_tmask, /*no_color_exports=*/false),
              "SnapshotMatchesWrittenStatics accepts CB_TARGET_MASK=0 against 2-MRT snapshot");
    }
    GVK::SetTmaskInPassSupported(false);

    // 4. Mixed-word MarkKnown with caller_tracks_static_dirty=true (PA_SU_SC_MODE_CNTL 0xA205):
    GVK::DcbStream mixed{};
    mixed.shadow.SetDefaults();
    mixed.MarkKnown(0xA205, 1, nullptr, true, false, false); // 1st write marks static
    Check((mixed.dirty_flags & GVK::DirtyFlags::kStaticRegs) != 0u,
          "first write to unknown PA_SU_SC_MODE_CNTL sets kStaticRegs");
    mixed.dirty_flags = GVK::DirtyFlags::kNone;
    mixed.MarkKnown(0xA205, 1, nullptr, true, false, false); // 2nd write with only dynamic bits changed
    Check(mixed.dirty_flags == GVK::DirtyFlags::kDynamicRegs,
          "subsequent dynamic-only write to PA_SU_SC_MODE_CNTL leaves kStaticRegs clear");
}

void TestPreambleGuardRollbackMonotonicity() {
    Gcn::Regs regs{};
    regs.SetDefaults();
    const u32 orig_val = regs.reg_array[0xA200u];
    const u32 mutated_val = orig_val ^ 0x1234u;
    u64 reg_gen = 100ull;
    const std::vector<std::pair<u32, u32>> delta = {{0xA200u, mutated_val}};

    {
        GVK::PreambleGuard guard{reg_gen, regs, delta, /*track_gen=*/true};
        Check(regs.reg_array[0xA200u] == mutated_val, "preamble guard applies delta");
        Check(reg_gen == 101ull, "preamble guard bumps reg_gen on mutation");
    }
    Check(regs.reg_array[0xA200u] == orig_val, "preamble guard rolls back reg on reject");
    Check(reg_gen == 102ull, "preamble guard keeps reg_gen strictly monotonic on rollback (no ABA)");

    {
        GVK::PreambleGuard guard{reg_gen, regs, delta, /*track_gen=*/true};
        Check(reg_gen == 103ull, "next mutation uses fresh reg_gen");
        guard.committed = true;
    }
    Check(regs.reg_array[0xA200u] == mutated_val, "committed preamble guard keeps reg");
    Check(reg_gen == 103ull, "committed preamble guard does not bump reg_gen again");
}

void TestStreamElidedTrackerClearStatePreservesCsDeltas() {
    GVK::StreamElidedTracker tracker{};
    constexpr u64 kBegin = 0x10000ull;

    GVK::SpanDeltaTracker* d0 = tracker.PreparePacket(kBegin, kBegin);
    Check(d0 != nullptr, "PreparePacket returns tracker");
    d0->Write(0x2E00u, 0xDEADBEEFu);
    d0->Write(0xA200u, 0xCAFEBABEu);
    tracker.AdvanceEnd(kBegin, 16u);

    // Seal before CLEAR_STATE so NoteClearState() does not wipe prior compute SH deltas.
    tracker.Seal();
    GVK::SpanDeltaTracker* d1 = tracker.PreparePacket(kBegin + 16u, kBegin);
    Check(d1 != nullptr, "PreparePacket after Seal returns tracker");
    tracker.NoteClearState();
    tracker.AdvanceEnd(kBegin + 16u, 8u);
    tracker.Seal();

    Check(tracker.sealed.size() == 2u, "CLEAR_STATE produces a separate sealed elided segment");
    if (tracker.sealed.size() == 2u) {
        const auto& cs_seg = tracker.sealed[0].seg;
        const auto& clr_seg = tracker.sealed[1].seg;
        Check(!cs_seg.has_clear_state, "preceding segment does not have clear_state");
        Check(cs_seg.dwords == 4u, "preceding segment covers 16 bytes");
        Check(cs_seg.cs_deltas.size() == 1u && cs_seg.cs_deltas[0].cs_word == 0u &&
                  cs_seg.cs_deltas[0].value == 0xDEADBEEFu,
              "preceding compute SH delta is preserved across CLEAR_STATE");
        Check(clr_seg.has_clear_state, "CLEAR_STATE segment has has_clear_state == true");
        Check(clr_seg.dwords == 2u, "CLEAR_STATE segment covers 8 bytes");
        Check(clr_seg.cs_deltas.empty() && clr_seg.reg_deltas.empty(),
              "CLEAR_STATE segment has empty deltas");
    }
}

int main() {
    // GetMode caches the first read: make sure these hooks are tested in the default-off state.
#if defined(_WIN32)
    _putenv_s("BB_GAME_VK_DIRECT", "0");
    _putenv_s("BB_SCHED_CLEAR_NORM", "1");
#else
    setenv("BB_GAME_VK_DIRECT", "0", 1);
    // ClearNormalization caches its first read: exercise its default-on form.
    setenv("BB_SCHED_CLEAR_NORM", "1", 1);
#endif
    TestStaticHashes();
    TestModuleInputsInStaticHash();
    TestHashesIndependentOfTargetAddresses();
    TestFormatsMatchKey();
    TestFormatsSafeOnCorruptState();
    TestKnownState();
    TestPipelineRegSnapshot();
    TestDirectory();
    TestDirectoryFetchKey();
    TestDirectoryMotionKey();
    TestDirectoryWitnessKey();
    TestDirectoryProgramWitness();
    TestDirectoryAdaptiveRefreshGeneration();
    TestDirectoryMultiVariant();
    TestPlanIdSentinel();
    TestSpanSlotChunks();
    TestDynamicBaseHashIgnoresInactiveState();
    TestSpanDeltaTracker();
    TestSpanDeltaTrackerFastFinalize();
    TestDcbStreamSeedVersion();
    TestGranularSeedAndDrawCache();
    TestDrawCacheOptAndTwoWayResCache();
    TestTargetHintFlagTracking();
    TestDcbStreamsInterleave();
    TestPacketClassification();
    TestBreaksSpanForStream();
    TestBreaksSpanNonBreakingOps();
    TestBreaksSpanDmaDataAndDbCountControl();
    TestCoalesceSlotChunks();
    TestDescribeHashDiffIgnoresInactiveDepthBounds();
    TestSpanPacketHashing();
    TestIncrementalPacketHash();
    TestDirectoryUpgradeIneligible();
    TestDirectoryBoundedSnapshotRefresh();
    TestDirectoryDominanceAndDynamicRefresh();
    TestDcbStreamPreserveShadowOnRollover();
    TestPrepChunkPool();
    TestPrepChunkPoolActiveRetire();
    TestPrepPoolPreDispatchLifetime();
    TestSlotListSegmentRing();
    TestCpuDeckOptPack();
    TestIndexRangeTracking();
    TestDrawIndexOffset2();
    TestSpanIndexRangeBytes();
    TestSubmitRangeIntersection();
    TestDepthMaskFormats();
    TestDepthOnlyFmtAllowAllMasked();
    TestPrepArenaWithoutDevice();
    TestHashPacketDwordsAssociativity();
    TestBreaksSpanSmartPassFiltering();
    TestBreaksSpanDbCtlFilter();
    TestNormalizeOpenRenderState();
    TestOpenPassClearNormMatchesLaterDraw();
    TestRecorderHooksWithoutDevice();
    TestRangeSkipSubmitList();
    TestBuildHwVertexInput();
    TestHwVbCacheAndInPlaceRanges();
    TestResCacheEpochInvalidation();
    TestPipeMemoGenerationInvalidation();
    TestZeroAbCountersSnapshotAndReset();
    TestMultistagePrepInputAndDirectory();
    TestGpuVbIbRangeAndTables();
    TestStaticsExtMasking();
    TestWitnessExtNoFetch();
    TestHostPrepV2ChunkIsolation();
    TestExecHashExt();
    TestHostPrepMultiAuxIndicesAndOffsets();
    TestMixedHooksGapDrawAndRewind();
    TestPrepBarrierNarrowAndLookahead();
    TestStage5DynamicStateHashesMixedWordsAndSpanOcclusion();
    TestPreambleGuardRollbackMonotonicity();
    TestStreamElidedTrackerClearStatePreservesCsDeltas();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("game vk recorder: all checks passed\n");
    return EXIT_SUCCESS;
}
