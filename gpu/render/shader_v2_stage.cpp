// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: the stage info a module is built from (fetch attributes, prologue and
// epilogue state; the fragment entry VGPRs and interpolation slots) and the draw-state gate a
// vertex/fragment pair must pass before its modules are bound. The statistics, allow/deny lists,
// plan check and SPIR-V generation the stage info feeds are in shader_v2.cpp.

#include <array>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

#include "common/hash.h"
#include "gcn/formats.h"
#include "gcn/regs_raster.h"
#include "render/shader_v2.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"
#include "shader/specialization.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"
#include "shim/bbport_contributors.h"

// The v2 SPIR-V header magic is derived from the contributor table (spirv_generate.cpp and
// pipeline_store_v2.cpp). Keep the compile-time digests in step with the table.
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedA) ==
                  BbContributors::kExpectedDigestA,
              "contributor table digest A changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedB) ==
                  BbContributors::kExpectedDigestB,
              "contributor table digest B changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedC) ==
                  BbContributors::kExpectedDigestC,
              "contributor table digest C changed: recompute all four digests");
static_assert(BbContributors::ComputeContributorDigest(BbContributors::kDigestSeedD) ==
                  BbContributors::kExpectedDigestD,
              "contributor table digest D changed: recompute all four digests");

namespace Vulkan::ShaderV2 {

namespace {

bool NeedsUnormFixup(const Shader::Profile& profile, const Shader::PsColorBuffer& color) {
    using ::Gcn::DataFormat;
    using ::Gcn::NumberFormat;
    const auto format = color.num_format;
    return profile.needs_unorm_fixup &&
           (format == NumberFormat::Unorm || format == NumberFormat::Snorm ||
            format == NumberFormat::Srgb) &&
           (color.data_format == DataFormat::Format8 || color.data_format == DataFormat::Format8_8 ||
            color.data_format == DataFormat::Format8_8_8_8);
}

} // namespace

bool BuildVertexStageInfo(const Shader::Info& info, const Shader::RuntimeInfo& runtime,
                          const Shader::Profile& profile,
                          const Gcn::VsOutputControl& output_control,
                          GcnV2::Spirv::VertexStageInfo& out, std::string& reason) {
    if (info.hw_stage != Shader::HwStage::Vertex ||
        info.sw_stage != Shader::SwStage::Vertex || runtime.sw_stage != Shader::SwStage::Vertex) {
        reason = "vs_stage";
        return false;
    }
    const auto& vs = runtime.hw.vs;
    out.depth_negative_one_to_one = vs.emulate_depth_negative_one_to_one;
    out.clip_disabled = vs.clip_disable;
    out.max_viewport_width = profile.max_viewport_width;
    out.max_viewport_height = profile.max_viewport_height;
    out.motion_vectors = vs.motion_vectors;
    if (out.motion_vectors) {
        // The module bakes the session's motion buffers into its buffer device addresses (the
        // old backend's EmitVertexMotion does the same), so a draw with motion selected must
        // have them. A missing address would otherwise produce a module that cannot store.
        out.motion_params_address = Shader::MotionVectors::params_address;
        out.motion_positions_address = Shader::MotionVectors::positions_address;
        if (out.motion_params_address == 0 || out.motion_positions_address == 0) {
            reason = "vs_motion_address";
            return false;
        }
        // The two motion varyings occupy every component of locations CurrentLocation and
        // PreviousLocation. A program that also exports a parameter there would write the same
        // output twice; the draw keeps the old module instead.
        for (u32 i = 0; i < 2; ++i) {
            if (info.stores.GetAny(
                    Shader::IR::Attribute(u32(Shader::IR::Attribute::Param0) +
                                          Shader::MotionVectors::CurrentLocation + i))) {
                reason = "vs_motion_param";
                return false;
            }
        }
    }
    // POS1..3 carry draw state, not program state: the same EXP target means the point size, a
    // layer or a distance depending on PA_CL_VS_OUT_CNTL. Passing the draw's map lets the
    // module export those components instead of being refused (export_target).
    out.exports = GcnV2::Spirv::VertexExportMapFromControl(output_control);
    if (profile.needs_clip_distance_emulation) {
        // A host without clip distances cannot take the built-in this module would write; the
        // old path lowers the distances to fragment inputs instead (pipeline_key
        // NeedsClipDistanceEmulation). Refusing here keeps such a module from being created at
        // all, rather than only from being paired.
        for (const auto& position : out.exports.position) {
            for (const auto& slot : position) {
                if (slot.output == GcnV2::Spirv::ExportOutput::ClipDistance) {
                    reason = "vs_clip_emulation";
                    return false;
                }
            }
        }
    }
    out.num_input_vgprs = runtime.props.num_input_vgprs;
    if (out.num_input_vgprs > 3) {
        // The old prologue writes v0 and then v1..v3; a larger count would leave undefined
        // values the old module does write.
        reason = "vs_input_vgprs";
        return false;
    }
    out.step_rate_0 = runtime.sw.vs.step_rate_0;
    out.step_rate_1 = runtime.sw.vs.step_rate_1;
    // The user data SGPRs the driver uses for an indirect draw's base vertex/instance; the old
    // prologue replaces them with the Vulkan draw parameters (translate.cpp EmitPrologue).
    const auto user_data_reg = [&info](u16 sgpr_offset) -> s8 {
        static constexpr std::array StageUserDataBase{0u, 0x4cu, 0u, 0xccu, 0u, 0x14cu};
        if (sgpr_offset == 0) {
            return -1;
        }
        const u32 reg = sgpr_offset - StageUserDataBase[u32(info.hw_stage)];
        if (reg >= Shader::NUM_USER_DATA_REGS) {
            return -1;
        }
        return s8(reg);
    };
    const s8 base_vertex_sgpr = user_data_reg(runtime.sw.vs.vertex_sgpr_offset);
    const s8 base_instance_sgpr = user_data_reg(runtime.sw.vs.instance_sgpr_offset);
    const Shader::Gcn::FetchShaderData* fetch =
        info.has_fetch_shader ? Shader::Gcn::ParseFetchShaderRef(info) : nullptr;
    if (info.has_fetch_shader && fetch == nullptr) {
        reason = "fetch_parse";
        return false;
    }
    if (fetch != nullptr) {
        // The old prologue asserts when the fetch shader adds a base vertex/instance from a
        // different SGPR; such a draw has no equivalent prologue value, so it is refused.
        if (base_vertex_sgpr != -1 && fetch->vertex_offset_sgpr != -1 &&
            fetch->vertex_offset_sgpr != base_vertex_sgpr) {
            reason = "fetch_base_vertex";
            return false;
        }
        if (base_instance_sgpr != -1 && fetch->instance_offset_sgpr != -1 &&
            fetch->instance_offset_sgpr != base_instance_sgpr) {
            reason = "fetch_base_instance";
            return false;
        }
        for (const auto& attrib : fetch->attributes) {
            if (attrib.semantic >= 32) {
                // The old backend asserts this: the semantic is the Vulkan input location and a
                // vertex module cannot declare more than the guaranteed 32.
                reason = "vs_attr_location";
                return false;
            }
            const auto sharp = attrib.GetSharp(info);
            const auto conversion = sharp.GetNumberConversion();
            if (conversion == Gcn::NumberConversion::SrgbToNorm) {
                // The old backend decodes sRGB with a pow(); the v2 component conversion has no
                // such form, and an sRGB vertex attribute is not a V# number format the remap
                // produces. Refuse instead of binding a module with different values.
                reason = "vs_attr_srgb";
                return false;
            }
            for (const auto& existing : out.attributes) {
                if (existing.location == attrib.semantic &&
                    existing.number_format != sharp.GetNumberFmt()) {
                    reason = "vs_attr_type";
                    return false;
                }
            }
            out.attributes.push_back({
                .location = attrib.semantic,
                .dest_vgpr = attrib.dest_vgpr,
                .number_format = sharp.GetNumberFmt(),
                .number_conversion = conversion,
                .swizzle = sharp.DstSelect(),
            });
        }
    }
    out.subtract_base_vertex =
        base_vertex_sgpr != -1 && (fetch == nullptr || fetch->vertex_offset_sgpr == -1);
    out.subtract_base_instance =
        base_instance_sgpr != -1 && (fetch == nullptr || fetch->instance_offset_sgpr == -1);
    out.base_vertex_sgpr = base_vertex_sgpr != -1 ? u32(base_vertex_sgpr) : GcnV2::Spirv::VertexStageInfo::NoSgpr;
    out.base_instance_sgpr =
        base_instance_sgpr != -1 ? u32(base_instance_sgpr) : GcnV2::Spirv::VertexStageInfo::NoSgpr;
    reason.clear();
    return true;
}

u64 VertexStageHash(const GcnV2::Spirv::VertexStageInfo& info) {
    u64 hash = info.attributes.size();
    for (const auto& attribute : info.attributes) {
        hash = HashCombine(
            hash, u64(attribute.location) | (u64(attribute.dest_vgpr) << 8) |
                      (u64(u32(attribute.number_format)) << 16) |
                      (u64(u32(attribute.number_conversion)) << 24) |
                      (u64(u32(attribute.swizzle.array[0])) << 32) |
                      (u64(u32(attribute.swizzle.array[1])) << 40) |
                      (u64(u32(attribute.swizzle.array[2])) << 48) |
                      (u64(u32(attribute.swizzle.array[3])) << 56));
    }
    hash = HashCombine(hash, u64(info.num_input_vgprs) | (u64(info.step_rate_0) << 32));
    hash = HashCombine(hash, u64(info.step_rate_1) | (u64(info.depth_negative_one_to_one) << 32) |
                                 (u64(info.clip_disabled) << 33) |
                                 (u64(info.subtract_base_vertex) << 34) |
                                 (u64(info.subtract_base_instance) << 35));
    hash = HashCombine(hash, u64(info.base_vertex_sgpr));
    hash = HashCombine(hash, u64(info.base_instance_sgpr));
    hash = HashCombine(hash, u64(info.max_viewport_width) | (u64(info.max_viewport_height) << 32));
    for (const auto& vector : info.exports.position) {
        for (const auto& slot : vector) {
            hash = HashCombine(hash, u64(u32(slot.output)) | (u64(slot.index) << 8));
        }
    }
    // Only a motion module bakes the addresses; leaving the other hashes untouched keeps the
    // modules generated before this field existed valid on disk. A cached motion module from an
    // earlier session must not be reused: its addresses belong to that session's buffers.
    if (info.motion_vectors) {
        hash = HashCombine(hash, u64(1));
        hash = HashCombine(hash, info.motion_params_address);
        hash = HashCombine(hash, info.motion_positions_address);
    }
    return hash;
}

bool BuildFragmentStageInfo(const Shader::Info& info, const Shader::RuntimeInfo& runtime,
                            const Shader::Profile& profile,
                            GcnV2::Spirv::FragmentStageInfo& out, std::string& reason) {
    if (info.hw_stage != Shader::HwStage::Fragment) {
        reason = "fs_stage";
        return false;
    }
    // Bloodborne's display LUT pass (1025x3 1D-array LUT + FrameGeneration::NoteDisplayLut in
    // BindTextures) must stay on the v1 path so both 1DArray sampling and FG LUT capture run.
    if (info.pgm_hash == 0x38d65b32ull) {
        reason = "fs_display_lut";
        return false;
    }
    if (profile.needs_manual_interpolation) {
        // The old fragment module interpolates from the per-vertex attributes by hand (the host
        // has fragment-shader barycentrics but no AMD barycentrics); the v2 module asks the host
        // for the AMD builtins, so the pair would read different values.
        reason = "fs_manual_interp";
        return false;
    }
    if (profile.needs_integer_interpolation_fix) {
        // The old backend nudges truncations of interpolated integers (interpolated_integer_pass)
        // on hosts without fragment-shader barycentrics; v2 has no equivalent pass yet, so those
        // hosts keep the old module rather than flicker.
        reason = "fs_integer_interp";
        return false;
    }
    const auto& fs = runtime.hw.fs;
    if (fs.addr_flags.pos_fixed_pt_ena) {
        // The old prologue writes nothing for the fixed-point position slot either: a program
        // that reads it reads an uninitialized VGPR. Keep such pairs on the old path rather than
        // guess a value the old module does not compute.
        reason = "fs_pos_fixed";
        return false;
    }
    const auto& addr = fs.addr_flags;
    out.persp_sample = addr.persp_sample_ena != 0;
    out.persp_center = addr.persp_center_ena != 0;
    out.persp_centroid = addr.persp_centroid_ena != 0;
    out.persp_pull_model = addr.persp_pull_model_ena != 0;
    out.linear_sample = addr.linear_sample_ena != 0;
    out.linear_center = addr.linear_center_ena != 0;
    out.linear_centroid = addr.linear_centroid_ena != 0;
    out.line_stipple = addr.line_stipple_tex_ena != 0;
    out.pos_x = addr.pos_x_float_ena != 0;
    out.pos_y = addr.pos_y_float_ena != 0;
    out.pos_z = addr.pos_z_float_ena != 0;
    out.pos_w = addr.pos_w_float_ena != 0;
    out.front_face = addr.front_face_ena != 0;
    out.ancillary = addr.ancillary_ena != 0;
    out.sample_coverage = addr.sample_coverage_ena != 0;
    const auto& en = fs.en_flags;
    out.en_pos_x = en.pos_x_float_ena != 0;
    out.en_pos_y = en.pos_y_float_ena != 0;
    out.en_pos_z = en.pos_z_float_ena != 0;
    out.en_pos_w = en.pos_w_float_ena != 0;
    out.en_front_face = en.front_face_ena != 0;
    out.en_ancillary = en.ancillary_ena != 0;
    out.en_sample_coverage = en.sample_coverage_ena != 0;
    out.front_face_all_bits = fs.front_face_all_bits;
    out.num_samples = fs.num_samples;
    out.num_inputs = fs.num_inputs;
    for (u32 i = 0; i < out.inputs.size(); ++i) {
        const auto& input = fs.inputs[i];
        // The location the old module declares the interpolant at is SPI_PS_INPUT_CNTL's
        // OFFSET, not the slot number (backend/spirv/spirv_emit_context.cpp).
        out.inputs[i].location = input.param_index;
        out.inputs[i].default_value = input.default_value;
        out.inputs[i].is_default = input.IsDefault();
        out.inputs[i].is_flat = input.is_flat;
        out.inputs[i].is_passthrough = input.IsPassthrough();
    }
    out.supports_amd = profile.supports_amd_shader_explicit_vertex_parameter;
    out.motion_vectors = fs.motion_vectors;
    reason.clear();
    return true;
}

u64 FragmentStageHash(const GcnV2::Spirv::FragmentStageInfo& info) {
    const auto combine = [](u64 hash, bool value) { return HashCombine(hash, u64(value)); };
    u64 hash = 0;
    hash = combine(hash, info.persp_sample);
    hash = combine(hash, info.persp_center);
    hash = combine(hash, info.persp_centroid);
    hash = combine(hash, info.persp_pull_model);
    hash = combine(hash, info.linear_sample);
    hash = combine(hash, info.linear_center);
    hash = combine(hash, info.linear_centroid);
    hash = combine(hash, info.line_stipple);
    hash = combine(hash, info.pos_x);
    hash = combine(hash, info.pos_y);
    hash = combine(hash, info.pos_z);
    hash = combine(hash, info.pos_w);
    hash = combine(hash, info.front_face);
    hash = combine(hash, info.ancillary);
    hash = combine(hash, info.sample_coverage);
    hash = combine(hash, info.en_pos_x);
    hash = combine(hash, info.en_pos_y);
    hash = combine(hash, info.en_pos_z);
    hash = combine(hash, info.en_pos_w);
    hash = combine(hash, info.en_front_face);
    hash = combine(hash, info.en_ancillary);
    hash = combine(hash, info.en_sample_coverage);
    hash = combine(hash, info.front_face_all_bits);
    hash = combine(hash, info.supports_amd);
    hash = HashCombine(hash, u64(info.num_samples) | (u64(info.num_inputs) << 32));
    for (const auto& input : info.inputs) {
        hash = HashCombine(hash, u64(input.location) | (u64(input.default_value) << 8) |
                                     (u64(input.is_default) << 16) |
                                     (u64(input.is_flat) << 17) |
                                     (u64(input.is_passthrough) << 18));
    }
    if (info.motion_vectors) {
        hash = combine(hash, true);
    }
    return hash;
}

namespace {

/// The vertex-stage part of PairCompatible: what the v2 vertex module models of the draw's
/// vertex state. The same check gates a VS/PS pair and a depth-only pair (a draw with no
/// fragment program), so the two cannot drift apart.
bool VertexStageCompatible(const Shader::RuntimeInfo& vs_runtime, std::string& reason) {
    const auto& v = vs_runtime.hw.vs;
    // The v2 vertex module emits the fetch inputs, the prologue's v0..v3, the old epilogue
    // and the POS1..3 exports the draw's PA_CL_VS_OUT_CNTL maps (point size, layer, viewport
    // index, clip/cull distances). The GCN-only edge/kill/cut flags have no Vulkan output; a
    // draw that actually exported one does not run through the old path either, so dropping
    // them is not observed. Only what v2 still does not model keeps the pair old.
    if (v.user_clip_plane_mask != 0) {
        reason = "vs_clip_planes";
        return false;
    }
    // Draws whose output map exports clip distances on a host without them never reach this
    // gate with a v2 vertex module: BuildVertexStageInfo refuses to build one (the module
    // would write the built-in the old path lowers to fragment inputs). Object motion vectors
    // are part of the module now (EmitVertexMotion), so a motion draw no longer keeps the pair
    // old; BuildVertexStageInfo refuses only when the session's motion buffers are missing.
    reason.clear();
    return true;
}

/// The v2 image/sampler emitter only lowers 2D and 2D-array float sampled images with normalized
/// coordinates; stages whose bound T#/S# require 1D, 1D-array, 3D LUT, MSAA, integer, scaled or
/// unnormalized/software-degamma paths stay on the v1 module.
bool StageImagesCompatible(const Shader::Info& stage, std::string& reason) {
    for (const auto& img_desc : stage.images) {
        if (img_desc.mip_fallback_mode != Shader::MipStorageFallbackMode::None ||
            img_desc.post_op != Shader::SharpFetchPostOp::None) {
            reason = "image_post_op";
            return false;
        }
        const auto tsharp = img_desc.GetSharp(stage);
        if (!tsharp || !tsharp.Valid()) {
            continue;
        }
        const auto view_type = tsharp.GetViewType(img_desc.is_array);
        if (view_type != ::Gcn::ImageType::Color2D &&
            view_type != ::Gcn::ImageType::Color2DArray) {
            reason = "image_dim";
            return false;
        }
        if (::Gcn::IsInteger(tsharp.GetNumberFmt()) ||
            tsharp.GetNumberConversion() != ::Gcn::NumberConversion::None) {
            reason = "image_format";
            return false;
        }
    }
    for (const auto& smp_desc : stage.samplers) {
        const auto ssharp = smp_desc.GetSharp(stage);
        if (!ssharp) {
            continue;
        }
        if (ssharp.force_unnormalized || ssharp.force_degamma) {
            reason = "sampler_state";
            return false;
        }
    }
    return true;
}

} // namespace

bool PairCompatibleVertex(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                          std::string& reason) {
    if (vs.hw_stage != Shader::HwStage::Vertex) {
        reason = "stage";
        return false;
    }
    if (!StageImagesCompatible(vs, reason)) {
        return false;
    }
    return VertexStageCompatible(vs_runtime, reason);
}

bool PairCompatible(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                    const Shader::Info& fs, const Shader::RuntimeInfo& fs_runtime,
                    std::span<const Shader::PsColorBuffer> fs_key_colors,
                    const Shader::Profile& profile, u32 v2_stages,
                    const FragmentInterface& v2_fs_iface, std::string& reason) {
    if (vs.hw_stage != Shader::HwStage::Vertex || fs.hw_stage != Shader::HwStage::Fragment) {
        reason = "stage";
        return false;
    }
    // A mixed pair keeps the old module for the stage the translator refused; that module carries
    // its own vertex fetch, interpolation prologue and epilogues, so only the replaced stage's
    // runtime state constrains the pair.
    const bool v2_vs = (v2_stages & (1u << u32(Shader::SwStage::Vertex))) != 0;
    const bool v2_fs = (v2_stages & (1u << u32(Shader::SwStage::Fragment))) != 0;
    if (!v2_vs && !v2_fs) {
        reason = "no_v2_stage";
        return false;
    }
    if (v2_vs && (!VertexStageCompatible(vs_runtime, reason) || !StageImagesCompatible(vs, reason))) {
        return false;
    }
    if (!v2_fs) {
        reason.clear();
        return true;
    }
    if (!StageImagesCompatible(fs, reason)) {
        return false;
    }
    // Pairs the verify pass showed above max |d| 1 stay on the old module by name until each is
    // understood: 24042a9b/babda34d and 44072322/cfa96da9 diverge by one code (an arithmetic
    // difference the gates2 pass left to its own task; neither is in the heavy Bloodborne scene,
    // so they could not be retested). 8cbc58fa/2eacb983 left this list on 2026-11-09: after the
    // float-mode and interpolation fixes =verify shows 0.013 % of its float history target
    // differing by one half-float step (max 0.000488, the same class as 8747a367/32e47788, which
    // was never refused), not the earlier 12-20 % up to 1.11.
    static constexpr std::array<std::array<u64, 2>, 4> verify_diff_pairs{{
        {0x24042a9bu, 0xbabda34du},
        {0x44072322u, 0xcfa96da9u},
        {0x0b0acf50u, 0xcbbca5dcu},
        {0xb28f5a56u, 0xdda49e89u},
    }};
    // BB_SHADER_V2_PAIR_DIFF=0 lifts the refusal so =verify can retest the pairs.
    static const bool pair_diff_refusal = !bb_env_off("BB_SHADER_V2_PAIR_DIFF");
    for (const auto& pair : verify_diff_pairs) {
        if (pair_diff_refusal && vs.pgm_hash == pair[0] && fs.pgm_hash == pair[1]) {
            reason = "pair_verify_diff";
            return false;
        }
    }
    const auto& f = fs_runtime.hw.fs;
    static const bool refuse_fs_motion = !bb_env_off("BB_V2_REFUSE_FS_MOTION");
    if (f.motion_vectors &&
        (refuse_fs_motion || !vs_runtime.hw.vs.motion_vectors ||
         Shader::MotionVectors::positions_address == 0)) {
        reason = "fs_motion";
        return false;
    }
    if (f.clip_distance_emulation) {
        reason = "fs_clip";
        return false;
    }
    if (f.dual_source_blending) {
        reason = "fs_dual_source";
        return false;
    }
    // The v2 module reproduces the old prologue's SPI_PS_INPUT_ADDR allocations in its entry
    // VGPRs (pos_xyz = FragCoord, pos_w = 1/w, front face, ancillary, sample coverage) and the
    // barycentrics the program's V_INTERP_P2 reads. The fixed-point position slot is the one
    // allocation the old prologue does not write either; such a pair keeps the old module.
    if (f.addr_flags.pos_fixed_pt_ena) {
        reason = "fs_pos_fixed";
        return false;
    }
    if ((f.mrtz_mask & 0xE) != 0) {
        reason = "fs_mrtz";
        return false;
    }
    if ((f.mrtz_mask & 1) != 0 && f.z_export_format != ::Gcn::ShaderExportFormat::ABGR_32) {
        reason = "fs_depth_format";
        return false;
    }
    // The module reads its VINTRP attributes at the location of the SPI_PS_INPUT_CNTL slot
    // (the old backend's OFFSET); a module built for another slot layout does not name the same
    // vertex output. A preloaded program's Info stores only its persistent prefix, so its
    // `loads` mask is empty: the module's own input list is what has to be checked here.
    for (u32 i = 0; i < 32; ++i) {
        if ((v2_fs_iface.inputs & (1u << i)) == 0) {
            continue;
        }
        if (i >= f.num_inputs) {
            reason = "fs_input_slot";
            return false;
        }
        const auto& input = f.inputs[i];
        if (v2_fs_iface.locations[i] != input.param_index) {
            reason = "fs_input_location";
            return false;
        }
        // Only an attribute the old module loads is one it declares; an attribute it does not
        // read needs no qualifier here. A preloaded program's Info is its persistent prefix
        // only, so its mask and qualifiers are empty together.
        //
        // The module reproduces every qualifier the old backend can declare for a slot: P2's
        // barycentric kind (smooth or no-perspective, with the centroid/sample auxiliary) and
        // MOV's flat value. A form the emitter cannot name (a non-flat per-vertex MOV, an
        // unmapped source VGPR, a MOV default slot, P2 and MOV on one slot) never produces a
        // module, so the pair is already refused with that module reason and no qualifier list
        // is needed here.
    }
    for (u32 cb = 0; cb < fs_runtime.hw.fs.color_buffers.size(); ++cb) {
        if ((fs.mrt_mask & (1u << cb)) == 0) {
            continue;
        }
        if (cb >= fs_key_colors.size()) {
            reason = "fs_color_key";
            return false;
        }
        const auto& color = fs_runtime.hw.fs.color_buffers[cb];
        // An export format of Zero (the SPI_SHADER_COL_FORMAT nibble) means the draw drops this
        // target's export, as the old frontend does. That is accepted only for the dummy V# such
        // a draw carries (an invalid data format: the renderer makes a placeholder image, no
        // attachment is written); a zero format over a real V# would leave the module storing
        // its previous (undefined) output value into a live attachment, so it stays refused.
        // The format comes from the pipeline key: the runtime info's copy is normalized away on
        // hosts without the unorm fixup (RuntimeInfo::NormalizeColorBuffers).
        if (color.export_format == ::Gcn::ShaderExportFormat::Zero) {
            if (fs_key_colors[cb].data_format == ::Gcn::DataFormat::FormatInvalid) {
                continue;
            }
            reason = "fs_color_zero_target";
            return false;
        }
        // The module writes float components: uncompressed 32-bit layouts, and the compressed
        // 16-bit targets whose pair is unpacked by the format the draw selects (a specialization
        // constant, spirv_memory.cpp UnpackColor16). The integer 16-bit targets keep integer
        // attachment types the module's float outputs do not model. The gate cannot see whether
        // an instruction is compressed (that is instruction state), so an uncompressed export
        // with a 16-bit format is admitted too; the module then writes nothing, as the old
        // BB_SPEC_CONST path does.
        switch (color.export_format) {
        case ::Gcn::ShaderExportFormat::ABGR_32:
        case ::Gcn::ShaderExportFormat::R_32:
        case ::Gcn::ShaderExportFormat::GR_32:
        case ::Gcn::ShaderExportFormat::AR_32:
        case ::Gcn::ShaderExportFormat::ABGR_FP16:
        case ::Gcn::ShaderExportFormat::ABGR_UNORM16:
        case ::Gcn::ShaderExportFormat::ABGR_SNORM16:
            break;
        default:
            // One line per (program, format) the gate does not model, bounded: the reason alone
            // does not say whether the target is an integer 16-bit one or a disabled export.
            {
                static std::mutex color_mutex;
                static std::set<std::tuple<u64, u32, u32, u32>> color_seen;
                std::scoped_lock color_lock{color_mutex};
                const auto key = std::tuple<u64, u32, u32, u32>{
                    fs.pgm_hash, u32(color.export_format), u32(color.data_format),
                    u32(color.num_format)};
                if (color_seen.size() < 24 && color_seen.insert(key).second) {
                    std::printf("V2 off: color format: ps %016llx export %u data %u number %u\n",
                                static_cast<unsigned long long>(fs.pgm_hash),
                                u32(color.export_format), u32(color.data_format),
                                u32(color.num_format));
                }
            }
            reason = "fs_color_format";
            return false;
        }
        if (color.num_conversion != ::Gcn::NumberConversion::None) {
            reason = "fs_color_convert";
            return false;
        }
        // The component order is draw state: the module selects each destination from the
        // pipeline key's swizzle (specialization constants 0..31, abi_v2/spec_constants.h).
        if (color.blend_self_scale) {
            reason = "fs_color_self_scale";
            return false;
        }
        if (::Gcn::GetNumberClass(color.num_format) != ::Gcn::NumberClass::Float) {
            reason = "fs_color_class";
            return false;
        }
        if (NeedsUnormFixup(profile, color)) {
            reason = "fs_color_unorm";
            return false;
        }
    }
    reason.clear();
    return true;
}

} // namespace Vulkan::ShaderV2
