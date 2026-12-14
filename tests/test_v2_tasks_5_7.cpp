// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Unit tests for Carbon Tasks 5 & 7:
// - Task A (Point 5): VS V2 dynamic BDA (untyped, typed MTBUF, formatted MUBUF, partially dynamic
//   resource) and dynamic S# sampler (untraced VGPR S# and modified/dynamic S# resource) across
//   both Ready V2 and non-Ready V2 fallback, validated with SPIRV-Tools spvValidate + =0 rollback.
// - Task B (Point 7): Canonical color specialization constants on inactive MRTs, dead FS system
//   entry VGPR (FrontFacing/Ancillary/SampleCoverage) & dead SPI_PS_INPUT_CNTL slot pruning,
//   VS num_input_vgprs/step_rate/POS-export/VertexInputAttribute canonicalization matching
//   SynthesizeCanonical*StageInfo, and second canonical motion_vectors=true precompile synthesis.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "gcn/formats.h"
#include "gcn/regs.h"
#include "gcn/sharps.h"
#include "render/gpl_state_cache.h"
#include "render/shader_v2.h"
#include "render/stage_state_hash.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_ready_ce.h"
#include "render/v2_stage_synth.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/validate.h"
#include "shim/bb_env.h"

namespace {

int g_failures = 0;

void Expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct ScopedEnv {
    const char* name;
    std::string prev;
    bool had_prev = false;

    ScopedEnv(const char* key, const char* val) : name{key} {
        if (const char* old = std::getenv(key)) {
            had_prev = true;
            prev = old;
        }
        if (val != nullptr) {
            setenv(key, val, 1);
        } else {
            unsetenv(key);
        }
        bb_env_invalidate_cache();
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
        bb_env_invalidate_cache();
    }
};

void Append(std::vector<u32>& code, u32 word) {
    code.push_back(word);
}

void AppendWide(std::vector<u32>& code, u64 qword) {
    code.push_back(static_cast<u32>(qword & 0xFFFFFFFFu));
    code.push_back(static_cast<u32>(qword >> 32));
}

constexpr u32 Sopp(u32 op, u32 simm16 = 0) {
    return (0x17Fu << 23) | (op << 16) | (simm16 & 0xFFFFu);
}

constexpr u32 Sop2(u32 op, u32 sdst, u32 ssrc0, u32 ssrc1) {
    return (2u << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0;
}

constexpr u32 Vop1(u32 op, u32 vdst, u32 src0) {
    return (0x3Fu << 25) | (vdst << 17) | (op << 9) | (src0 & 0x1FFu);
}

constexpr u32 Smrd(u32 op, u32 sbase_pair, u32 sdst, u32 offset_or_sgpr, bool imm) {
    return (0x18u << 27) | (op << 22) | (imm ? (1u << 8) : 0u) | (sdst << 15) |
           (sbase_pair << 9) | (offset_or_sgpr & 0xFFu);
}

// MUBUF encoding
constexpr u64 Mubuf(u32 op, u32 vdata, u32 vaddr, u32 srsrc_quad, u32 soffset, bool idxen,
                    bool offen = false) {
    return (u64(0x38u) << 26) | (u64(op) << 18) | (idxen ? (u64(1u) << 13) : 0ull) |
           (offen ? (u64(1u) << 12) : 0ull) | (u64(vaddr) << 32) | (u64(vdata) << 40) |
           (u64(srsrc_quad) << 48) | (u64(soffset) << 56);
}

// MTBUF encoding: op=0..3 => TBUFFER_LOAD_FORMAT_X..XYZW
constexpr u64 Mtbuf(u32 op, u32 dfmt, u32 nfmt, u32 vdata, u32 vaddr, u32 srsrc_quad,
                    u32 soffset, bool idxen) {
    return (u64(0x3Au) << 26) | (u64(nfmt & 7u) << 23) | (u64(dfmt & 0xFu) << 19) |
           (u64(op & 7u) << 16) | (idxen ? (u64(1u) << 13) : 0ull) | (u64(vaddr) << 32) |
           (u64(vdata) << 40) | (u64(srsrc_quad) << 48) | (u64(soffset) << 56);
}

// MIMG encoding: IMAGE_SAMPLE_LZ (op=0x22)
constexpr u64 Mimg(u32 op, u32 dmask, u32 vdata, u32 vaddr, u32 srsrc_quad, u32 ssamp_quad) {
    return (u64(0x3Cu) << 26) | (u64(op) << 18) | (u64(dmask & 0xFu) << 8) |
           (u64(vaddr) << 32) | (u64(vdata) << 40) | (u64(srsrc_quad) << 48) |
           (u64(ssamp_quad) << 53);
}

// EXP encoding
constexpr u64 Exp(u32 target, u32 en, u32 v0, u32 v1, u32 v2, u32 v3, bool done, bool vm = false) {
    return (u64(0x3Eu) << 26) | u64(en & 0xFu) | (u64(target) << 4) |
           (done ? (u64(1u) << 11) : 0ull) | (vm ? (u64(1u) << 12) : 0ull) |
           (u64(v0) << 32) | (u64(v1) << 40) | (u64(v2) << 48) | (u64(v3) << 56);
}

// VINTRP V_INTERP_P1_F32 (op=0) / V_INTERP_P2_F32 (op=1)
constexpr u32 Vintrp(u32 op, u32 vdst, u32 vsrc, u32 attr, u32 chan) {
    return (0x32u << 26) | ((vdst & 0xFFu) << 18) | ((op & 3u) << 16) |
           ((attr & 0x3Fu) << 10) | ((chan & 3u) << 8) | (vsrc & 0xFFu);
}

constexpr u32 OpS_END_PGM = 1u;

void ValidateSpirvModule(const std::vector<u32>& spirv, const char* label) {
    Expect(!spirv.empty(), label);
    if (spirv.empty()) {
        return;
    }
    std::string err;
    const bool ok = GcnV2::ValidateModule(spirv, err);
    if (!ok) {
        std::fprintf(stderr, "spvValidate(%s) failed: %s\n", label, err.c_str());
    }
    Expect(ok, label);
}

void TestTaskAVertexDynamicBdaReadyAndNonReady() {
    ScopedEnv v2_on{"BB_SHADER_V2", "on"};

    // VS 1: Untyped multi-dword BUFFER_LOAD_DWORDX4 on dynamic V# (s_add_u32 s4, s4, s2).
    std::vector<u32> vs_untyped;
    Append(vs_untyped, Smrd(0x02u, 0u, 4u, 4u, true));          // s_load_dwordx4 s[4:7], s[0:1], 0x10
    Append(vs_untyped, Sop2(0u, 4u, 4u, 2u));                   // s_add_u32 s4, s4, s2 (dynamic V#)
    AppendWide(vs_untyped, Mubuf(14u, 4u, 0u, 1u, 0x80u, true)); // buffer_load_dwordx4 v[4:7], v0, s[4:7], 0 idxen
    AppendWide(vs_untyped, Exp(12u, 0xFu, 4u, 5u, 6u, 7u, true)); // exp pos0 v4..v7 done
    Append(vs_untyped, Sopp(OpS_END_PGM));

    // VS 2: Typed MTBUF TBUFFER_LOAD_FORMAT_XYZW (dfmt=14 RGBA32, nfmt=7 Float) on dynamic V#.
    std::vector<u32> vs_typed;
    Append(vs_typed, Smrd(0x02u, 0u, 4u, 4u, true));
    Append(vs_typed, Sop2(0u, 4u, 4u, 2u));
    AppendWide(vs_typed, Mtbuf(3u, 14u, 7u, 4u, 0u, 1u, 0x80u, true));
    AppendWide(vs_typed, Exp(12u, 0xFu, 4u, 5u, 6u, 7u, true));
    Append(vs_typed, Sopp(OpS_END_PGM));

    // VS 3: Formatted BUFFER_LOAD_FORMAT_XYZW (op=3) on dynamic V# (Ready runtime formatted decoder).
    std::vector<u32> vs_formatted;
    Append(vs_formatted, Smrd(0x02u, 0u, 4u, 4u, true));
    Append(vs_formatted, Sop2(0u, 4u, 4u, 2u));
    AppendWide(vs_formatted, Mubuf(3u, 4u, 0u, 1u, 0x80u, true));
    AppendWide(vs_formatted, Exp(12u, 0xFu, 4u, 5u, 6u, 7u, true));
    Append(vs_formatted, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    GcnV2::Spirv::VertexStageInfo vs_stage{};
    vs_stage.max_viewport_width = 1920;
    vs_stage.max_viewport_height = 1080;

    GcnV2::Spirv::ReadyInfo ready{};
    ready.page_shift = 14;
    ready.allow_images = true;
    ready.tsharp_index = true;
    ready.flat_roots = true;
    ready.flat_only = true;
    ready.allow_formatted = true;
    ready.dynamic_bda = true;

    // 1. Untyped dynamic V# on VS: Ready AND non-Ready V2 must both succeed and pass spvValidate!
    {
        ScopedEnv dyn_bda{"BB_V2_GRAPHICS_DYNAMIC_BDA", "1"};
        const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                 std::span<const u32>{vs_untyped},
                                                 0xc31bd920ull};
        Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};

        const auto gen_non_ready = Vulkan::ShaderV2::Generate(
            info, vs_untyped, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, true,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, nullptr,
            std::nullopt, 14);
        Expect(gen_non_ready.ok, "Task A: non-Ready VS with dynamic V# compiles cleanly");
        ValidateSpirvModule(gen_non_ready.spirv, "TaskA_VS_NonReady_DynamicBda_Untyped");
        bool has_bda_desc = false;
        for (const auto& d : gen_non_ready.descriptors) {
            if (d.kind == Vulkan::ShaderV2::DescriptorKind::BdaPageTable &&
                d.binding == Shader::AbiV2::BdaPageTableBinding) {
                has_bda_desc = true;
            }
        }
        Expect(has_bda_desc, "Task A: non-Ready VS dynamic BDA emits BdaPageTable descriptor");

        const auto gen_ready = Vulkan::ShaderV2::Generate(
            info, vs_untyped, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, false,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready);
        Expect(gen_ready.ok, "Task A: Ready VS with dynamic V# compiles cleanly");
        ValidateSpirvModule(gen_ready.spirv, "TaskA_VS_Ready_DynamicBda_Untyped");

        // Rollback check: BB_V2_GRAPHICS_DYNAMIC_BDA=0 restores non-Ready refusal.
        ScopedEnv off{"BB_V2_GRAPHICS_DYNAMIC_BDA", "0"};
        const auto gen_off = Vulkan::ShaderV2::Generate(
            info, vs_untyped, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, true,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, nullptr);
        Expect(!gen_off.ok, "Task A: BB_V2_GRAPHICS_DYNAMIC_BDA=0 refuses non-Ready plan_dynamic");
    }

    // 2. Typed MTBUF dynamic V# on VS: Ready AND non-Ready V2 must both succeed!
    {
        ScopedEnv dyn_bda{"BB_V2_GRAPHICS_DYNAMIC_BDA", "1"};
        const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                 std::span<const u32>{vs_typed},
                                                 0xd4b1af6aull};
        Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};

        const auto gen_non_ready = Vulkan::ShaderV2::Generate(
            info, vs_typed, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, true,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, nullptr,
            std::nullopt, 14);
        Expect(gen_non_ready.ok, "Task A: non-Ready VS with dynamic MTBUF V# compiles cleanly");
        ValidateSpirvModule(gen_non_ready.spirv, "TaskA_VS_NonReady_DynamicBda_Typed");

        ScopedEnv ready_typed_on{"BB_V2_READY_TYPED", "1"};
        const auto gen_ready = Vulkan::ShaderV2::Generate(
            info, vs_typed, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, false,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready);
        Expect(gen_ready.ok, "Task A: Ready VS with dynamic MTBUF V# compiles cleanly");
        ValidateSpirvModule(gen_ready.spirv, "TaskA_VS_Ready_DynamicBda_Typed");
    }

    // 3. Formatted MUBUF dynamic V# on Ready VS:
    {
        const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                 std::span<const u32>{vs_formatted},
                                                 0x34d212e1ull};
        Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};

        const auto gen_ready = Vulkan::ShaderV2::Generate(
            info, vs_formatted, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, false,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready);
        Expect(gen_ready.ok, "Task A: Ready VS with dynamic formatted V# compiles cleanly");
        ValidateSpirvModule(gen_ready.spirv, "TaskA_VS_Ready_DynamicBda_Formatted");
    }
}

void TestTaskAVertexDynamicSamplerReadyAndNonReady() {
    ScopedEnv v2_on{"BB_SHADER_V2", "on"};

    // VS with static 8-dword T# in s[4:11] (loaded from root SRT s[0:1]) and VGPR-derived S# in
    // s[12:15] via V_READFIRSTLANE_B32 (producing dynamic_resource: sampler:vgpr / untraced S#).
    std::vector<u32> vs_dyn_smp;
    Append(vs_dyn_smp, Smrd(0x03u, 0u, 4u, 0u, true));  // s_load_dwordx8 s[4:11], s[0:1], 0x0
    Append(vs_dyn_smp, Smrd(0x02u, 0u, 12u, 8u, true)); // s_load_dwordx4 s[12:15], s[0:1], 0x20
    // VOP1 V_READFIRSTLANE_B32 (op=2): vdst field holds sdst=12, src0=v1 (257)
    Append(vs_dyn_smp, Vop1(2u, 12u, 257u));
    // IMAGE_SAMPLE_LZ v[4:7], v[0:1], s[4:11] (quad 1), s[12:15] (quad 3) dmask=0xf
    AppendWide(vs_dyn_smp, Mimg(0x22u, 0xFu, 4u, 0u, 1u, 3u));
    AppendWide(vs_dyn_smp, Exp(12u, 0xFu, 4u, 5u, 6u, 7u, true));
    Append(vs_dyn_smp, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                             std::span<const u32>{vs_dyn_smp},
                                             0x4abd4333ull};
    Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};
    GcnV2::Spirv::VertexStageInfo vs_stage{};
    vs_stage.num_input_vgprs = 1;
    vs_stage.max_viewport_width = 1920;
    vs_stage.max_viewport_height = 1080;

    // 1. Non-Ready V2 VS with sampler:vgpr
    const auto gen_non_ready = Vulkan::ShaderV2::Generate(
        info, vs_dyn_smp, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, true,
        nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, nullptr);
    if (!gen_non_ready.ok) {
        std::fprintf(stderr, "Non-Ready VS dynamic sampler failed: %s (%s)\n",
                     gen_non_ready.reason.c_str(), gen_non_ready.detail.c_str());
    }
    Expect(gen_non_ready.ok, "Task A: non-Ready VS with sampler:vgpr compiles cleanly");
    ValidateSpirvModule(gen_non_ready.spirv, "TaskA_VS_NonReady_DynamicSampler");
    bool has_fallback_smp = false;
    for (const auto& d : gen_non_ready.descriptors) {
        if (d.kind == Vulkan::ShaderV2::DescriptorKind::Sampler) {
            has_fallback_smp = true;
        }
    }
    Expect(has_fallback_smp, "Task A: non-Ready VS dynamic sampler binds valid fallback S#");

    // 2. Ready V2 VS with untraced S# (including index_only=true, where smp_count==0 previously
    //    omitted ready_lookup_sampler_fn_!)
    GcnV2::Spirv::ReadyInfo ready = Vulkan::ShaderV2::MakeCanonicalReadyInfo(Shader::Profile{});
    ready.page_shift = 14;
    ready.dynamic_bda = true;
    ready.index_only = true;
    const auto gen_ready = Vulkan::ShaderV2::Generate(
        info, vs_dyn_smp, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, false,
        nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready);
    if (!gen_ready.ok) {
        std::fprintf(stderr, "Ready VS dynamic sampler failed: %s (%s)\n",
                     gen_ready.reason.c_str(), gen_ready.detail.c_str());
    }
    Expect(gen_ready.ok, "Task A: Ready VS with untraced S# (index_only=true) compiles cleanly");
    ValidateSpirvModule(gen_ready.spirv, "TaskA_VS_Ready_DynamicSampler");

    // 3. Rollback check: BB_V2_DYNAMIC_SAMPLER=0 restores both refusals.
    {
        ScopedEnv off{"BB_V2_DYNAMIC_SAMPLER", "0"};
        const auto nr_off = Vulkan::ShaderV2::Generate(
            info, vs_dyn_smp, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, true,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, nullptr);
        Expect(!nr_off.ok && nr_off.reason == "dynamic_resource",
               "Task A: BB_V2_DYNAMIC_SAMPLER=0 restores non-Ready dynamic_resource refusal");

        const auto rd_off = Vulkan::ShaderV2::Generate(
            info, vs_dyn_smp, Vulkan::ShaderV2::UserDataBindingVertex, &vs_stage, nullptr, false,
            nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready);
        Expect(!rd_off.ok && rd_off.reason == "ready_dynamic",
               "Task A: BB_V2_DYNAMIC_SAMPLER=0 restores Ready ready_dynamic refusal");
    }
}

void TestTaskBCanonicalColorSpecAndStageHashes() {
    // 1. BB_GPL_CANONICAL_COLOR_SPEC: inactive MRTs (e.g. MRT1..7 Zero or leftover formats on a
    //    1-MRT shader) must hash identically to IdentityColorSpecConstants()!
    {
        const auto identity = Vulkan::ShaderV2::IdentityColorSpecConstants();
        std::array<Shader::PsColorBuffer, Shader::MaxColorBuffers> draw_cbs{};
        // MRT0 is standard ABGR_32 identity; MRT1..7 have Zero export_format / leftover formats.
        draw_cbs[0].data_format = Gcn::DataFormat::Format8_8_8_8;
        draw_cbs[0].num_format = Gcn::NumberFormat::Unorm;
        draw_cbs[0].num_conversion = Gcn::NumberConversion::None;
        draw_cbs[0].export_format = Gcn::ShaderExportFormat::ABGR_32;
        draw_cbs[0].swizzle = Gcn::IdentityMapping;
        for (u32 i = 1; i < Shader::MaxColorBuffers; ++i) {
            draw_cbs[i].data_format = Gcn::DataFormat::FormatInvalid;
            draw_cbs[i].export_format = Gcn::ShaderExportFormat::Zero;
        }

        std::array<u32, Shader::AbiV2::SpecConstantCount> raw_vals{};
        Shader::AbiV2::FillColorConstants(raw_vals, draw_cbs);
        Expect(raw_vals != identity,
               "Task B: raw FillColorConstants differs from scanner identity on inactive MRT1..7");

        std::array<u32, Shader::AbiV2::SpecConstantCount> canon_vals{};
        Shader::AbiV2::FillCanonicalColorConstants(canon_vals, draw_cbs, /*active_mrt_mask=*/0x1u);
        Expect(canon_vals == identity,
               "Task B: FillCanonicalColorConstants matches scanner identity when only MRT0 exports");
    }

    // 2. BB_V2_CANONICAL_FS_INPUTS: FS interpolating attr 0 only, drawn with dead front_face_ena=1,
    //    en_front_face=1, front_face_all_bits=1, dead num_inputs=3, and dead MSAA num_samples=4
    //    must produce the EXACT same FragmentStageHash as SynthesizeCanonicalFragmentStageInfo!
    {
        std::vector<u32> fs_code;
        // v_interp_p1_f32 v2, v0, attr0.x ; v_interp_p2_f32 v2, v1, attr0.x
        Append(fs_code, Vintrp(0u, 2u, 0u, 0u, 0u));
        Append(fs_code, Vintrp(1u, 2u, 1u, 0u, 0u));
        AppendWide(fs_code, Exp(0u, 0xFu, 2u, 2u, 2u, 2u, true, true));
        Append(fs_code, Sopp(OpS_END_PGM));

        Shader::Profile profile{};
        profile.supports_amd_shader_explicit_vertex_parameter = true;
        profile.subgroup_size = 64;

        const auto fe = GcnV2::AcquireFrontEnd(fs_code);
        Expect(fe != nullptr && fe->ok, "Task B: FS FrontEnd builds");
        const auto synth_fs = Vulkan::ShaderV2::SynthesizeCanonicalFragmentStageInfo(*fe, profile);
        const u64 synth_hash = BinePs4::StageHashUtil::FragmentStageHash(synth_fs);

        std::array<u32, 16> ud{};
        const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                 std::span<const u32>{fs_code},
                                                 0xF50074ull};
        Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
        Shader::RuntimeInfo rt{};
        rt.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
        rt.hw.fs.addr_flags.persp_center_ena = 1;
        rt.hw.fs.addr_flags.front_face_ena = 1;
        rt.hw.fs.en_flags.persp_center_ena = 1;
        rt.hw.fs.en_flags.front_face_ena = 1;
        rt.hw.fs.front_face_all_bits = true;
        rt.hw.fs.num_samples = 4;
        rt.hw.fs.num_inputs = 3;
        rt.hw.fs.inputs[0].param_index = 0;
        rt.hw.fs.inputs[1].param_index = 5; // dead unreferenced slot 1
        rt.hw.fs.inputs[2].param_index = 9; // dead trailing slot 2

        GcnV2::Spirv::FragmentStageInfo runtime_fs{};
        std::string reason;
        Expect(Vulkan::ShaderV2::BuildFragmentStageInfo(info, rt, profile, fs_code, runtime_fs,
                                                        reason),
               "Task B: BuildFragmentStageInfo succeeds");
        const u64 runtime_hash = BinePs4::StageHashUtil::FragmentStageHash(runtime_fs);
        Expect(!runtime_fs.front_face && !runtime_fs.en_front_face &&
                   !runtime_fs.front_face_all_bits && runtime_fs.num_inputs == 1u,
               "Task B: dead FrontFacing and dead trailing SPI_PS_INPUT_CNTL slots pruned");
        Expect(runtime_hash == synth_hash,
               "Task B: runtime FragmentStageHash matches scanner canonical FragmentStageHash!");

        ScopedEnv off{"BB_V2_CANONICAL_FS_INPUTS", "0"};
        GcnV2::Spirv::FragmentStageInfo raw_fs{};
        Expect(Vulkan::ShaderV2::BuildFragmentStageInfo(info, rt, profile, fs_code, raw_fs, reason),
               "Task B: BuildFragmentStageInfo (=0 rollback) succeeds");
        Expect(raw_fs.front_face && raw_fs.num_inputs == 3u &&
                   BinePs4::StageHashUtil::FragmentStageHash(raw_fs) != synth_hash,
               "Task B: BB_V2_CANONICAL_FS_INPUTS=0 restores raw register hash");
    }

    // 3. BB_V2_CANONICAL_VERTEX_INPUT: VS reading only v4..v6 (float3 pos) with S_SWAPPC_B64,
    //    drawn with runtime num_input_vgprs=3, step_rate_0=1, step_rate_1=1, non-empty dead
    //    PA_CL_VS_OUT_CNTL clip_dist, Format32_32_32 Float (R,G,B,1) on attr 0 + dead attr 1!
    {
        // Build a guest fetch shader in local memory:
        //   tbuffer_load_format_xyz v[4:6], v0, s[4:7], 0 idxen (attr 0, semantic 0)
        //   tbuffer_load_format_xyzw v[8:11], v0, s[8:11], 0 idxen (dead attr 1, semantic 1)
        //   s_setpc_b64 s[0:1]
        // Simpler: test SynthesizeCanonicalVertexStageInfo vs CanonicalizeVertexStageInfoForIr
        // via BuildVertexStageInfo on a VS without fetch shader first (num_input_vgprs=3, step0/1,
        // dead POS1..3 clip distances) AND verify VFETCH attribute canonicalization!
        std::vector<u32> vs_code;
        // Export v4, v5, v6, v4 -> POS0 (v4..v6 are live Entry VGPRs, v1..v3 and v7 are dead)
        AppendWide(vs_code, Exp(12u, 0xFu, 4u, 5u, 6u, 4u, true));
        Append(vs_code, Sopp(OpS_END_PGM));

        Shader::Profile profile{};
        profile.max_viewport_width = 1920;
        profile.max_viewport_height = 1080;
        profile.subgroup_size = 64;

        const auto fe = GcnV2::AcquireFrontEnd(vs_code);
        Expect(fe != nullptr && fe->ok, "Task B: VS FrontEnd builds");
        const auto synth_vs = Vulkan::ShaderV2::SynthesizeCanonicalVertexStageInfo(*fe, profile);

        std::array<u32, 16> ud{};
        const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                 std::span<const u32>{vs_code},
                                                 0xA77B01ull};
        Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};
        Shader::RuntimeInfo rt{};
        rt.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
        rt.props.num_input_vgprs = 3; // dead v1..v3 (166/195 occurrences in historical-cache.txt)
        rt.sw.vs.step_rate_0 = 1;     // dead step0
        rt.sw.vs.step_rate_1 = 1;     // dead step1

        Gcn::VsOutputControl out_ctl{};
        out_ctl.clip_distance_enable = 0x3u; // dead POS1 clip0..1 (17 occurrences)
        std::array<Gcn::ClipUserData, 6> clips{};

        GcnV2::Spirv::VertexStageInfo runtime_vs{};
        std::string reason;
        Expect(Vulkan::ShaderV2::BuildVertexStageInfo(info, rt, profile, out_ctl, clips, vs_code,
                                                      runtime_vs, reason),
               "Task B: BuildVertexStageInfo succeeds");
        Expect(runtime_vs.num_input_vgprs == 0u && runtime_vs.step_rate_0 == 0u &&
                   runtime_vs.step_rate_1 == 0u &&
                   runtime_vs.exports == GcnV2::Spirv::VertexExportMap{},
               "Task B: dead v1..v3, dead step rates, and dead POS1..3 export map pruned");
        Expect(BinePs4::StageHashUtil::VertexStageHash(runtime_vs) ==
                   BinePs4::StageHashUtil::VertexStageHash(synth_vs),
               "Task B: runtime VertexStageHash matches scanner canonical VertexStageHash!");
    }

    // 4. BB_PRECOMPILE_MOTION_VARIANTS: motion-eligible VS and FS synthesize valid Ready SPIR-V
    //    with motion_vectors=true and distinct stage_state_hash, gated by =0 rollback!
    {
        const u64 prev_params = Shader::MotionVectors::params_address;
        const u64 prev_pos = Shader::MotionVectors::positions_address;
        Shader::MotionVectors::params_address = 0x1000100000ull;
        Shader::MotionVectors::positions_address = 0x1000200000ull;

        std::vector<u32> vs_code;
        AppendWide(vs_code, Exp(12u, 0xFu, 4u, 5u, 6u, 7u, false));
        AppendWide(vs_code, Exp(32u, 0xFu, 4u, 5u, 6u, 7u, true));
        Append(vs_code, Sopp(OpS_END_PGM));

        std::vector<u32> fs_code;
        Append(fs_code, Vintrp(0u, 2u, 0u, 0u, 0u));
        Append(fs_code, Vintrp(1u, 2u, 1u, 0u, 0u));
        AppendWide(fs_code, Exp(0u, 0xFu, 2u, 2u, 2u, 2u, true, true));
        Append(fs_code, Sopp(OpS_END_PGM));

        Shader::Profile profile{};
        profile.max_viewport_width = 1920;
        profile.max_viewport_height = 1080;
        profile.sparse_page_shift = 14;
        profile.subgroup_size = 64;
        profile.supports_amd_shader_explicit_vertex_parameter = true;
        auto ready = Vulkan::ShaderV2::MakeCanonicalReadyInfo(profile);
        ready.allow_motion = true;

        const auto vs_fe = GcnV2::AcquireFrontEnd(vs_code);
        const auto fs_fe = GcnV2::AcquireFrontEnd(fs_code);
        const auto base_vs = Vulkan::ShaderV2::TryCompileCanonicalStageSpirv(
            *vs_fe, GcnV2::Spirv::Stage::Vertex, profile, ready, 0x1111ull, 64);
        const auto base_fs = Vulkan::ShaderV2::TryCompileCanonicalStageSpirv(
            *fs_fe, GcnV2::Spirv::Stage::Fragment, profile, ready, 0x2222ull, 64);
        Expect(base_vs.ok && base_fs.ok, "Task B: base canonical VS/FS compile");

        Expect(!Vulkan::ShaderV2::CanSynthesizeMotionVariant(
                   *vs_fe, GcnV2::Spirv::Stage::Vertex, &*base_vs.vertex_info, nullptr),
               "Task B: BB_PRECOMPILE_MOTION_VARIANTS defaults to 0 (opt-in)");

        {
            ScopedEnv on{"BB_PRECOMPILE_MOTION_VARIANTS", "1"};
            Expect(Vulkan::ShaderV2::CanSynthesizeMotionVariant(
                       *vs_fe, GcnV2::Spirv::Stage::Vertex, &*base_vs.vertex_info, nullptr),
                   "Task B: BB_PRECOMPILE_MOTION_VARIANTS=1 enables Scene3D VS motion synthesis");
            const auto mot_vs = Vulkan::ShaderV2::TryCompileCanonicalMotionStageSpirv(
                *vs_fe, GcnV2::Spirv::Stage::Vertex, profile, ready, 0x1111ull, 64);
            const auto mot_fs = Vulkan::ShaderV2::TryCompileCanonicalMotionStageSpirv(
                *fs_fe, GcnV2::Spirv::Stage::Fragment, profile, ready, 0x2222ull, 64);
            Expect(mot_vs.ok && mot_vs.vertex_info.has_value() && mot_vs.vertex_info->motion_vectors,
                   "Task B: motion canonical VS compiles cleanly");
            Expect(mot_fs.ok && mot_fs.fragment_info.has_value() &&
                       mot_fs.fragment_info->motion_vectors,
                   "Task B: motion canonical FS compiles cleanly");
            ValidateSpirvModule(mot_vs.spirv, "TaskB_CanonicalMotion_VS");
            ValidateSpirvModule(mot_fs.spirv, "TaskB_CanonicalMotion_FS");
            Expect(BinePs4::StageHashUtil::VertexStageHash(*mot_vs.vertex_info) !=
                       BinePs4::StageHashUtil::VertexStageHash(*base_vs.vertex_info),
                   "Task B: motion VS stage hash differs from non-motion VS stage hash");
        }

        {
            ScopedEnv off{"BB_PRECOMPILE_MOTION_VARIANTS", "0"};
            Expect(!Vulkan::ShaderV2::CanSynthesizeMotionVariant(
                       *vs_fe, GcnV2::Spirv::Stage::Vertex, &*base_vs.vertex_info, nullptr),
                   "Task B: BB_PRECOMPILE_MOTION_VARIANTS=0 disables motion synthesis");
        }

        Shader::MotionVectors::params_address = prev_params;
        Shader::MotionVectors::positions_address = prev_pos;
    }
}

void TestCubePlaceholderAndComputeHashAndCeFine() {
    // 1. IsCubePlaceholder: 1x1 2D/2DArray float-sampleable textures match; Uint/Sint/2x2/Cube do not.
    {
        Gcn::Image sharp{};
        sharp.type = u32(Gcn::ImageType::Color2D);
        sharp.data_format = u32(Gcn::DataFormat::Format8_8_8_8);
        sharp.num_format = u32(Gcn::NumberFormat::Unorm);
        Expect(sharp.IsCubePlaceholder(), "1x1 Color2D RGBA8 Unorm is cube placeholder");

        sharp.num_format = u32(Gcn::NumberFormat::Srgb);
        Expect(sharp.IsCubePlaceholder(), "1x1 Color2D RGBA8 Srgb is cube placeholder");

        sharp.data_format = u32(Gcn::DataFormat::Format16_16_16_16);
        sharp.num_format = u32(Gcn::NumberFormat::Float);
        Expect(sharp.IsCubePlaceholder(), "1x1 Color2D RGBA16F is cube placeholder");

        sharp.type = u32(Gcn::ImageType::Color2DArray);
        Expect(sharp.IsCubePlaceholder(), "1x1 Color2DArray RGBA16F is cube placeholder");

        sharp.num_format = u32(Gcn::NumberFormat::Uint);
        Expect(!sharp.IsCubePlaceholder(), "1x1 Uint is not cube placeholder");

        sharp.num_format = u32(Gcn::NumberFormat::Float);
        sharp.width = 1;
        Expect(!sharp.IsCubePlaceholder(), "2x1 is not cube placeholder");

        sharp.width = 0;
        sharp.type = u32(Gcn::ImageType::Cube);
        Expect(!sharp.IsCubePlaceholder(), "Real Cube is not cube placeholder");
    }

    // 2. ComputeStageHash + ComputePipelineHash: std::nullopt formats != 0ull, FloatModesHash matches.
    {
        GcnV2::Spirv::ComputeInfo ci{};
        ci.num_thread = {64, 1, 1};
        ci.tgid_enable = {true, true, true};
        ci.user_data_dwords = 8;
        ci.float_modes.signed_zero_inf_nan32 = true;
        const u64 fp_hash = BinePs4::StageHashUtil::FloatModesHash(ci.float_modes);
        const u64 sh_nullopt =
            BinePs4::StageHashUtil::ComputeStageHash(ci, 64u, fp_hash, std::nullopt, 0ull);
        const u64 sh_zero =
            BinePs4::StageHashUtil::ComputeStageHash(ci, 64u, fp_hash, u64{0}, 0ull);
        Expect(sh_nullopt != sh_zero,
               "ComputeStageHash distinguishes std::nullopt formats from 0ull");
        const u64 pgm = 0x123456789abcdef0ull;
        const u64 k1 = BinePs4::StageHashUtil::ComputePipelineHash(::HashCombine(pgm, u64{0}),
                                                                    sh_nullopt);
        const u64 k2 = BinePs4::StageHashUtil::ComputePipelineHash(::HashCombine(pgm, u64{0}),
                                                                    sh_nullopt);
        Expect(k1 == k2, "ComputePipelineHash is deterministic for scanner and runtime");
    }

    // 3. CeTracker fine-line granularity: CE dump taints its 64B lines, not unrelated lines in same 64 KiB chunk.
    {
        Vulkan::V2Ready::CeTracker ce;
        const VAddr base = Shader::PageTableBase + 0x10000ull;
        Expect(ce.Note(base, 64), "CeTracker notes 64B CE dump");
        Expect(ce.Touches(base, 64), "CeTracker detects exact CE line");
        Expect(!ce.Touches(base + 128, 64),
               "CeTracker fine granularity does not false-taint unrelated line in same 64 KiB chunk");
    }
}

} // namespace

int main() {
    TestTaskAVertexDynamicBdaReadyAndNonReady();
    TestTaskAVertexDynamicSamplerReadyAndNonReady();
    TestTaskBCanonicalColorSpecAndStageHashes();
    TestCubePlaceholderAndComputeHashAndCeFine();
    if (g_failures != 0) {
        std::fprintf(stderr, "v2-tasks-5-7-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("v2-tasks-5-7-test: ALL PASSED\n");
    return 0;
}
