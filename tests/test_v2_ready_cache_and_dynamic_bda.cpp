// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Unit tests for Task 068:
// 1. Round-trip serialization/deserialization of Ready V2ProgramModule metadata in PipelineStore.
// 2. Ready graphics compilation with plan_dynamic (read-only Constant/Buffer V#) + spvValidate.

#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "render/gcn_to_vk.h"
#include "render/pipeline_store.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/bindings.h"
#include "shader/info.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/validate.h"
#include "shim/bbport_contributors.h"

namespace {

int g_failures = 0;

void Expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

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

constexpr u32 OpS_END_PGM = 1u;

// SMRD: s_load_dwordx4 / s_load_dword etc.
// soffset_is_imm=true -> imm=1, offset in dwords; soffset_is_imm=false -> imm=0, offset=sgpr.
constexpr u32 Smrd(u32 op, u32 sbase_pair, u32 sdst, u32 offset_or_sgpr, bool imm) {
    return (0x18u << 27) | (op << 22) | (imm ? (1u << 8) : 0u) | (sdst << 15) |
           (sbase_pair << 9) | (offset_or_sgpr & 0xFFu);
}

void TestReadyModuleCacheRoundTrip() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    std::vector<u32> dummy_code{Sopp(OpS_END_PGM)};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                             std::span<const u32>{dummy_code}, 0x123456789ABCDEF0ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};

    std::vector<u32> spirv{
        BbContributors::SpirvHeaderMagic(),
        0x00010300u,
        0u,
        1u,
        0u,
    };
    std::vector<Vulkan::ShaderV2::DescriptorBinding> descriptors;
    Vulkan::ShaderV2::DescriptorBinding desc{};
    desc.binding = 16;
    desc.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
    desc.dwords = 4;
    desc.bindless_kind = 1;
    desc.bindless_miss = 0;
    desc.ready_spec_key = 0xCAFEBABEu;
    desc.has_ready_spec_key = true;
    descriptors.push_back(desc);

    Vulkan::ShaderV2::FragmentInterface interp{};
    interp.inputs = 0x5u;
    interp.locations[0] = 0;
    interp.locations[2] = 3;

    GcnV2::Plan::MotionPlan motion{};
    GcnV2::Plan::UpscaleHints upscale{};

    Vulkan::PipelineStore::V2ReadyMetadata ready_meta{};
    ready_meta.ready = true;
    ready_meta.ready_root_mask = 0x0015u;
    ready_meta.ready_cpu_root_mask = 0x0005u;
    ready_meta.ready_const_only_root_mask = 0x0010u;
    for (u32 i = 0; i < 16; ++i) {
        ready_meta.ready_root_bytes[i] = (i + 1u) * 16u;
    }
    ready_meta.ready_nested_srts.push_back(Vulkan::ShaderV2::ReadyNestedSrtSpan{
        .root = 4,
        .ptr_offset = 64,
        .bytes = 256,
    });
    ready_meta.ready_sharp_ud_mask = 0x000Au;
    ready_meta.ready_force_degamma = true;
    ready_meta.ready_scene_mip_bias = true;

    Vulkan::ShaderV2::ReadyResourceSlot slot{};
    slot.binding = desc;
    slot.binding.kind = Vulkan::ShaderV2::DescriptorKind::SampledImage;
    slot.plan_slot = 2;
    slot.ordinal = 1;
    slot.expected_spec_key = 0xDEADBEEFu;
    slot.bindless_kind = 2;
    slot.is_depth = true;
    ready_meta.ready_resources.push_back(slot);

    const u64 stage_state = 0xFEDCBA9876543210ull;
    auto bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
        info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
        false, true, upscale, false, 0, false, &ready_meta);

    Vulkan::PipelineStore::V2Module parsed{};
    const bool ok = Vulkan::PipelineStore::ParseShaderV2Module(std::move(bytes), parsed);
    Expect(ok, "Ready V2Module round-trip ParseShaderV2Module succeeds");
    Expect(parsed.ready, "Parsed ready flag is true");
    Expect(parsed.stage_state == stage_state, "Parsed stage_state matches");
    Expect(parsed.ready_root_mask == ready_meta.ready_root_mask, "Parsed ready_root_mask matches");
    Expect(parsed.ready_cpu_root_mask == ready_meta.ready_cpu_root_mask,
           "Parsed ready_cpu_root_mask matches");
    Expect(parsed.ready_const_only_root_mask == ready_meta.ready_const_only_root_mask,
           "Parsed ready_const_only_root_mask matches");
    Expect(parsed.ready_root_bytes == ready_meta.ready_root_bytes,
           "Parsed ready_root_bytes matches");
    Expect(parsed.ready_sharp_ud_mask == ready_meta.ready_sharp_ud_mask,
           "Parsed ready_sharp_ud_mask matches");
    Expect(parsed.ready_force_degamma == ready_meta.ready_force_degamma,
           "Parsed ready_force_degamma matches");
    Expect(parsed.ready_scene_mip_bias == ready_meta.ready_scene_mip_bias,
           "Parsed ready_scene_mip_bias matches");
    Expect(parsed.ready_nested_srts.size() == 1 &&
               parsed.ready_nested_srts[0].root == 4 &&
               parsed.ready_nested_srts[0].ptr_offset == 64 &&
               parsed.ready_nested_srts[0].bytes == 256,
           "Parsed ready_nested_srts matches");
    Expect(parsed.ready_resources.size() == 1 &&
               parsed.ready_resources[0].plan_slot == 2 &&
               parsed.ready_resources[0].ordinal == 1 &&
               parsed.ready_resources[0].expected_spec_key == 0xDEADBEEFu &&
               parsed.ready_resources[0].bindless_kind == 2 &&
               parsed.ready_resources[0].is_depth &&
               parsed.ready_resources[0].binding.ready_spec_key == 0xCAFEBABEu,
           "Parsed ready_resources matches");
    Expect(parsed.spirv == spirv, "Parsed spirv matches");

    // Non-Ready round-trip must preserve ready == false.
    auto non_ready_bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
        info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
        false, true, upscale, false, 0, false, nullptr);
    Vulkan::PipelineStore::V2Module parsed_non_ready{};
    Expect(Vulkan::PipelineStore::ParseShaderV2Module(std::move(non_ready_bytes), parsed_non_ready),
           "Non-Ready V2Module round-trip succeeds");
    Expect(!parsed_non_ready.ready, "Non-Ready V2Module keeps ready == false");
    Expect(parsed_non_ready.ready_resources.empty(), "Non-Ready V2Module has no ready_resources");

    // Negative cases: corrupt/out-of-bounds ready_nested_srts must be rejected.
    {
        auto bad_count = ready_meta;
        bad_count.ready_nested_srts.assign(9, Vulkan::ShaderV2::ReadyNestedSrtSpan{4, 64, 256});
        auto bad_bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
            info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
            false, true, upscale, false, 0, false, &bad_count);
        Vulkan::PipelineStore::V2Module parsed_bad{};
        Expect(!Vulkan::PipelineStore::ParseShaderV2Module(std::move(bad_bytes), parsed_bad),
               "Reject ready_nested_srts with size > 8");
    }
    {
        auto bad_root = ready_meta;
        bad_root.ready_nested_srts = {Vulkan::ShaderV2::ReadyNestedSrtSpan{15, 64, 256}};
        auto bad_bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
            info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
            false, true, upscale, false, 0, false, &bad_root);
        Vulkan::PipelineStore::V2Module parsed_bad{};
        Expect(!Vulkan::PipelineStore::ParseShaderV2Module(std::move(bad_bytes), parsed_bad),
               "Reject ready_nested_srts with root >= 15");
    }
    {
        auto bad_offset = ready_meta;
        bad_offset.ready_nested_srts = {Vulkan::ShaderV2::ReadyNestedSrtSpan{4, 4089, 256}};
        auto bad_bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
            info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
            false, true, upscale, false, 0, false, &bad_offset);
        Vulkan::PipelineStore::V2Module parsed_bad{};
        Expect(!Vulkan::PipelineStore::ParseShaderV2Module(std::move(bad_bytes), parsed_bad),
               "Reject ready_nested_srts with ptr_offset + 8 > 4096");
    }
    {
        auto bad_size = ready_meta;
        bad_size.ready_nested_srts = {Vulkan::ShaderV2::ReadyNestedSrtSpan{4, 64, 4097}};
        auto bad_bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
            info, u32(Shader::SwStage::Fragment), stage_state, spirv, descriptors, interp, motion,
            false, true, upscale, false, 0, false, &bad_size);
        Vulkan::PipelineStore::V2Module parsed_bad{};
        Expect(!Vulkan::PipelineStore::ParseShaderV2Module(std::move(bad_bytes), parsed_bad),
               "Reject ready_nested_srts with bytes > 4096");
    }
}

void TestReadyDynamicBdaGraphics() {
    // Fragment shader with dynamic V# (untraced V# dword 0 in s[4:7] -> plan.dynamic Buffer):
    // 1. s_load_dwordx4 s[4:7], s[0:1], 0x10 (bounded root SRT load)
    // 2. s_add_u32 s4, s4, s2                (dynamic base -> untraced Buffer V# in plan.dynamic)
    // 3. buffer_load_dword v0, v0, s[4:7], 0 idxen
    // 4. exp mrt0 v0, v0, v0, v0 done vm
    // 5. s_endpgm
    std::vector<u32> ps_code;
    Append(ps_code, Smrd(0x02u, 0u, 4u, 4u, true));
    // SOP2 S_ADD_U32 (op=0): sdst=4, ssrc1=2, ssrc0=4
    Append(ps_code, (2u << 30) | (0u << 23) | (4u << 16) | (2u << 8) | 4u);
    // MUBUF BUFFER_LOAD_DWORD (op=12), idxen=1 (bit 13), vaddr=v0, vdata=v0, srsrc=s[4:7] (1)
    AppendWide(ps_code, (0x38u << 26) | (12u << 18) | (1u << 13) |
                            (u64(0u) << 32) | (u64(0u) << 40) | (u64(1u) << 48) | (u64(0x80u) << 56));
    // EXP mrt0 v0, v0, v0, v0 done vm
    AppendWide(ps_code, (0x3Eu << 26) | 0xFu | (1u << 11) | (1u << 12) |
                            (u64(0u) << 32) | (u64(0u) << 40) | (u64(0u) << 48) | (u64(0u) << 56));
    Append(ps_code, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                             std::span<const u32>{ps_code}, 0x068D7A0001ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    GcnV2::Spirv::FragmentStageInfo fs_stage{};

    GcnV2::Spirv::ReadyInfo ready_off{};
    ready_off.page_shift = 12;
    ready_off.dynamic_bda = false;
    const auto gen_off = Vulkan::ShaderV2::Generate(
        info, ps_code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, &fs_stage, false,
        nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready_off);
    Expect(!gen_off.ok, "Ready graphics with dynamic_bda=false refuses dynamic V#");

    GcnV2::Spirv::ReadyInfo ready_on{};
    ready_on.page_shift = 12;
    ready_on.tsharp_index = true;
    ready_on.flat_roots = true;
    ready_on.flat_only = true;
    ready_on.dynamic_bda = true;
    const auto gen_on = Vulkan::ShaderV2::Generate(
        info, ps_code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, &fs_stage, false,
        nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, &ready_on);
    if (!gen_on.ok) {
        std::fprintf(stderr, "Ready dynamic_bda=true failed: %s (%s)\n",
                     gen_on.reason.c_str(), gen_on.detail.c_str());
    }
    Expect(gen_on.ok, "Ready graphics with dynamic_bda=true accepts read-only dynamic Constant/Buffer");
    if (gen_on.ok) {
        std::string validation;
        const bool valid = GcnV2::ValidateModule(gen_on.spirv, validation);
        if (!valid) {
            std::fprintf(stderr, "spvValidate failed: %s\n", validation.c_str());
        }
        Expect(valid, "Ready dynamic_bda SPIR-V passes spvValidate");
    }
}

void TestDynamicUserClipPlanes() {
    // EXP POS0, v0,v0,v0,v0 done, then S_ENDPGM.
    constexpr std::array code{0xF80008CFu, 0u, Sopp(OpS_END_PGM)};
    const std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                             std::span<const u32>{code}, 0x121C11Full};
    const Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};
    GcnV2::Spirv::VertexStageInfo vertex{};
    vertex.user_clip_plane_mask = 0x5;
    vertex.dynamic_user_clip_planes = true;
    vertex.user_clip_planes[0][0] = 0x3f800000u;
    auto animated = vertex;
    animated.user_clip_planes[0][0] = 0x40000000u;
    Expect(Vulkan::ShaderV2::VertexStageHash(vertex) == Vulkan::ShaderV2::VertexStageHash(animated),
           "dynamic clip plane coefficient changes retain the stage hash");
    auto literal = vertex;
    literal.dynamic_user_clip_planes = false;
    Expect(Vulkan::ShaderV2::VertexStageHash(vertex) != Vulkan::ShaderV2::VertexStageHash(literal),
           "dynamic and literal clip planes have distinct stage hashes");

    GcnV2::Spirv::ReadyInfo compact{};
    compact.page_shift = 12;
    compact.tsharp_index = true;
    compact.flat_roots = true;
    compact.gpu_flat_prep = true;
    const GcnV2::Spirv::ReadyInfo* layouts[] = {nullptr, &compact};
    for (const auto* ready : layouts) {
        const auto generate = [&](const GcnV2::Spirv::VertexStageInfo& state) {
            return Vulkan::ShaderV2::Generate(
                info, code, Vulkan::ShaderV2::UserDataBindingVertex, &state, nullptr, false,
                nullptr, nullptr, false, false, false, 64, nullptr, nullptr, false, ready);
        };
        const auto first = generate(vertex);
        const auto second = generate(animated);
        if (!first.ok || !second.ok) {
            std::fprintf(stderr, "dynamic clip plane generation: %s (%s)\n",
                         first.reason.c_str(), first.detail.c_str());
            Expect(false, "dynamic clip planes generate for each transport");
            continue;
        }
        Expect(first.spirv == second.spirv, "dynamic clip plane coefficients are absent from SPIR-V");
        std::string validation;
        const bool valid = GcnV2::ValidateModule(first.spirv, validation);
        if (!valid) {
            std::fprintf(stderr, "dynamic clip plane spvValidate: %s\n", validation.c_str());
        }
        Expect(valid, "dynamic clip plane SPIR-V validates");
    }
}

} // namespace

int main() {
    TestReadyModuleCacheRoundTrip();
    TestReadyDynamicBdaGraphics();
    TestDynamicUserClipPlanes();
    return g_failures == 0 ? 0 : 1;
}
