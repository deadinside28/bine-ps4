// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Task 3 regression and invariant suite:
//   1. 12-byte ReadyInlineCompactPush + 64-byte ReadyCompactPassParamsBda SPIR-V & cache keys
//   2. ResolveEffectivePassScale sliced-DCB shadow/offscreen vs scene pass scaling
//   3. HashDynamicBaseState active-only blend_constants / stencil_ref / poly_offset hashing
//   4. Bit-exact ReadyGpuDrawRow delta updates (BB_RECORD_DRAW_DELTA) vs full BuildFlatRow
//   5. GpuWrittenPageTable 64 MiB L1 super-region filter across the full 40-bit guest VA space

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>

#include "gcn/regs.h"
#include "gcn/sharps.h"
#include "vulkan/vk_common.h"
#include "layer/bblayer_gpu_memory.h"
#include "platform/ps4_core_api.h"
#include "render/game_vk_pass_scale.h"
#include "render/gpl_state_cache.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_state.h"
#include "render/pipeline.h"
#include "render/v2_ready.h"
#include "render/v2_ready_flat.h"
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

#include <spirv/unified1/spirv.hpp11>
#ifdef BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.hpp>
#endif

extern "C" {
extern int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t);
extern uint64_t bb_test_memory_generation;
}

namespace {

using namespace GcnV2;
using GcnInst = GcnV2::Inst;

int g_failures = 0;

void Expect(bool ok, std::string_view msg) {
    if (!ok) {
        std::printf("FAIL: %.*s\n", static_cast<int>(msg.size()), msg.data());
        ++g_failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view msg) {
    if (got != want) {
        std::printf("FAIL: %.*s (got 0x%llx, want 0x%llx)\n", static_cast<int>(msg.size()),
                    msg.data(), static_cast<unsigned long long>(got),
                    static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

GcnInst MakeInst(const char* name, Encoding enc, InstCategory cat) {
    GcnInst inst{};
    inst.name = name;
    inst.encoding = enc;
    inst.length = 4;
    inst.format.inst_category = cat;
    return inst;
}

void Src(GcnInst& inst, u32 idx, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.src[idx].field = field;
    inst.src[idx].code = code;
    inst.src[idx].type = type;
    inst.src_count = std::max(inst.src_count, idx + 1u);
}

void Dst(GcnInst& inst, u32 idx, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.dst[idx].field = field;
    inst.dst[idx].code = code;
    inst.dst[idx].type = type;
    inst.dst_count = std::max(inst.dst_count, idx + 1u);
}

GcnInst MakeExp(u32 tgt, u32 en, bool done = true, bool vm = false) {
    GcnInst inst = MakeInst("EXP", Encoding::EXP, InstCategory::Export);
    inst.control.exp.target = tgt;
    inst.control.exp.en = en;
    inst.control.exp.done = done ? 1u : 0u;
    inst.control.exp.vm = vm ? 1u : 0u;
    return inst;
}

bool CompileReadyModule(std::span<const GcnInst> code, Spirv::Stage stage,
                        const Spirv::ReadyInfo& ready, std::vector<u32>& out_words,
                        std::string& out_err) {
    Ps4Abi::CfgState cfg;
    const auto flow = BuildGcnFlowInsts(code);
    if (!cfg.Build(flow, &out_err) || !cfg.ComputeDominators(&out_err) ||
        !cfg.FindLoops(&out_err) || !cfg.Structure(&out_err)) {
        return false;
    }
    Ps4Abi::IrProgram ir;
    Ir::BuildError build_err{};
    if (!Ir::BuildIr(code, cfg, ir, &build_err, false)) {
        out_err = build_err.message;
        return false;
    }
    Plan::Plan plan = Plan::BuildPlan(ir);
    Spirv::Error spv_err{};
    Spirv::VertexStageInfo vs_info{};
    vs_info.clip_disabled = true;
    const Spirv::VertexStageInfo* vs_ptr =
        (stage == Spirv::Stage::Vertex) ? &vs_info : nullptr;
    if (!Spirv::Generate(ir, cfg, plan, stage, out_words, &spv_err, nullptr, 64, nullptr, nullptr,
                         nullptr, 65535, vs_ptr, nullptr, 0, false, true, nullptr, nullptr,
                         nullptr, false, false, 0, &ready)) {
        out_err = spv_err.reason + " " + spv_err.detail;
        return false;
    }
    return true;
}

struct SpirvInspection {
    bool header_ok = false;
    bool has_cap_psb = false;
    bool has_cap_int64 = false;
    bool has_mem_model_psb64 = false;
    bool all_psb_loads_aligned = true;
    bool push_has_block_dec = false;
    u32 push_struct_id = 0;
    std::vector<std::pair<u32, u32>> push_member_offsets; // (member, offset)
    std::vector<u32> push_member_types;
    std::unordered_map<u32, u32> int_widths; // type_id -> bit_width
    std::unordered_set<u32> psb_struct_nonwritable_counts;
    u32 max_nonwritable_12m_struct = 0;
    std::vector<u32> bda_pass_offsets;
};

SpirvInspection InspectAndValidateSpirv(std::span<const u32> words, std::string_view label) {
    SpirvInspection res{};
    if (words.size() < 5u || words[0] != 0x07230203u || words[3] == 0u || words[4] != 0u) {
        Expect(false, std::string(label) + ": invalid SPIR-V header");
        return res;
    }
    res.header_ok = true;

#ifdef BB_HAVE_SPIRV_TOOLS
    {
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_3};
        std::string diag;
        tools.SetMessageConsumer([&diag](spv_message_level_t, const char*,
                                         const spv_position_t& pos, const char* msg) {
            diag += "word " + std::to_string(pos.index) + ": " + (msg ? msg : "") + "\n";
        });
        const bool valid = tools.Validate(words.data(), words.size());
        Expect(valid, std::string(label) + ": spirv-val failed:\n" + diag);
    }
#endif

    u32 push_var_ptr_type = 0;
    std::unordered_map<u32, u32> push_ptr_pointee;
    std::unordered_set<u32> block_structs;
    std::unordered_set<u32> psb_ptr_types;
    std::unordered_set<u32> psb_vars_and_ptrs;
    std::unordered_map<u32, std::vector<std::pair<u32, u32>>> struct_offsets;
    std::unordered_map<u32, u32> struct_nonwritable_members;
    std::unordered_map<u32, std::vector<u32>> struct_member_types;

    for (size_t at = 5; at < words.size();) {
        const u32 len = words[at] >> 16;
        const u32 op = words[at] & 0xFFFFu;
        if (len == 0 || at + len > words.size()) {
            Expect(false, std::string(label) + ": truncated SPIR-V instruction");
            break;
        }
        switch (spv::Op(op)) {
        case spv::Op::OpCapability:
            if (len >= 2) {
                if (words[at + 1] == u32(spv::Capability::PhysicalStorageBufferAddresses)) {
                    res.has_cap_psb = true;
                } else if (words[at + 1] == u32(spv::Capability::Int64)) {
                    res.has_cap_int64 = true;
                }
            }
            break;
        case spv::Op::OpMemoryModel:
            if (len >= 3 &&
                words[at + 1] == u32(spv::AddressingModel::PhysicalStorageBuffer64) &&
                words[at + 2] == u32(spv::MemoryModel::GLSL450)) {
                res.has_mem_model_psb64 = true;
            }
            break;
        case spv::Op::OpDecorate:
            if (len >= 3 && words[at + 2] == u32(spv::Decoration::Block)) {
                block_structs.insert(words[at + 1]);
            }
            break;
        case spv::Op::OpMemberDecorate:
            if (len >= 5 && words[at + 3] == u32(spv::Decoration::Offset)) {
                struct_offsets[words[at + 1]].emplace_back(words[at + 2], words[at + 4]);
            } else if (len >= 4 && words[at + 3] == u32(spv::Decoration::NonWritable)) {
                struct_nonwritable_members[words[at + 1]]++;
            }
            break;
        case spv::Op::OpTypeInt:
            if (len >= 4) {
                res.int_widths[words[at + 1]] = words[at + 2];
            }
            break;
        case spv::Op::OpTypeStruct:
            if (len >= 2) {
                std::vector<u32> mtypes;
                for (u32 i = 2; i < len; ++i) {
                    mtypes.push_back(words[at + i]);
                }
                struct_member_types[words[at + 1]] = std::move(mtypes);
            }
            break;
        case spv::Op::OpTypePointer:
            if (len >= 4) {
                if (words[at + 2] == u32(spv::StorageClass::PushConstant)) {
                    push_ptr_pointee[words[at + 1]] = words[at + 3];
                } else if (words[at + 2] == u32(spv::StorageClass::PhysicalStorageBuffer)) {
                    psb_ptr_types.insert(words[at + 1]);
                }
            }
            break;
        case spv::Op::OpVariable:
            if (len >= 4 && words[at + 3] == u32(spv::StorageClass::PushConstant)) {
                push_var_ptr_type = words[at + 1];
                if (auto it = push_ptr_pointee.find(push_var_ptr_type);
                    it != push_ptr_pointee.end()) {
                    res.push_struct_id = it->second;
                }
            }
            break;
        case spv::Op::OpConvertUToPtr:
        case spv::Op::OpAccessChain:
        case spv::Op::OpInBoundsAccessChain:
        case spv::Op::OpBitcast:
            if (len >= 3 && psb_ptr_types.contains(words[at + 1])) {
                psb_vars_and_ptrs.insert(words[at + 2]);
            }
            break;
        case spv::Op::OpLoad:
            if (len >= 4 && psb_vars_and_ptrs.contains(words[at + 3])) {
                if (len < 6 ||
                    (words[at + 4] & u32(spv::MemoryAccessMask::Aligned)) == 0u ||
                    !std::has_single_bit(words[at + 5])) {
                    res.all_psb_loads_aligned = false;
                }
            }
            break;
        case spv::Op::OpStore:
            if (len >= 3 && psb_vars_and_ptrs.contains(words[at + 1])) {
                if (len < 5 ||
                    (words[at + 3] & u32(spv::MemoryAccessMask::Aligned)) == 0u ||
                    !std::has_single_bit(words[at + 4])) {
                    res.all_psb_loads_aligned = false;
                }
            }
            break;
        default:
            break;
        }
        at += len;
    }

    if (res.push_struct_id != 0) {
        res.push_has_block_dec = block_structs.contains(res.push_struct_id);
        res.push_member_offsets = struct_offsets[res.push_struct_id];
        res.push_member_types = struct_member_types[res.push_struct_id];
    }
    for (const auto& [st_id, nw_cnt] : struct_nonwritable_members) {
        if (nw_cnt == 12u && struct_member_types[st_id].size() == 12u &&
            block_structs.contains(st_id)) {
            res.max_nonwritable_12m_struct = st_id;
            for (const auto& [m, off] : struct_offsets[st_id]) {
                (void)m;
                res.bda_pass_offsets.push_back(off);
            }
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// 1. 12-byte ReadyInlineCompactPush SPIR-V + ReadyCompactPassParamsBda + Cache Keys
// ---------------------------------------------------------------------------
void TestPassParamsBdaSpirvAndCacheKey() {
    static_assert(sizeof(Shader::AbiV2::ReadyCompactPassParamsBda) == 64);
    static_assert(alignof(Shader::AbiV2::ReadyCompactPassParamsBda) == 64);
    static_assert(sizeof(Shader::AbiV2::ReadyInlineCompactPush) == 12);
    static_assert(Shader::AbiV2::ReadyInlineCompactPassBdaOffset == 0);
    static_assert(Shader::AbiV2::ReadyInlineCompactDrawIdOffset == 8);
    static_assert(Shader::AbiV2::ReadyInlineCompactPushBytes == 12);

    Shader::AbiV2::ReadyInlineCompactPush push{};
    push.SetPassParamsBda(0x00007F12'345678C0ull);
    push.draw_id = 0x13579BDFu;
    ExpectEq(push.PassParamsBda(), 0x00007F12'345678C0ull, "ReadyInlineCompactPush BDA roundtrip");
    u64 raw_bda = 0;
    u32 raw_draw = 0;
    std::memcpy(&raw_bda, reinterpret_cast<const u8*>(&push) + 0, sizeof(raw_bda));
    std::memcpy(&raw_draw, reinterpret_cast<const u8*>(&push) + 8, sizeof(raw_draw));
    ExpectEq(raw_bda, 0x00007F12'345678C0ull, "u64 pass_params_bda at offset 0");
    ExpectEq(raw_draw, 0x13579BDFu, "u32 draw_id at offset 8");

    // Build a Ready compact vertex shader reading root constants + viewport transform.
    GcnInst root = MakeInst("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    root.control.smrd.imm = 1;
    root.control.smrd.count = 4;
    Src(root, 0, OperandField::ScalarGPR, 0);
    Dst(root, 0, OperandField::ScalarGPR, 8);
    GcnInst pos = MakeExp(12, 0xF);
    for (u32 i = 0; i < 4; ++i) {
        Src(pos, i, OperandField::VectorGPR, 8 + i);
    }
    GcnInst end = MakeInst("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> vs_code{root, pos, end};

    Spirv::ReadyInfo ready{16};
    ready.tsharp_index = true;
    ready.flat_roots = true;
    ready.gpu_flat_prep = true;
    ready.allow_images = true;

    // Mode A: BB_PASS_PARAMS_BDA=1
    Spirv::SetPassParamsBdaRuntimeUsable(true);
    Spirv::ReadyInfo ready_bda = ready;
    ready_bda.gpu_flat_prep = true; // captures PassParamsBdaActive() == true -> bit 1 set!
    ExpectEq(u64(ready_bda.gpu_flat_prep), 1ull | (1ull << 10), "ReadyGpuFlatPrepFlag encodes bit0|bit10 under BDA=1");

    std::vector<u32> words_bda;
    std::string err_bda;
    Expect(CompileReadyModule(vs_code, Spirv::Stage::Vertex, ready_bda, words_bda, err_bda),
           "CompileReadyModule BDA=1 builds: " + err_bda);

    const SpirvInspection insp_bda = InspectAndValidateSpirv(words_bda, "BDA=1 compact VS");
    Expect(insp_bda.header_ok, "BDA=1 valid SPIR-V header");
    Expect(insp_bda.has_cap_psb && insp_bda.has_cap_int64 && insp_bda.has_mem_model_psb64,
           "BDA=1 declares PhysicalStorageBufferAddresses, Int64, and PhysicalStorageBuffer64");
    Expect(insp_bda.all_psb_loads_aligned,
           "BDA=1 all PhysicalStorageBuffer OpLoad/OpStore carry power-of-two Aligned");
    Expect(insp_bda.push_has_block_dec, "BDA=1 PushConstant struct has Block decoration");
    ExpectEq(insp_bda.push_member_offsets.size(), 2u,
             "BDA=1 PushConstant block has exactly 2 members (12 bytes)");
    if (insp_bda.push_member_offsets.size() == 2u && insp_bda.push_member_types.size() == 2u) {
        ExpectEq(insp_bda.push_member_offsets[0].first, 0u, "member 0 index");
        ExpectEq(insp_bda.push_member_offsets[0].second, 0u, "pass_params_bda @ Offset 0");
        ExpectEq(insp_bda.push_member_offsets[1].first, 1u, "member 1 index");
        ExpectEq(insp_bda.push_member_offsets[1].second, 8u, "draw_id @ Offset 8");
        ExpectEq(insp_bda.int_widths.at(insp_bda.push_member_types[0]), 64u,
                 "member 0 is 64-bit integer");
        ExpectEq(insp_bda.int_widths.at(insp_bda.push_member_types[1]), 32u,
                 "member 1 is 32-bit integer");
    }
    Expect(insp_bda.max_nonwritable_12m_struct != 0u,
           "BDA=1 declares 12-member NonWritable PSB ReadyCompactPassParamsBda block");
    if (insp_bda.bda_pass_offsets.size() == 12u) {
        for (u32 i = 0; i < 12u; ++i) {
            ExpectEq(insp_bda.bda_pass_offsets[i], i * 4u,
                     "ReadyCompactPassParamsBda member offset");
        }
    }

    // Mode B: BB_PASS_PARAMS_BDA=0 fallback
    Spirv::SetPassParamsBdaRuntimeUsable(false);
    Spirv::ReadyInfo ready_legacy = ready;
    ready_legacy.gpu_flat_prep = true; // captures PassParamsBdaActive() == false -> bit 0 only!
    ExpectEq(u64(ready_legacy.gpu_flat_prep), 1ull,
             "ReadyGpuFlatPrepFlag encodes bit0 only under BDA=0");

    std::vector<u32> words_legacy;
    std::string err_legacy;
    Expect(CompileReadyModule(vs_code, Spirv::Stage::Vertex, ready_legacy, words_legacy,
                              err_legacy),
           "CompileReadyModule BDA=0 builds: " + err_legacy);
    Spirv::ResetPassParamsBdaRuntimeUsable();

    const SpirvInspection insp_legacy = InspectAndValidateSpirv(words_legacy, "BDA=0 legacy VS");
    Expect(insp_legacy.header_ok && insp_legacy.all_psb_loads_aligned,
           "BDA=0 legacy SPIR-V valid and PSB-aligned");
    ExpectEq(insp_legacy.push_member_offsets.size(), 13u,
             "BDA=0 PushConstant block has 13 members (offsets 0..48)");

    // Verify cache key separation between BB_PASS_PARAMS_BDA=1 and BB_PASS_PARAMS_BDA=0!
    const u64 gpl_flags_bda = Vulkan::ShaderV2::ComputeGplStateReadyFlags(ready_bda);
    const u64 gpl_flags_legacy = Vulkan::ShaderV2::ComputeGplStateReadyFlags(ready_legacy);
    Expect(gpl_flags_bda != gpl_flags_legacy,
           "ComputeGplStateReadyFlags differs between BB_PASS_PARAMS_BDA=1 and =0");
    ExpectEq(gpl_flags_bda ^ gpl_flags_legacy, 1ull << 24,
             "ComputeGplStateReadyFlags bit 24 distinguishes 12B BDA ABI");

    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_flag_bda{true, true};
    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_flag_legacy{true, false};
    const u64 stage_state_bda = u64(stage_flag_bda) << 23;
    const u64 stage_state_legacy = u64(stage_flag_legacy) << 23;
    Expect(stage_state_bda != stage_state_legacy,
           "StageState module cache key differs between BB_PASS_PARAMS_BDA=1 and =0");
}

// ---------------------------------------------------------------------------
// 2. ResolveEffectivePassScale with target_width == 0 && target_height == 0
// ---------------------------------------------------------------------------
void TestResolveEffectivePassScaleSlicedFix() {
    using Vulkan::GameVkDirect::PassScaleInput;
    using Vulkan::GameVkDirect::PassScaleOutput;
    using Vulkan::GameVkDirect::ResolveEffectivePassScale;

    PassScaleInput base{};
    base.scale_key_enabled = true;
    base.scale_predict_enabled = true;
    base.ui_scale_fix_enabled = false;
    base.sliced_fix_enabled = true;
    base.env_target_scale = {2.0f, 2.0f};
    base.env_scene_size = (1080u << 16) | 1920u;
    base.env_configured_scene_scale = {2.0f, 2.0f};
    base.env_configured_scene_size = (1080u << 16) | 1920u;
    base.scene_guest_width = 1920u;
    base.scene_guest_height = 1080u;
    base.target_width = 0u;
    base.target_height = 0u;

    // 2a. Sliced 2048x2048 shadow cascade (ps == 0, no colour output) while scene is 1920x1080 @ 2x.
    {
        PassScaleInput shadow = base;
        shadow.inferred_width = 2048u;
        shadow.inferred_height = 2048u;
        shadow.has_ps = false;
        shadow.has_color_output = false;
        const PassScaleOutput out = ResolveEffectivePassScale(shadow);
        Expect(out.scale[0] == 1.0f && out.scale[1] == 1.0f,
               "sliced 2048x2048 shadow pass resolves 1:1 scale instead of 2:2");
        ExpectEq(out.scene_size, 0u, "sliced 2048x2048 shadow pass clears scene_size");

        // Rollback check (=0): reproduces old 2.0x behaviour.
        shadow.sliced_fix_enabled = false;
        const PassScaleOutput old_out = ResolveEffectivePassScale(shadow);
        Expect(old_out.scale[0] == 2.0f && old_out.scale[1] == 2.0f,
               "sliced_fix=0 preserves legacy fallback");
    }

    // 2b. Sliced 1024x1024 offscreen colour pass (has_ps == true, has_color_output == true).
    {
        PassScaleInput offscreen = base;
        offscreen.inferred_width = 1024u;
        offscreen.inferred_height = 1024u;
        offscreen.has_ps = true;
        offscreen.has_color_output = true;
        const PassScaleOutput out = ResolveEffectivePassScale(offscreen);
        Expect(out.scale[0] == 1.0f && out.scale[1] == 1.0f,
               "sliced 1024x1024 offscreen pass resolves 1:1 scale");
        ExpectEq(out.scene_size, 0u, "sliced 1024x1024 offscreen pass clears scene_size");
    }

    // 2c. Sliced depth-only pass without known viewport match (has_ps == false, inferred == 0).
    {
        PassScaleInput depth_only = base;
        depth_only.inferred_width = 0u;
        depth_only.inferred_height = 0u;
        depth_only.has_ps = false;
        depth_only.has_color_output = false;
        const PassScaleOutput out = ResolveEffectivePassScale(depth_only);
        Expect(out.scale[0] == 1.0f && out.scale[1] == 1.0f,
               "sliced unknown-extent depth-only pass resolves 1:1 scale");
    }

    // 2d. Genuine sliced 1920x1080 scene colour pass preserves (2.0, 2.0) scale and scene_size!
    {
        PassScaleInput scene = base;
        scene.inferred_width = 1920u;
        scene.inferred_height = 1080u;
        scene.has_ps = true;
        scene.has_color_output = true;
        const PassScaleOutput out = ResolveEffectivePassScale(scene);
        Expect(out.scale[0] == 2.0f && out.scale[1] == 2.0f,
               "sliced 1920x1080 scene pass preserves 2:2 scale");
        ExpectEq(out.scene_size, (1080u << 16) | 1920u,
                 "sliced 1920x1080 scene pass preserves scene_size");
    }

    // 2e. Genuine sliced 1920x1080 scene Z-prepass (ps == 0, inferred == 1920x1080) preserves 2:2!
    {
        PassScaleInput zprepass = base;
        zprepass.inferred_width = 1920u;
        zprepass.inferred_height = 1080u;
        zprepass.has_ps = false;
        zprepass.has_color_output = false;
        const PassScaleOutput out = ResolveEffectivePassScale(zprepass);
        Expect(out.scale[0] == 2.0f && out.scale[1] == 2.0f,
               "sliced 1920x1080 Z-prepass preserves 2:2 scene scale");
    }

    // 2f. Depth-only 2048x2048 shadow map with stale raw_cb0_addr == ui_color_addr resolves 1:1
    //     under sliced_fix_enabled=true (instead of false-positive UI scale).
    {
        PassScaleInput shadow_ui_stale{};
        shadow_ui_stale.scale_key_enabled = true;
        shadow_ui_stale.scale_predict_enabled = true;
        shadow_ui_stale.ui_scale_fix_enabled = false;
        shadow_ui_stale.sliced_fix_enabled = true;
        shadow_ui_stale.cb0_addr = 0u;
        shadow_ui_stale.raw_cb0_addr = 0x10000000ull;
        shadow_ui_stale.db_addr = 0x20000000ull;
        shadow_ui_stale.target_width = 2048u;
        shadow_ui_stale.target_height = 2048u;
        shadow_ui_stale.env_ui_color_addr = 0x10000000ull;
        shadow_ui_stale.env_ui_depth_addr = 0x11000000ull;
        shadow_ui_stale.env_ui_guest_width = 768u;
        shadow_ui_stale.env_ui_guest_height = 512u;
        shadow_ui_stale.env_ui_output_width = 1280u;
        shadow_ui_stale.env_ui_output_height = 800u;
        shadow_ui_stale.has_ps = false;
        shadow_ui_stale.has_color_output = false;
        const PassScaleOutput out = ResolveEffectivePassScale(shadow_ui_stale);
        Expect(out.scale[0] == 1.0f && out.scale[1] == 1.0f,
               "depth-only 2048x2048 shadow map with stale UI cb0 resolves 1:1");
        ExpectEq(out.scene_size, 0u, "depth-only shadow map keeps scene_size=0");
    }
}

// ---------------------------------------------------------------------------
// 3. HashDynamicBaseState with BB_DYN_HASH_ACTIVE_ONLY=1
// ---------------------------------------------------------------------------
void TestHashDynamicBaseStateActiveOnly() {
    Expect(Vulkan::GameVkDirect::DynHashActiveOnlyEnabled(),
           "BB_DYN_HASH_ACTIVE_ONLY enabled by default");

    Gcn::Regs regs{};
    regs.SetDefaults();
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.ps_program.address = 0x1000u;
    regs.color_shader_mask.raw = 0xFu;
    regs.color_target_mask.raw = 0xFu;
    regs.color_buffers[0].base_address = 0x2000u;
    regs.color_buffers[0].attrib.tile_mode_index = Gcn::TileMode(8u);
    regs.color_buffers[0].info.format = u32(Gcn::DataFormat::Format8_8_8_8);

    // 3a. Blend disabled: changing blend_constants must NOT change HashDynamicBaseState.
    regs.blend_control[0].enable = 0u;
    regs.blend_constants = {0.0f, 0.0f, 0.0f, 0.0f};
    const u64 h_no_blend_0 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    regs.blend_constants = {0.25f, 0.5f, 0.75f, 1.0f};
    const u64 h_no_blend_1 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    ExpectEq(h_no_blend_1, h_no_blend_0,
             "blend_constants ignored when blend is disabled");

    // 3b. Blend enabled with SRC_ALPHA / ONE_MINUS_SRC_ALPHA: blend_constants still ignored!
    regs.blend_control[0].enable = 1u;
    regs.blend_control[0].color_src_factor = Gcn::BlendControl::BlendFactor::SrcAlpha;
    regs.blend_control[0].color_dst_factor = Gcn::BlendControl::BlendFactor::OneMinusSrcAlpha;
    regs.blend_control[0].color_func = Gcn::BlendControl::BlendFunc::Add;
    regs.blend_control[0].separate_alpha_blend = 1u;
    regs.blend_control[0].alpha_src_factor = Gcn::BlendControl::BlendFactor::One;
    regs.blend_control[0].alpha_dst_factor = Gcn::BlendControl::BlendFactor::Zero;
    regs.blend_control[0].alpha_func = Gcn::BlendControl::BlendFunc::Add;

    regs.blend_constants = {0.1f, 0.2f, 0.3f, 0.4f};
    const u64 h_alpha_0 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    regs.blend_constants = {0.9f, 0.8f, 0.7f, 0.6f};
    const u64 h_alpha_1 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    ExpectEq(h_alpha_1, h_alpha_0,
             "blend_constants ignored for SRC_ALPHA / ONE_MINUS_SRC_ALPHA");

    // 3c. CONSTANT_COLOR on inactive target 2 (color_target_mask has only target 0) is ignored!
    regs.blend_control[2].enable = 1u;
    regs.blend_control[2].color_src_factor = Gcn::BlendControl::BlendFactor::ConstantColor;
    regs.blend_control[2].color_dst_factor = Gcn::BlendControl::BlendFactor::Zero;
    regs.blend_control[2].color_func = Gcn::BlendControl::BlendFunc::Add;
    regs.blend_constants = {0.1f, 0.2f, 0.3f, 0.4f};
    const u64 h_inactive_0 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    regs.blend_constants = {0.5f, 0.6f, 0.7f, 0.8f};
    const u64 h_inactive_1 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    ExpectEq(h_inactive_1, h_inactive_0,
             "CONSTANT_COLOR on unbound/masked target 2 does not hash blend_constants");

    // 3d. CONSTANT_COLOR on active target 0 MUST change HashDynamicBaseState!
    regs.blend_control[0].color_src_factor = Gcn::BlendControl::BlendFactor::ConstantColor;
    regs.blend_constants = {0.1f, 0.2f, 0.3f, 0.4f};
    const u64 h_const_0 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    regs.blend_constants = {0.5f, 0.2f, 0.3f, 0.4f};
    const u64 h_const_1 = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    Expect(h_const_0 != h_const_1,
           "blend_constants changes HashDynamicBaseState when active target uses CONSTANT_COLOR");

    // 3e. Stencil disabled and poly_offset disabled ignore stale stencil_ref & poly_offset words.
    regs.depth_control.stencil_enable = 0u;
    regs.polygon_control.enable_polygon_offset_front = 0u;
    regs.polygon_control.enable_polygon_offset_back = 0u;
    regs.polygon_control.enable_polygon_offset_para = 0u;
    const u64 h_clean = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    regs.stencil_ref_front.stencil_test_val = 0x77u;
    regs.poly_offset.front_offset = 4.0f;
    regs.poly_offset.depth_bias = 12.0f;
    const u64 h_stale = Vulkan::GameVkDirect::HashDynamicBaseState(regs);
    ExpectEq(h_stale, h_clean,
             "inactive stencil_ref and poly_offset do not change HashDynamicBaseState");
}

// ---------------------------------------------------------------------------
// 4. Bit-exact ReadyGpuDrawRow delta updates (BB_RECORD_DRAW_DELTA) vs BuildFlatRow
// ---------------------------------------------------------------------------
struct ScopedSlabMapping {
    void* mapped_ptr = MAP_FAILED;
    uintptr_t base = 0;
    u64 size = 0;
    int (*prev_is_mapped)(uintptr_t, uint64_t) = nullptr;
    BineGuestMemoryOps guest_ops{};

    static inline uintptr_t s_base = 0;
    static inline u64 s_size = 0;

    static int IsMappedHook(uintptr_t addr, uint64_t bytes) {
        if (bytes == 0) {
            return 1;
        }
        if (addr >= s_base && bytes <= s_size && (addr - s_base) <= (s_size - bytes)) {
            return 1;
        }
        return 0;
    }

    static const uint64_t* MemGenHook() {
        return &bb_test_memory_generation;
    }

    explicit ScopedSlabMapping(u64 bytes) : size(bytes) {
        // Map inside 40-bit PS4 guest VA space (< 1 TiB) so 40-bit Gcn::Buffer::base_address holds it whole.
        for (u64 try_va = 0x0000'0040'0000'0000ull; try_va < (1ull << 39);
             try_va += 0x0000'0004'0000'0000ull) {
            void* p = ::mmap(reinterpret_cast<void*>(try_va), bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                if ((reinterpret_cast<uintptr_t>(p) + bytes) <= (1ull << 40)) {
                    mapped_ptr = p;
                    base = reinterpret_cast<uintptr_t>(p);
                    break;
                }
                ::munmap(p, bytes);
            }
        }
        Expect(mapped_ptr != MAP_FAILED && base != 0, "40-bit guest slab mmap succeeded");
        s_base = base;
        s_size = size;
        prev_is_mapped = bb_test_memory_is_mapped;
        bb_test_memory_is_mapped = &IsMappedHook;
        bb_test_memory_generation += 2;
        guest_ops.struct_size = sizeof(guest_ops);
        guest_ops.abi_version = BINE_FRONTEND_ABI_VERSION;
        guest_ops.is_mapped = &IsMappedHook;
        guest_ops.memory_generation = &MemGenHook;
        BinePs4::RegisterFrontendTables(&guest_ops, nullptr, nullptr, nullptr);
        BineHost::RegisterGuestMemory(&guest_ops);
    }

    ~ScopedSlabMapping() {
        bb_test_memory_is_mapped = prev_is_mapped;
        bb_test_memory_generation += 2;
        if (mapped_ptr != MAP_FAILED) {
            ::munmap(mapped_ptr, size);
        }
        s_base = 0;
        s_size = 0;
    }
};

class TestReadyPipeline final : public Vulkan::Pipeline {
public:
    TestReadyPipeline(const Vulkan::Instance& inst, Vulkan::Scheduler& sched,
                      Vulkan::DescriptorHeap& heap, const Shader::Profile& prof)
        : Vulkan::Pipeline(inst, sched, heap, prof, false) {
        const u32 vs = u32(Shader::SwStage::Vertex);
        const u32 ps = u32(Shader::SwStage::Fragment);
        v2_stages = (1u << vs) | (1u << ps) | Shader::AbiV2::ReadyStageBit;

        // VS roots: root 0 (256B per-pass CB), root 2 (128B per-object CB)
        v2_ready_root_masks[vs] = (1u << 0) | (1u << 2);
        v2_ready_root_bytes[vs][0] = 256u;
        v2_ready_root_bytes[vs][2] = 128u;

        // PS roots: root 0 (256B material CB), root 4 (64B light CB)
        v2_ready_root_masks[ps] = (1u << 0) | (1u << 4);
        v2_ready_root_bytes[ps][0] = 256u;
        v2_ready_root_bytes[ps][4] = 64u;

        // Nested SRT in VS (from root pair s[12:13], ptr_offset 16, 128 bytes)
        v2_ready_nested_srts[vs].push_back(
            Vulkan::ShaderV2::ReadyNestedSrtSpan{.root = 12u, .ptr_offset = 16u, .bytes = 128u});

        // VS V# 0: inline in s[4..7]
        Vulkan::ShaderV2::DescriptorBinding vs_inline_vb{};
        vs_inline_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
        vs_inline_vb.dwords = 4u;
        vs_inline_vb.table_index = 0u;
        vs_inline_vb.table_mask = 0u;
        vs_inline_vb.source = {4u, 5u, 6u, 7u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        v2_descriptors[vs].push_back(vs_inline_vb);
        v2_stage_summaries[vs].non_image_descriptors.push_back(0u);

        // VS V# 1: SRT-table-sourced from s[8:9] at byte offset 32..44
        Vulkan::ShaderV2::DescriptorBinding vs_srt_vb{};
        vs_srt_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
        vs_srt_vb.dwords = 4u;
        vs_srt_vb.table_index = 1u;
        vs_srt_vb.table_mask = 0xFu;
        vs_srt_vb.source = {8u, 8u, 8u, 8u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        vs_srt_vb.table_offset = {32u, 36u, 40u, 44u, 0u, 0u, 0u, 0u};
        v2_descriptors[vs].push_back(vs_srt_vb);
        v2_stage_summaries[vs].non_image_descriptors.push_back(1u);

        // PS V# 10 (extended V# slot in ReadyFlatExtArgs!): inline in ps_ud[6..9]
        Vulkan::ShaderV2::DescriptorBinding ps_ext_vb{};
        ps_ext_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
        ps_ext_vb.dwords = 4u;
        ps_ext_vb.table_index = 10u;
        ps_ext_vb.table_mask = 0u;
        ps_ext_vb.source = {6u, 7u, 8u, 9u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        v2_descriptors[ps].push_back(ps_ext_vb);
        v2_stage_summaries[ps].non_image_descriptors.push_back(0u);
    }
};

void WriteSharpWords(u32 (&dst)[4], u64 base_va, u32 stride, u32 num_records) {
    Gcn::Buffer sharp{};
    sharp.base_address = base_va & 0xFFFFFFFFFFFFull;
    sharp.stride = stride;
    sharp.num_records = num_records;
    sharp.data_format = u32(Gcn::DataFormat::Format32_32_32_32);
    sharp.num_format = u32(Gcn::NumberFormat::Float);
    std::memcpy(dst, &sharp, sizeof(sharp));
}

void TestFlatRowDeltaBitwiseEquivalence() {
    constexpr u64 kSlabBytes = 8ull << 20; // 8 MiB
    ScopedSlabMapping slab{kSlabBytes};
    const u64 slab_va = static_cast<u64>(slab.base) & 0xFFFFFFFFFFFFull;
    constexpr VkDeviceAddress kMirrorDeviceBase = 0x0000BDA0'00000000ull;
    int mirror_owner = 0;

    auto& mem = BbLayer::GpuMemory::Get();
    const u32 blk_shift = mem.BlockShift();
    const u64 first_blk = slab_va >> blk_shift;
    const u64 end_blk = ((slab_va + kSlabBytes - 1ull) >> blk_shift) + 1ull;
    mem.AddMirror(slab_va, kSlabBytes, reinterpret_cast<VkBuffer>(uintptr_t{0x1234}),
                  kMirrorDeviceBase, &mirror_owner);
    mem.MarkValid(first_blk, end_blk);
    Vulkan::V2Ready::SetFlatRootsUsableForTest(1);

    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestReadyPipeline pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                           *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                           *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof};

    // Populate two SRT tables and two nested SRT tables inside the mapped slab.
    const u64 srt_table_a = slab_va + 0x10000ull;
    const u64 srt_table_b = slab_va + 0x20000ull;
    u32 sharp_a[4]{}, sharp_b[4]{};
    WriteSharpWords(sharp_a, slab_va + 0x100000ull, 16u, 64u);
    WriteSharpWords(sharp_b, slab_va + 0x200000ull, 16u, 128u);
    std::memcpy(reinterpret_cast<void*>(srt_table_a + 32u), sharp_a, sizeof(sharp_a));
    std::memcpy(reinterpret_cast<void*>(srt_table_b + 32u), sharp_b, sizeof(sharp_b));

    const u64 nested_outer_a = slab_va + 0x30000ull;
    const u64 nested_outer_b = slab_va + 0x40000ull;
    const u64 nested_inner_a = slab_va + 0x38000ull;
    const u64 nested_inner_b = slab_va + 0x48000ull;
    const u32 inner_a_words[2]{u32(nested_inner_a), u32(nested_inner_a >> 32)};
    const u32 inner_b_words[2]{u32(nested_inner_b), u32(nested_inner_b >> 32)};
    std::memcpy(reinterpret_cast<void*>(nested_outer_a + 16u), inner_a_words, 8u);
    std::memcpy(reinterpret_cast<void*>(nested_outer_b + 16u), inner_b_words, 8u);

    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    auto set_ptr = [](std::array<u32, 16>& ud, u32 slot, u64 addr) {
        ud[slot] = u32(addr);
        ud[slot + 1u] = u32(addr >> 32);
    };
    auto set_inline_vb = [](std::array<u32, 16>& ud, u32 slot, u64 addr, u32 stride, u32 recs) {
        u32 w[4]{};
        WriteSharpWords(w, addr, stride, recs);
        for (u32 i = 0; i < 4u; ++i) {
            ud[slot + i] = w[i];
        }
    };

    set_ptr(vs_ud, 0u, slab_va + 0x50000ull);
    set_ptr(vs_ud, 2u, slab_va + 0x60000ull);
    set_inline_vb(vs_ud, 4u, slab_va + 0x300000ull, 16u, 32u);
    set_ptr(vs_ud, 8u, srt_table_a);
    set_ptr(vs_ud, 12u, nested_outer_a);

    set_ptr(ps_ud, 0u, slab_va + 0x70000ull);
    set_ptr(ps_ud, 4u, slab_va + 0x80000ull);
    set_inline_vb(ps_ud, 6u, slab_va + 0x400000ull, 4u, 256u);

    Vulkan::V2Ready::FlatRowDepMap dep{};
    Vulkan::V2Ready::BuildFlatRowDepMap(pipe, false, true, dep);
    Expect(dep.valid, "FlatRowDepMap valid for single-stage Ready pipeline");

    // Verify GetCachedFlatRowDepMap matches BuildFlatRowDepMap bit-for-bit across all 4
    // (want_pull, want_ext) combinations and returns the same cached instance on repeat calls.
    for (const bool wp : {false, true}) {
        for (const bool we : {false, true}) {
            Vulkan::V2Ready::FlatRowDepMap ref_dep{};
            Vulkan::V2Ready::BuildFlatRowDepMap(pipe, wp, we, ref_dep);
            const Vulkan::V2Ready::FlatRowDepMap& cached_a =
                Vulkan::V2Ready::GetCachedFlatRowDepMap(pipe, wp, we);
            const Vulkan::V2Ready::FlatRowDepMap& cached_b =
                Vulkan::V2Ready::GetCachedFlatRowDepMap(pipe, wp, we);
            Expect(&cached_a == &cached_b,
                   "GetCachedFlatRowDepMap returns identical cached pointer on repeat calls");
            Expect(std::memcmp(&cached_a, &ref_dep, sizeof(ref_dep)) == 0,
                   "GetCachedFlatRowDepMap matches BuildFlatRowDepMap bit-for-bit");
        }
    }

    Shader::AbiV2::ReadyFlatArgs delta_flat{};
    Shader::AbiV2::ReadyFlatExtArgs delta_ext{};
    const bool init_ok =
        Vulkan::V2Ready::BuildFlatRowForTest(pipe, vs_ud, ps_ud, delta_flat, {}, &delta_ext);
    Expect(init_ok, "Initial BuildFlatRowForTest resolved non-zero BDA entries");
    Expect(delta_flat.vs_root_bda[0] != 0 && delta_flat.vs_root_bda[2] != 0,
           "Initial VS roots resolved");
    Expect(delta_flat.vs_vsharp[0].d1_tag != 0 && delta_flat.vs_vsharp[1].d1_tag != 0,
           "Initial VS inline and SRT V# resolved");
    Expect(delta_ext.vs_nested_bda[0] != 0 && delta_ext.ps_vsharp_ext[2].d1_tag != 0,
           "Initial VS nested SRT and PS ext V# slot 10 resolved");

    auto verify_delta_step = [&](std::string_view step_name, u16 changed_vs, u16 changed_ps) {
        const bool delta_ret = Vulkan::V2Ready::UpdateFlatRowDeltaForTest(
            pipe, dep, changed_vs, changed_ps, vs_ud, ps_ud, delta_flat, {}, &delta_ext);
        Shader::AbiV2::ReadyFlatArgs ref_flat{};
        Shader::AbiV2::ReadyFlatExtArgs ref_ext{};
        const bool ref_ret =
            Vulkan::V2Ready::BuildFlatRowForTest(pipe, vs_ud, ps_ud, ref_flat, {}, &ref_ext);
        ExpectEq(u64(delta_ret), u64(ref_ret), std::string(step_name) + ": bool return parity");
        Expect(std::memcmp(&delta_flat, &ref_flat, sizeof(ref_flat)) == 0,
               std::string(step_name) + ": ReadyFlatArgs bit-for-bit identical to BuildFlatRow");
        Expect(std::memcmp(&delta_ext, &ref_ext, sizeof(ref_ext)) == 0,
               std::string(step_name) + ": ReadyFlatExtArgs bit-for-bit identical to BuildFlatRow");
    };

    // Step A: Per-object CBV pointer change in vs_ud[2..3] (single root pair, 1-2 SGPRs).
    set_ptr(vs_ud, 2u, slab_va + 0x64000ull);
    verify_delta_step("per-object vs_ud[2..3] CBV update", u16(3u << 2), 0u);

    // Step B: Single low-32-bit SGPR change in vs_ud[2] + PS root change in ps_ud[4].
    vs_ud[2] = u32((slab_va + 0x68000ull) & 0xFFFFFFFFull);
    ps_ud[4] = u32((slab_va + 0x84000ull) & 0xFFFFFFFFull);
    verify_delta_step("1-SGPR vs_ud[2] + 1-SGPR ps_ud[4] update", u16(1u << 2), u16(1u << 4));

    // Step C: Inline V# size/base change in vs_ud[4..6] + extended PS V# change in ps_ud[6..8].
    set_inline_vb(vs_ud, 4u, slab_va + 0x350000ull, 16u, 96u);
    set_inline_vb(ps_ud, 6u, slab_va + 0x450000ull, 4u, 512u);
    verify_delta_step("inline V# + ext V# update", u16(0xFu << 4), u16(0xFu << 6));

    // Step D: SRT table pointer switch in vs_ud[8..9] + nested SRT switch in vs_ud[12..13].
    set_ptr(vs_ud, 8u, srt_table_b);
    set_ptr(vs_ud, 12u, nested_outer_b);
    verify_delta_step("SRT V# table + nested SRT pointer switch",
                      u16((3u << 8) | (3u << 12)), 0u);

    // Step E: Nulling a root and V# (verifies stale entries are zeroed cleanly in delta mode!).
    set_ptr(vs_ud, 2u, 0ull);
    set_inline_vb(vs_ud, 4u, 0ull, 0u, 0u);
    set_ptr(vs_ud, 12u, 0ull);
    verify_delta_step("nulling root + V# + nested SRT",
                      u16((3u << 2) | (0xFu << 4) | (3u << 12)), 0u);

    // Step F: Unused SGPR mutation (vs_ud[14..15], ps_ud[14..15]) no-op fast path.
    vs_ud[14] = 0xDEADBEEFu;
    ps_ud[15] = 0xCAFEBABEu;
    verify_delta_step("unused SGPR fast no-op", u16(3u << 14), u16(3u << 14));

    Vulkan::V2Ready::SetFlatRootsUsableForTest(-1);
    mem.MarkInvalid(first_blk, end_blk);
    mem.RemoveMirror(slab_va);
}

// ---------------------------------------------------------------------------
// 5. GpuWrittenRegionFilter accuracy across full 40-bit VA space
// ---------------------------------------------------------------------------
void TestGpuWrittenRegionFilter40Bit() {
    using Vulkan::GameVkDirect::IsGpuWrittenVbRange;
    using Vulkan::GameVkDirect::NoteGpuWrittenVbRange;
    using Vulkan::GameVkDirect::ResetGpuWrittenTablesForTest;

    ResetGpuWrittenTablesForTest();
    Expect(!IsGpuWrittenVbRange(0x0000'1000'0000ull, 4096u),
           "freshly reset GpuWrittenVbTable rejects untouched low VA");
    Expect(!IsGpuWrittenVbRange(0x00FF'8000'0000ull, 65536u),
           "freshly reset GpuWrittenVbTable rejects untouched high 40-bit VA");

    // Scatter GPU-written 4 KiB pages across the entire 40-bit guest VA space (0 .. 1 TiB).
    const std::array<u64, 8> written_pages{
        0x0000'0100'0000ull, // 16 MiB
        0x0000'8400'3000ull, // ~2.06 GiB
        0x0004'8000'7000ull, // ~18 GiB (past 16 GiB window -> folded modulo 256 super-regions)
        0x0013'C800'B000ull, // ~79 GiB
        0x003F'FC00'1000ull, // ~256 GiB
        0x007A'BC00'F000ull, // ~490 GiB
        0x00C5'5000'9000ull, // ~789 GiB
        0x00FF'FFFF'E000ull, // top of 40-bit VA space (1 TiB - 8 KiB)
    };
    for (const u64 va : written_pages) {
        NoteGpuWrittenVbRange(va, va + 4096ull);
    }

    // Also record a multi-megabyte GPU-written range (> 256 pages) high in 40-bit space.
    constexpr u64 kLargeBegin = 0x00AA'1000'0000ull;
    constexpr u64 kLargeEnd = kLargeBegin + (4ull << 20); // 4 MiB = 1024 pages
    NoteGpuWrittenVbRange(kLargeBegin, kLargeEnd);

    // Zero false negatives across all recorded pages & interior pages of the 4 MiB range!
    for (const u64 va : written_pages) {
        Expect(IsGpuWrittenVbRange(va, 4096ull),
               "0 false negatives: exact 4 KiB GPU-written page detected");
        Expect(IsGpuWrittenVbRange(va - 2048ull, 4096ull),
               "0 false negatives: straddling range into GPU-written page detected");
        Expect(IsGpuWrittenVbRange(va + 2048ull, 256ull),
               "0 false negatives: sub-page slice inside GPU-written page detected");
    }
    Expect(IsGpuWrittenVbRange(kLargeBegin + (2ull << 20) + 128ull, 1024ull),
           "0 false negatives: interior slice of 4 MiB GPU-written range detected");

    // Untouched 64 MiB super-regions reject immediately via super_mask L1 filter!
    const std::array<u64, 5> untouched_regions{
        0x0000'1000'0000ull, // super-region 4
        0x0001'1800'0000ull, // super-region 70
        0x0008'2000'0000ull, // super-region 520 (modulo 8)
        0x0055'3000'0000ull, // super-region in mid 40-bit space
        0x00FE'E000'0000ull, // super-region near top of 40-bit space
    };
    for (const u64 va : untouched_regions) {
        Expect(!IsGpuWrittenVbRange(va, 1ull << 20),
               "untouched 64 MiB super-region rejected cleanly");
    }

    // Neighbouring untouched pages inside a touched 64 MiB super-region also reject accurately!
    Expect(!IsGpuWrittenVbRange(written_pages[0] + 0x10000ull, 4096ull),
           "untouched neighbour page in touched 64 MiB super-region rejected");

    ResetGpuWrittenTablesForTest();
    Expect(!IsGpuWrittenVbRange(written_pages.back(), 4096ull),
           "ResetGpuWrittenTablesForTest clears super_mask and page entries");
}

} // namespace

int main() {
    // Synthetic TestReadyPipeline populates v2_stage_summaries[].non_image_descriptors after the
    // Pipeline base constructor ran, so precomputed vsharp_plan is empty unless disabled here.
    setenv("BB_V2_READY_VSHARP_PLAN", "0", 1);
    bb_env_invalidate_cache();
    TestPassParamsBdaSpirvAndCacheKey();
    TestResolveEffectivePassScaleSlicedFix();
    TestHashDynamicBaseStateActiveOnly();
    TestFlatRowDeltaBitwiseEquivalence();
    TestGpuWrittenRegionFilter40Bit();

    if (g_failures != 0) {
        std::printf("task3-draw-fast-inline-push-test FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("task3-draw-fast-inline-push-test PASSED (all 5 blocks verified)\n");
    return 0;
}
