// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// Standalone C99-ABI-clean regression and SPIR-V quality test suite for PS4 v2 shader translator.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "platform/ps4_core_api.h"
#include "platforms/ps4/render/shader_scanner.h"
#include "render/shader_v2.h"
#include "shader/profile.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/wave32.h"
#include "shader/v2/ps4_core_proxy.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"

#include <spirv/unified1/spirv.hpp11>

namespace {

using namespace GcnV2;
using GcnInst = GcnV2::Inst;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %.*s\n", int(what.size()), what.data());
        ++failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view what) {
    if (got != want) {
        std::printf("FAIL: %.*s: got 0x%llx, want 0x%llx\n", int(what.size()), what.data(),
                    (unsigned long long)got, (unsigned long long)want);
        ++failures;
    }
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

GcnInst Make(const char* name, Encoding encoding, InstCategory category) {
    GcnInst inst{};
    inst.name = name;
    inst.encoding = encoding;
    inst.length = 4;
    inst.format.inst_category = category;
    return inst;
}

void Src(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.src[index].field = field;
    inst.src[index].code = code;
    inst.src[index].type = type;
    inst.src_count = std::max(inst.src_count, index + 1);
}

void Dst(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.dst[index].field = field;
    inst.dst[index].code = code;
    inst.dst[index].type = type;
    inst.dst_count = std::max(inst.dst_count, index + 1);
}

bool BuildGcnPipeline(std::span<const GcnInst> insts, Ps4Abi::CfgState& cfg,
                      Ps4Abi::IrProgram& ir, Plan::Plan& plan,
                      bool lift_exec = false, bool local_pred = false) {
    const auto flow_insts = BuildGcnFlowInsts(insts);
    std::string msg;
    if (!cfg.Build(flow_insts, &msg)) {
        Expect(false, "CFG build: " + msg);
        return false;
    }
    cfg.AnalyzeExec(flow_insts);
    if (!cfg.ComputeDominators(&msg) || !cfg.FindLoops(&msg) || !cfg.Structure(&msg)) {
        Expect(false, "CFG structure: " + msg);
        return false;
    }
    if (lift_exec) {
        cfg.LiftExec(flow_insts, Ir::GcnAbiRegisterModel(), true, true, nullptr);
    }
    Ir::BuildError ir_err;
    if (!Ir::BuildIr(insts, cfg, ir, &ir_err, lift_exec)) {
        Expect(false, "IR build: " + ir_err.message);
        return false;
    }
    if (local_pred) {
        ir.EliminateLocalBallots();
    }
    plan = Plan::BuildPlan(ir);
    return true;
}

void ValidateSpirvModule(std::span<const u32> words, std::string_view label) {
    const std::string prefix = std::string(label) + ": ";
    if (words.size() < 5u || words[0] != 0x07230203u) {
        Expect(false, prefix + "invalid SPIR-V header");
        return;
    }
    const u32 bound = words[3];
    Expect(bound > 0u && words[4] == 0u, prefix + "header bound/schema");

    std::unordered_set<u32> defined_ids;
    std::unordered_set<u32> psb_ptr_types;
    std::unordered_map<u32, u32> result_types;

    struct SpvBlock {
        u32 label = 0;
        std::vector<u32> succs;
        std::vector<std::pair<u32, std::vector<std::pair<u32, u32>>>> phis;
        bool has_merge = false;
        bool merge_just_before_term = true;
        bool terminated = false;
    };

    bool in_function = false;
    bool in_block = false;
    bool seen_non_phi = false;
    bool pending_merge = false;
    u32 block_count_in_fn = 0;
    std::vector<SpvBlock> fn_blocks;
    std::unordered_map<u32, size_t> block_index_of;

    auto finish_function = [&]() {
        if (fn_blocks.empty()) {
            return;
        }
        std::vector<u8> reachable(fn_blocks.size(), 0);
        std::vector<size_t> stack{0};
        reachable[0] = 1;
        while (!stack.empty()) {
            const size_t cur = stack.back();
            stack.pop_back();
            for (const u32 s_lbl : fn_blocks[cur].succs) {
                auto it = block_index_of.find(s_lbl);
                Expect(it != block_index_of.end(), prefix + "branch target is a declared OpLabel");
                if (it != block_index_of.end() && !reachable[it->second]) {
                    reachable[it->second] = 1;
                    stack.push_back(it->second);
                }
            }
        }
        for (size_t bi = 0; bi < fn_blocks.size(); ++bi) {
            Expect(fn_blocks[bi].terminated, prefix + "every block ends with a terminator");
            Expect(fn_blocks[bi].merge_just_before_term,
                   prefix + "merge instruction immediately precedes terminator");
            if (!reachable[bi] || fn_blocks[bi].phis.empty()) {
                continue;
            }
            std::unordered_set<u32> preds;
            for (size_t pi = 0; pi < fn_blocks.size(); ++pi) {
                if (!reachable[pi]) {
                    continue;
                }
                for (const u32 s_lbl : fn_blocks[pi].succs) {
                    if (s_lbl == fn_blocks[bi].label) {
                        preds.insert(fn_blocks[pi].label);
                    }
                }
            }
            for (const auto& [phi_id, inc] : fn_blocks[bi].phis) {
                (void)phi_id;
                ExpectEq(inc.size(), preds.size(),
                         prefix + "OpPhi incoming count matches reachable predecessors");
                std::unordered_set<u32> seen_parents;
                for (const auto& [val_id, parent_lbl] : inc) {
                    Expect(preds.contains(parent_lbl),
                           prefix + "OpPhi parent is a reachable predecessor");
                    Expect(seen_parents.insert(parent_lbl).second,
                           prefix + "OpPhi has no duplicate predecessor labels");
                    Expect(val_id > 0u && val_id < bound && defined_ids.contains(val_id),
                           prefix + "OpPhi incoming value is defined");
                }
            }
        }
    };

    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        const u32 op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > words.size()) {
            Expect(false, prefix + "malformed SPIR-V instruction framing");
            return;
        }
        if (op == u32(spv::Op::OpTypePointer) && wc >= 4u) {
            const u32 res_id = words[idx + 1u];
            if (words[idx + 2u] == u32(spv::StorageClass::PhysicalStorageBuffer)) {
                psb_ptr_types.insert(res_id);
            }
            defined_ids.insert(res_id);
        } else if (op == u32(spv::Op::OpFunction)) {
            in_function = true;
            in_block = false;
            block_count_in_fn = 0;
            fn_blocks.clear();
            block_index_of.clear();
            if (wc >= 3u) {
                defined_ids.insert(words[idx + 2u]);
            }
        } else if (op == u32(spv::Op::OpFunctionEnd)) {
            Expect(!in_block, prefix + "OpFunctionEnd after terminator");
            finish_function();
            in_function = false;
        } else if (op == u32(spv::Op::OpLabel)) {
            Expect(in_function && !in_block && wc == 2u, prefix + "valid OpLabel");
            const u32 lbl = words[idx + 1u];
            Expect(lbl > 0u && lbl < bound && defined_ids.insert(lbl).second,
                   prefix + "unique OpLabel id");
            block_index_of[lbl] = fn_blocks.size();
            fn_blocks.push_back(SpvBlock{.label = lbl, .succs = {}, .phis = {}});
            in_block = true;
            seen_non_phi = false;
            pending_merge = false;
            ++block_count_in_fn;
        } else if (in_block) {
            SpvBlock& cur = fn_blocks.back();
            const bool is_term =
                (op == u32(spv::Op::OpBranch) || op == u32(spv::Op::OpBranchConditional) ||
                 op == u32(spv::Op::OpSwitch) || op == u32(spv::Op::OpKill) ||
                 op == u32(spv::Op::OpReturn) || op == u32(spv::Op::OpReturnValue) ||
                 op == u32(spv::Op::OpUnreachable));
            if (pending_merge && !is_term) {
                cur.merge_just_before_term = false;
            }
            if (op == u32(spv::Op::OpPhi)) {
                Expect(!seen_non_phi && wc >= 3u && (wc - 3u) % 2u == 0u,
                       prefix + "OpPhi at block start");
                const u32 rtype = words[idx + 1u];
                const u32 rid = words[idx + 2u];
                Expect(rid > 0u && rid < bound && defined_ids.insert(rid).second,
                       prefix + "unique OpPhi id");
                result_types[rid] = rtype;
                std::vector<std::pair<u32, u32>> inc;
                for (u32 k = 3u; k + 1u < wc; k += 2u) {
                    inc.emplace_back(words[idx + k], words[idx + k + 1u]);
                }
                cur.phis.emplace_back(rid, std::move(inc));
            } else if (op == u32(spv::Op::OpVariable)) {
                Expect(block_count_in_fn == 1u && !seen_non_phi && wc >= 4u,
                       prefix + "local OpVariable in entry block");
                defined_ids.insert(words[idx + 2u]);
                result_types[words[idx + 2u]] = words[idx + 1u];
            } else if (op == u32(spv::Op::OpLoopMerge) || op == u32(spv::Op::OpSelectionMerge)) {
                seen_non_phi = true;
                Expect(!cur.has_merge, prefix + "single merge per block");
                cur.has_merge = true;
                pending_merge = true;
            } else if (is_term) {
                seen_non_phi = true;
                pending_merge = false;
                cur.terminated = true;
                if (op == u32(spv::Op::OpBranch) && wc == 2u) {
                    cur.succs.push_back(words[idx + 1u]);
                } else if (op == u32(spv::Op::OpBranchConditional) && wc >= 4u) {
                    cur.succs.push_back(words[idx + 2u]);
                    if (words[idx + 3u] != words[idx + 2u]) {
                        cur.succs.push_back(words[idx + 3u]);
                    }
                } else if (op == u32(spv::Op::OpSwitch) && wc >= 3u) {
                    cur.succs.push_back(words[idx + 2u]);
                    for (u32 k = 4u; k < wc; k += 2u) {
                        cur.succs.push_back(words[idx + k]);
                    }
                }
                in_block = false;
            } else {
                seen_non_phi = true;
                if (op == u32(spv::Op::OpLoad) && wc >= 4u) {
                    const u32 rtype = words[idx + 1u];
                    const u32 rid = words[idx + 2u];
                    const u32 ptr = words[idx + 3u];
                    Expect(rid > 0u && rid < bound && defined_ids.insert(rid).second,
                           prefix + "unique OpLoad id");
                    result_types[rid] = rtype;
                    if (auto it = result_types.find(ptr);
                        it != result_types.end() && psb_ptr_types.contains(it->second)) {
                        Expect(wc >= 6u && (words[idx + 4u] & u32(spv::MemoryAccessMask::Aligned)) != 0u &&
                                   std::has_single_bit(words[idx + 5u]),
                               prefix + "PSB OpLoad Aligned");
                    }
                } else if (op == u32(spv::Op::OpStore) && wc >= 3u) {
                    const u32 ptr = words[idx + 1u];
                    if (auto it = result_types.find(ptr);
                        it != result_types.end() && psb_ptr_types.contains(it->second)) {
                        Expect(wc >= 5u && (words[idx + 3u] & u32(spv::MemoryAccessMask::Aligned)) != 0u &&
                                   std::has_single_bit(words[idx + 4u]),
                               prefix + "PSB OpStore Aligned");
                    }
                } else if (wc >= 3u) {
                    const u32 rtype = words[idx + 1u];
                    const u32 rid = words[idx + 2u];
                    if (rid > 0u && rid < bound && op != u32(spv::Op::OpControlBarrier) &&
                        op != u32(spv::Op::OpMemoryBarrier) &&
                        op != u32(spv::Op::OpImageWrite) &&
                        op != u32(spv::Op::OpDemoteToHelperInvocationEXT)) {
                        defined_ids.insert(rid);
                        result_types[rid] = rtype;
                    }
                }
            }
        } else if (op == u32(spv::Op::OpVariable) && wc >= 4u) {
            defined_ids.insert(words[idx + 2u]);
            result_types[words[idx + 2u]] = words[idx + 1u];
        } else if (wc >= 3u && (op == 1u || (op >= 19u && op <= 52u))) {
            const u32 rid = (op >= 41u && op <= 51u) || op == 1u ? words[idx + 2u] : words[idx + 1u];
            if (rid > 0u && rid < bound) {
                defined_ids.insert(rid);
                if ((op >= 41u && op <= 51u) || op == 1u) {
                    result_types[rid] = words[idx + 1u];
                }
            }
        }
        idx += wc;
    }
}

u32 CountOpcode(std::span<const u32> words, spv::Op target) {
    u32 count = 0;
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        if (wc == 0u || idx + wc > words.size()) break;
        if ((words[idx] & 0xFFFFu) == u32(target)) ++count;
        idx += wc;
    }
    return count;
}

bool HasBuiltIn(std::span<const u32> words, spv::BuiltIn target) {
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        if (wc == 0u || idx + wc > words.size()) break;
        const u32 op = words[idx] & 0xFFFFu;
        if (op == u32(spv::Op::OpDecorate) && wc >= 4u &&
            words[idx + 2u] == u32(spv::Decoration::BuiltIn) && words[idx + 3u] == u32(target)) {
            return true;
        }
        if (op == u32(spv::Op::OpMemberDecorate) && wc >= 5u &&
            words[idx + 3u] == u32(spv::Decoration::BuiltIn) && words[idx + 4u] == u32(target)) {
            return true;
        }
        idx += wc;
    }
    return false;
}

u32 CountExecutionBarriers(std::span<const u32> words, spv::Scope exec_scope) {
    std::unordered_map<u32, u32> const_u32;
    u32 count = 0;
    for (size_t idx = 5u; idx < words.size();) {
        const u32 wc = words[idx] >> 16u;
        if (wc == 0u || idx + wc > words.size()) break;
        const u32 op = words[idx] & 0xFFFFu;
        if (op == u32(spv::Op::OpConstant) && wc == 4u) {
            const_u32[words[idx + 2u]] = words[idx + 3u];
        } else if (op == u32(spv::Op::OpControlBarrier) && wc == 4u) {
            if (auto it = const_u32.find(words[idx + 1u]);
                it != const_u32.end() && it->second == u32(exec_scope)) {
                ++count;
            }
        }
        idx += wc;
    }
    return count;
}

void TestPhase1ComputeWaveSyncAndBallot() {
    // 1a. Pure subgroup32 compute shader (V_ADD_I32 + BUFFER_STORE_DWORD): 0 LDS, 0 barriers!
    {
        auto add = Make("V_ADD_I32", Encoding::VOP2, InstCategory::VectorALU);
        Src(add, 0, OperandField::LiteralConst, 1);
        Src(add, 1, OperandField::VectorGPR, 0);
        Dst(add, 0, OperandField::VectorGPR, 1);
        Dst(add, 1, OperandField::VccLo, 0);
        auto st = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        st.control.mubuf.offen = 1;
        Src(st, 0, OperandField::VectorGPR, 1); // vdata
        Src(st, 1, OperandField::VectorGPR, 0); // vaddr
        Src(st, 2, OperandField::ScalarGPR, 4); // V# s[4:7]
        Src(st, 3, OperandField::ConstZero, 0); // soffset
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        // Note: V_ADD_I32 writes VCC through Ballot; use V_LSHLREV_B32 for pure non-ballot CS!
        auto shl = Make("V_LSHLREV_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(shl, 0, OperandField::LiteralConst, 2);
        Src(shl, 1, OperandField::VectorGPR, 0);
        Dst(shl, 0, OperandField::VectorGPR, 1);
        const std::vector<GcnInst> pure_insts{shl, st, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(pure_insts, cfg, ir, plan), "Phase1 pure CS pipeline");

        ExpectEq(Plan::ComputeWaveScratchBytes(ir, plan, 32u, 64u), 0u,
                 "ComputeWaveScratchBytes == 0 for pure subgroup32 CS");
        {
            ScopedEnv rollback{"BB_V2_COND_WAVE_SYNC", "0"};
            ExpectEq(Plan::ComputeWaveScratchBytes(ir, plan, 32u, 64u), 260u,
                     "BB_V2_COND_WAVE_SYNC=0 restores 260-byte reservation for 64 threads");
        }

        Spirv::ComputeInfo info{};
        info.num_thread = {64u, 1u, 1u};
        info.user_data_dwords = 8u;
        std::vector<u32> words;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Compute, words, &err, nullptr, 32u,
                               &info),
               "Phase1 pure CS generates: " + err.reason);
        ValidateSpirvModule(words, "Phase1_PureCS_Subgroup32");
        ExpectEq(CountExecutionBarriers(words, spv::Scope::Workgroup), 0u,
                 "Pure subgroup32 CS emits 0 Workgroup barriers");
    }

    // 1b. Full TestSplitComputeWave regression across all 7 workgroup sizes with fast 3-slot ballot!
    {
        auto cmp = Make("V_CMP_LT_U32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::LiteralConst, 32);
        auto first = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(first, 0, OperandField::VectorGPR, 0);
        Dst(first, 0, OperandField::ScalarGPR, 4);
        auto lane = Make("V_READLANE_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(lane, 0, OperandField::VectorGPR, 0);
        Src(lane, 1, OperandField::LiteralConst, 40);
        Dst(lane, 0, OperandField::ScalarGPR, 5);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{cmp, first, lane, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "SplitComputeWave pipeline");

        // 64 threads: 1 phase dword + 6 ballot ring dwords + 64 shuffle scratch dwords = 71 * 4 = 284B.
        ExpectEq(Plan::ComputeWaveScratchBytes(ir, plan, 32u, 64u), 284u,
                 "ComputeWaveScratchBytes exact 284B for ballot+shuffle at 64 threads");

        const std::array<std::array<u32, 3>, 7> sizes{{{8, 8, 1},
                                                       {3, 11, 2},
                                                       {1, 1, 1},
                                                       {32, 1, 1},
                                                       {33, 1, 1},
                                                       {96, 1, 1},
                                                       {128, 1, 1}}};
        for (const auto size : sizes) {
            Spirv::ComputeInfo info{};
            info.num_thread = size;
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok = Spirv::Generate(ir, cfg, plan, Spirv::Stage::Compute, words, &error,
                                            nullptr, 32u, &info);
            Expect(ok, "SplitComputeWave generates: " + error.reason);
            if (!ok) continue;
            ValidateSpirvModule(words, "SplitComputeWave_" + std::to_string(size[0]));
            Expect(HasBuiltIn(words, spv::BuiltIn::LocalInvocationId),
                   "SplitComputeWave uses LocalInvocationId");
            Expect(!HasBuiltIn(words, spv::BuiltIn::SubgroupLocalInvocationId),
                   "SplitComputeWave has no SubgroupLocalInvocationId dependency");
            const u32 threads = size[0] * size[1] * size[2];
            ExpectEq(CountExecutionBarriers(words, spv::Scope::Workgroup),
                     threads > 32u ? 1u : 0u,
                     "SplitComputeWave has exact entry Workgroup barrier count");
            Expect((threads > 32u && CountOpcode(words, spv::Op::OpAtomicLoad) != 0u) ||
                       (threads <= 32u && CountOpcode(words, spv::Op::OpLoopMerge) == 0u),
                   "SplitComputeWave spin-loop invariant holds");
            ExpectEq(CountOpcode(words, spv::Op::OpAtomicExchange), 0u,
                     "Fast 3-slot ballot ring emits 0 OpAtomicExchange resets");
        }
    }
}

void TestPhase1TableBdaAndBindless() {
    // Table BDA BUFFER_LOAD_DWORDX4 + BUFFER_STORE_DWORDX4 + BUFFER_STORE_BYTE on PS4 emitter.
    auto ld4 = Make("BUFFER_LOAD_DWORDX4", Encoding::MUBUF, InstCategory::VectorMemory);
    ld4.control.mubuf.offen = 1;
    ld4.control.mubuf.count = 4;
    Dst(ld4, 0, OperandField::VectorGPR, 1);
    Src(ld4, 0, OperandField::VectorGPR, 0);
    Src(ld4, 1, OperandField::ScalarGPR, 4);
    Src(ld4, 2, OperandField::ConstZero, 0);

    auto st4 = Make("BUFFER_STORE_DWORDX4", Encoding::MUBUF, InstCategory::VectorMemory);
    st4.control.mubuf.offen = 1;
    st4.control.mubuf.count = 4;
    Src(st4, 0, OperandField::VectorGPR, 1);
    Src(st4, 1, OperandField::VectorGPR, 0);
    Src(st4, 2, OperandField::ScalarGPR, 8);
    Src(st4, 3, OperandField::ConstZero, 0);

    auto stb = Make("BUFFER_STORE_BYTE", Encoding::MUBUF, InstCategory::VectorMemory);
    stb.control.mubuf.offen = 1;
    stb.control.mubuf.count = 1;
    Src(stb, 0, OperandField::VectorGPR, 1);
    Src(stb, 1, OperandField::VectorGPR, 0);
    Src(stb, 2, OperandField::ScalarGPR, 8);
    Src(stb, 3, OperandField::ConstZero, 0);

    const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{ld4, st4, stb, end};

    Ps4Abi::CfgState cfg;
    Ps4Abi::IrProgram ir;
    Plan::Plan plan;
    Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase1 PS4 Table BDA pipeline");

    Spirv::FragmentStageInfo frag{};
    std::vector<u32> words;
    Spirv::Error err;
    const bool ok = Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, words, &err, nullptr,
                                    64u, nullptr, nullptr, nullptr, 65535u, nullptr, &frag, 0u,
                                    false, false, nullptr, nullptr, nullptr, /*table=*/true);
    Expect(ok, "Phase1 PS4 Table BDA generates: " + err.reason + " " + err.detail);
    if (ok) {
        ValidateSpirvModule(words, "Phase1_PS4_TableBda");
        Expect(CountOpcode(words, spv::Op::OpSelectionMerge) >= 2u,
               "Table BDA guards loads and stores behind structured selections");
    }
}

} // namespace

int main() {
    BineCoreApi core_api{};
    core_api.struct_size = uint32_t(sizeof(core_api));
    core_api.abi_version = BINE_FRONTEND_ABI_VERSION;
    core_api.shader_core_api = bine_shader_core_get_api();
    BinePs4::g_core_api.store(&core_api);

    TestPhase1ComputeWaveSyncAndBallot();
    TestPhase1TableBdaAndBindless();

    // Phase 2a: Dead-component BUFFER_LOAD_DWORDX4 (word 0 emits only live word 3!).
    {
        auto ld4 = Make("BUFFER_LOAD_DWORDX4", Encoding::MUBUF, InstCategory::VectorMemory);
        ld4.control.mubuf.offen = 1;
        ld4.control.mubuf.count = 4;
        Dst(ld4, 0, OperandField::VectorGPR, 1);
        Src(ld4, 0, OperandField::VectorGPR, 0);
        Src(ld4, 1, OperandField::ScalarGPR, 4);
        Src(ld4, 2, OperandField::ConstZero, 0);
        auto st1 = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        st1.control.mubuf.offen = 1;
        st1.control.mubuf.count = 1;
        Src(st1, 0, OperandField::VectorGPR, 4); // only word 3 (v4) is live
        Src(st1, 1, OperandField::VectorGPR, 0);
        Src(st1, 2, OperandField::ScalarGPR, 8);
        Src(st1, 3, OperandField::ConstZero, 0);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{ld4, st1, end};
        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase2 dead-word load pipeline");
        Spirv::ComputeInfo cinfo{};
        cinfo.num_thread = {64u, 1u, 1u};
        std::vector<u32> words_live, words_all;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Compute, words_live, &err, nullptr, 64u, &cinfo),
               "Phase2 live-mask load generates");
        ValidateSpirvModule(words_live, "Phase2_DeadWordLoad_Opt");
        {
            ScopedEnv rb{"BB_V2_MEM_LIVE_WIDE", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Compute, words_all, &err, nullptr, 64u, &cinfo),
                   "Phase2 rollback load generates");
            ValidateSpirvModule(words_all, "Phase2_DeadWordLoad_Rollback");
        }
        Expect(CountOpcode(words_live, spv::Op::OpLoad) + 3u <= CountOpcode(words_all, spv::Op::OpLoad),
               "BB_V2_MEM_LIVE_WIDE skips 3 dead dword loads while word 0 still emits word 3");
    }
    // Phase 2b: IMAGE_GATHER4_LZ dead-channel skip + single-mip native OpImageGather.
    {
        auto g4 = Make("IMAGE_GATHER4_LZ", Encoding::MIMG, InstCategory::VectorMemory);
        g4.control.mimg.dmask = 0x1u;
        g4.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_LZ");
        g4.control.mimg.da = 0;
        Dst(g4, 0, OperandField::VectorGPR, 2);
        Src(g4, 0, OperandField::VectorGPR, 0);
        Src(g4, 2, OperandField::ScalarGPR, 4);
        Src(g4, 3, OperandField::ScalarGPR, 12);
        auto ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ex.control.exp.target = 0;
        ex.control.exp.en = 0x1u;
        ex.control.exp.done = 1;
        ex.control.exp.vm = 1;
        Src(ex, 0, OperandField::VectorGPR, 2);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{g4, ex, end};
        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase2 GatherLZ pipeline");
        Spirv::FragmentStageInfo f_multi{};
        std::vector<u32> w_opt, w_old, w_native;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_opt, &err, nullptr, 64u,
                               nullptr, nullptr, nullptr, 65535u, nullptr, &f_multi),
               "Phase2 GatherLZ dead-channel generates: " + err.reason);
        ValidateSpirvModule(w_opt, "Phase2_GatherLZ_DeadChan");
        ExpectEq(CountOpcode(w_opt, spv::Op::OpImageSampleExplicitLod), 1u,
                 "BB_V2_GATHER_OPT samples only the 1 live texel instead of 4");
        {
            ScopedEnv rb{"BB_V2_GATHER_OPT", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_old, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, nullptr, &f_multi),
                   "Phase2 GatherLZ rollback generates");
            ExpectEq(CountOpcode(w_old, spv::Op::OpImageSampleExplicitLod), 4u,
                     "BB_V2_GATHER_OPT=0 restores all 4 ExplicitLod samples");
        }
        Spirv::FragmentStageInfo f_single{};
        Spirv::ImageSpecialization ispec{};
        ispec.slot = 0u;
        ispec.dim = Spirv::ImageDim::Dim2D;
        ispec.sample = Spirv::ImageSampleClass::Float;
        ispec.single_mip = true;
        f_single.images.push_back(ispec);
        {
            std::vector<u32> w_unified;
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_unified, &err, nullptr,
                                   64u, nullptr, nullptr, nullptr, 65535u, nullptr, &f_single),
                   "Phase2 GatherLZ unified_image_specs generates: " + err.reason);
            ValidateSpirvModule(w_unified, "Phase2_GatherLZ_Unified");
            ExpectEq(CountOpcode(w_unified, spv::Op::OpImageGather), 0u,
                     "BB_V2_UNIFIED_IMAGE_SPECS=1 keeps unified gather instead of OpImageGather");
            ExpectEq(CountOpcode(w_unified, spv::Op::OpImageSampleExplicitLod), 1u,
                     "BB_V2_UNIFIED_IMAGE_SPECS=1 uses unified ExplicitLod gather");
        }
        {
            ScopedEnv rb_unified{"BB_V2_UNIFIED_IMAGE_SPECS", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_native, &err, nullptr,
                                   64u, nullptr, nullptr, nullptr, 65535u, nullptr, &f_single),
                   "Phase2 GatherLZ single_mip generates: " + err.reason);
            ValidateSpirvModule(w_native, "Phase2_GatherLZ_SingleMipNative");
            ExpectEq(CountOpcode(w_native, spv::Op::OpImageGather), 1u,
                     "Single-mip view specializes IMAGE_GATHER4_LZ to 1 native OpImageGather");
            ExpectEq(CountOpcode(w_native, spv::Op::OpImageSampleExplicitLod), 0u,
                     "Single-mip native gather eliminates ExplicitLod loop");
        }
    }
    // Phase 2c: Fallback ReadyRead guards second-dword translation behind spill branch.
    {
        auto sld = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
        sld.control.smrd.imm = 1;
        sld.control.smrd.offset = 0;
        sld.control.smrd.count = 2;
        Dst(sld, 0, OperandField::ScalarGPR, 4);
        Src(sld, 0, OperandField::ScalarGPR, 2);
        auto vmov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Dst(vmov, 0, OperandField::VectorGPR, 0);
        Src(vmov, 0, OperandField::ScalarGPR, 4);
        auto ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ex.control.exp.target = 0;
        ex.control.exp.en = 0x1u;
        ex.control.exp.done = 1;
        ex.control.exp.vm = 1;
        Src(ex, 0, OperandField::VectorGPR, 0);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sld, vmov, ex, end};
        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase2 ReadyRead pipeline");
        Spirv::ReadyInfo ready{};
        ready.page_shift = 16u;
        ready.page_cache = false;
        ready.one_walk = false;
        ready.flat_roots = false;
        ready.srt_direct = false;
        // BB_V2_READY_ALIGNED_FAST=1 skips unaligned spill selection for 4-byte aligned SMRD loads;
        // test the legacy second-dword spill guard with ALIGNED_FAST=0.
        ScopedEnv af_legacy{"BB_V2_READY_ALIGNED_FAST", "0"};
        Spirv::FragmentStageInfo frag{};
        std::vector<u32> w_guard, w_unguard;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_guard, &err, nullptr, 64u,
                               nullptr, nullptr, nullptr, 65535u, nullptr, &frag, 0u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &ready),
               "Phase2 ReadyRead guarded generates: " + err.reason);
        ValidateSpirvModule(w_guard, "Phase2_ReadyRead_Guarded");
        {
            ScopedEnv rb{"BB_V2_READY_GUARD_SECOND_DWORD", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_unguard, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, nullptr, &frag, 0u, false, false,
                                   nullptr, nullptr, nullptr, false, false, 0u, &ready),
                   "Phase2 ReadyRead unguarded generates");
            ValidateSpirvModule(w_unguard, "Phase2_ReadyRead_Unguarded");
        }
        // Also notice BB_V2_MEM_LIVE_WIDE skipped dead word 1 of S_LOAD_DWORDX2 (2 fn calls vs 4)!
        Expect(CountOpcode(w_guard, spv::Op::OpSelectionMerge) >
                   CountOpcode(w_unguard, spv::Op::OpSelectionMerge),
               "BB_V2_READY_GUARD_SECOND_DWORD wraps second-dword page walk in spill selection");
    }


    // Phase 3a: BB_V2_SSA_OPT: local V_CMP -> V_CNDMASK Ballot eliminated alongside S_CBRANCH_VCCNZ!
    {
        auto init_v1 = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Dst(init_v1, 0, OperandField::VectorGPR, 1);
        Src(init_v1, 0, OperandField::LiteralConst, 5);

        auto cmp_br = Make("V_CMP_NE_U32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp_br, 0, OperandField::VectorGPR, 0);
        Src(cmp_br, 1, OperandField::LiteralConst, 0);
        Dst(cmp_br, 0, OperandField::VccLo, 0, ScalarType::Uint64);
        auto br = Make("S_CBRANCH_VCCNZ", Encoding::SOPP, InstCategory::FlowControl);
        br.control.sopp.simm = 3;

        auto cmp_loc = Make("V_CMP_EQ_U32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp_loc, 0, OperandField::VectorGPR, 0);
        Src(cmp_loc, 1, OperandField::LiteralConst, 7);
        Dst(cmp_loc, 0, OperandField::VccLo, 0, ScalarType::Uint64);
        auto cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Dst(cnd, 0, OperandField::VectorGPR, 1);
        Src(cnd, 0, OperandField::LiteralConst, 10);
        Src(cnd, 1, OperandField::LiteralConst, 20);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        auto dead_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Dst(dead_mov, 0, OperandField::VectorGPR, 9);
        Src(dead_mov, 0, OperandField::LiteralConst, 999);

        auto st = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        st.control.mubuf.offen = 1;
        st.control.mubuf.count = 1;
        Src(st, 0, OperandField::VectorGPR, 1);
        Src(st, 1, OperandField::VectorGPR, 0);
        Src(st, 2, OperandField::ScalarGPR, 4);
        Src(st, 3, OperandField::ConstZero, 0);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{init_v1, cmp_br, br, cmp_loc, cnd, dead_mov, st, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir_opt, ir_old;
        Plan::Plan plan_opt, plan_old;
        Expect(BuildGcnPipeline(insts, cfg, ir_opt, plan_opt, false, true), "Phase3 SSA opt pipeline");
        {
            ScopedEnv rb{"BB_V2_SSA_OPT", "0"};
            Ps4Abi::CfgState cfg2;
            Expect(BuildGcnPipeline(insts, cfg2, ir_old, plan_old, false, true), "Phase3 SSA old pipeline");
        }
        Spirv::ComputeInfo cinfo{};
        cinfo.num_thread = {64u, 1u, 1u};
        std::vector<u32> w_opt, w_old;
        Spirv::Error err;
        Expect(Spirv::Generate(ir_opt, cfg, plan_opt, Spirv::Stage::Compute, w_opt, &err, nullptr, 64u, &cinfo),
               "Phase3 SSA opt generates: " + err.reason);
        ValidateSpirvModule(w_opt, "Phase3_SsaOpt");
        Expect(Spirv::Generate(ir_old, cfg, plan_old, Spirv::Stage::Compute, w_old, &err, nullptr, 64u, &cinfo),
               "Phase3 SSA old generates");
        ValidateSpirvModule(w_old, "Phase3_SsaOld");
        Expect(CountOpcode(w_opt, spv::Op::OpGroupNonUniformBallot) + 1u ==
                   CountOpcode(w_old, spv::Op::OpGroupNonUniformBallot),
               "BB_V2_SSA_OPT eliminates local V_CNDMASK Ballot despite S_CBRANCH_VCCNZ in same shader");
        Expect(CountOpcode(w_opt, spv::Op::OpPhi) < CountOpcode(w_old, spv::Op::OpPhi),
               "BB_V2_SSA_OPT prunes dead merge Phis (v9 and VCC)");
    }

    // Phase 3b: BB_V2_SMART_INTERP on PS4 FragmentStageInfo (NVIDIA manual_interpolation=true).
    {
        auto p1 = Make("V_INTERP_P1_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        p1.control.vintrp.attr = 0;
        p1.control.vintrp.chan = 0;
        Dst(p1, 0, OperandField::VectorGPR, 4);
        Src(p1, 0, OperandField::VectorGPR, 0);

        auto p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        p2.control.vintrp.attr = 0;
        p2.control.vintrp.chan = 0;
        Dst(p2, 0, OperandField::VectorGPR, 4);
        Src(p2, 0, OperandField::VectorGPR, 1);

        auto mov = Make("V_INTERP_MOV_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        mov.control.vintrp.attr = 1;
        mov.control.vintrp.chan = 0;
        Dst(mov, 0, OperandField::VectorGPR, 5);
        Src(mov, 0, OperandField::VectorGPR, 2);

        auto fadd = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Dst(fadd, 0, OperandField::VectorGPR, 6);
        Src(fadd, 0, OperandField::VectorGPR, 4);
        Src(fadd, 1, OperandField::VectorGPR, 5);

        auto ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ex.control.exp.target = 0;
        ex.control.exp.en = 0x1u;
        ex.control.exp.done = 1;
        ex.control.exp.vm = 1;
        Src(ex, 0, OperandField::VectorGPR, 6);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{p1, p2, mov, fadd, ex, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase3 SmartInterp PS4 pipeline");

        Spirv::FragmentStageInfo fs{};
        fs.persp_center = true;
        fs.manual_interpolation = true;
        fs.barycentrics = Spirv::BarycentricMode::Khr;
        fs.num_inputs = 2u;
        fs.inputs[0].location = 0u;
        fs.inputs[1].location = 1u;

        std::vector<u32> w_smart, w_manual;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_smart, &err, nullptr, 64u,
                               nullptr, nullptr, nullptr, 65535u, nullptr, &fs),
               "Phase3 PS4 SmartInterp generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(w_smart, "Phase3_PS4_SmartInterp");
        {
            ScopedEnv rb{"BB_V2_SMART_INTERP", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, w_manual, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, nullptr, &fs),
                   "Phase3 PS4 SmartInterp rollback generates");
            ValidateSpirvModule(w_manual, "Phase3_PS4_ManualInterp");
        }
        Expect(CountOpcode(w_smart, spv::Op::OpFSub) + 2u == CountOpcode(w_manual, spv::Op::OpFSub),
               "PS4 BB_V2_SMART_INTERP promotes attr 0 to HW smooth while preserving PerVertexKHR on attr 1 MOV");
    }

    // Phase 3c: BB_V2_PULL_OPT Ready vertex pull.
    {
        auto ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ex.control.exp.target = 12;
        ex.control.exp.en = 0xFu;
        ex.control.exp.done = 1;
        Src(ex, 0, OperandField::VectorGPR, 4);
        Src(ex, 1, OperandField::VectorGPR, 5);
        Src(ex, 2, OperandField::VectorGPR, 6);
        Src(ex, 3, OperandField::VectorGPR, 7);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{ex, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Phase3 PulledVS pipeline");

        Spirv::VertexStageInfo vs{};
        vs.num_input_vgprs = 1u;
        Spirv::PulledVertexAttribute pattr{};
        pattr.dest_vgpr = 4u;
        pattr.sgpr_base = 2u;
        pattr.dword_offset = 0u;
        pattr.data_format = 14u;
        pattr.num_format = 7u;
        vs.pulled.push_back(pattr);

        Spirv::ReadyInfo ready{};
        ready.page_shift = 16u;
        ready.typed_spec = true;
        ready.typed_hw = true;
        ready.flat_roots = true;
        ready.tsharp_index = true;

        std::vector<u32> w_pull_opt, w_pull_old;
        Spirv::Error err;
        Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Vertex, w_pull_opt, &err, nullptr, 64u,
                               nullptr, nullptr, nullptr, 65535u, &vs, nullptr, 0u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &ready),
               "Phase3 PulledVS opt generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(w_pull_opt, "Phase3_PulledVS_Opt");
        {
            ScopedEnv rb{"BB_V2_PULL_OPT", "0"};
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Vertex, w_pull_old, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, &vs, nullptr, 0u, false, false,
                                   nullptr, nullptr, nullptr, false, false, 0u, &ready),
                   "Phase3 PulledVS rollback generates");
            ValidateSpirvModule(w_pull_old, "Phase3_PulledVS_Old");
        }
        Expect(w_pull_opt != w_pull_old && CountOpcode(w_pull_opt, spv::Op::OpULessThanEqual) >
                                               CountOpcode(w_pull_old, spv::Op::OpULessThanEqual),
               "BB_V2_PULL_OPT emits 32-bit records<=262144 stride multiply fast path and validates");
    }

    // Ready PS reading FragCoord.x/y with BB_PASS_PARAMS_BDA=1 (uses ReadyPushWord(7) -> ReadyCompactWord(5)).
    {
        auto ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ex.control.exp.target = 0; // MRT0
        ex.control.exp.en = 0xFu;
        ex.control.exp.done = 1;
        ex.control.exp.vm = 1;
        Src(ex, 0, OperandField::VectorGPR, 0);
        Src(ex, 1, OperandField::VectorGPR, 1);
        Src(ex, 2, OperandField::VectorGPR, 0);
        Src(ex, 3, OperandField::VectorGPR, 1);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{ex, end};

        Ps4Abi::CfgState cfg;
        Ps4Abi::IrProgram ir;
        Plan::Plan plan;
        Expect(BuildGcnPipeline(insts, cfg, ir, plan), "Ready PS FragCoord pipeline");

        Spirv::FragmentStageInfo fs{};
        fs.pos_x = true;
        fs.pos_y = true;

        Spirv::ReadyInfo ready{};
        ready.page_shift = 16u;
        ready.gpu_flat_prep = true;
        ready.typed_spec = true;
        ready.typed_hw = true;
        ready.flat_roots = true;
        ready.tsharp_index = true;

        auto has_op_name = [](std::span<const u32> spv_words, std::string_view name) {
            for (size_t i = 5; i < spv_words.size();) {
                const u32 wc = spv_words[i] >> 16;
                const u16 op = u16(spv_words[i] & 0xFFFFu);
                if (wc == 0 || i + wc > spv_words.size()) {
                    break;
                }
                if (op == u16(spv::Op::OpName) && wc >= 3) {
                    const char* s = reinterpret_cast<const char*>(&spv_words[i + 2]);
                    if (std::string_view(s) == name) {
                        return true;
                    }
                }
                i += wc;
            }
            return false;
        };

        {
            ready.SetPassParamsBda(true);
            std::vector<u32> words;
            Spirv::Error err;
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, words, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, nullptr, &fs, 0u, false, false,
                                   nullptr, nullptr, nullptr, false, false, 0u, &ready),
                   "Ready PS FragCoord.x/y (BDA=1) generates: " + err.reason + " " + err.detail);
            Expect(has_op_name(words, "ReadyInlineCompactPush") &&
                       has_op_name(words, "ReadyCompactPassParamsBda"),
                   "Ready PS FragCoord.x/y (BDA=1) uses ReadyInlineCompactPush + ReadyCompactPassParamsBda");
            ValidateSpirvModule(words, "Ready_PS_FragCoord_BDA_1");
        }
        {
            ready.SetPassParamsBda(false);
            std::vector<u32> words;
            Spirv::Error err;
            Expect(Spirv::Generate(ir, cfg, plan, Spirv::Stage::Fragment, words, &err, nullptr, 64u,
                                   nullptr, nullptr, nullptr, 65535u, nullptr, &fs, 0u, false, false,
                                   nullptr, nullptr, nullptr, false, false, 0u, &ready),
                   "Ready PS FragCoord.x/y (BDA=0) generates: " + err.reason + " " + err.detail);
            Expect(has_op_name(words, "ReadyCompactPassPush"),
                   "Ready PS FragCoord.x/y (BDA=0) uses ReadyCompactPassPush");
            ValidateSpirvModule(words, "Ready_PS_FragCoord_BDA_0");
        }
    }

    // BB_GAME_VK_DIRECT_MULTI_DRAW: Ready VS (base_row_id + gl_DrawID -> Flat Location 29) + Ready PS.
    {
        Spirv::ResetMultiDrawRuntimeUsable();
        auto vs_ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        vs_ex.control.exp.target = 12;
        vs_ex.control.exp.en = 0xFu;
        vs_ex.control.exp.done = 1;
        Src(vs_ex, 0, OperandField::VectorGPR, 4);
        Src(vs_ex, 1, OperandField::VectorGPR, 5);
        Src(vs_ex, 2, OperandField::VectorGPR, 6);
        Src(vs_ex, 3, OperandField::VectorGPR, 7);
        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

        Ps4Abi::CfgState vs_cfg;
        Ps4Abi::IrProgram vs_ir;
        Plan::Plan vs_plan;
        Expect(BuildGcnPipeline(std::array<GcnInst, 2>{vs_ex, end}, vs_cfg, vs_ir, vs_plan),
               "MultiDraw VS pipeline");

        Spirv::VertexStageInfo vs{};
        vs.num_input_vgprs = 1u;
        Spirv::PulledVertexAttribute pattr{};
        pattr.dest_vgpr = 4u;
        pattr.sgpr_base = 2u;
        pattr.dword_offset = 0u;
        pattr.data_format = 14u;
        pattr.num_format = 7u;
        vs.pulled.push_back(pattr);

        auto ps_add = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Dst(ps_add, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(ps_add, 0, OperandField::ScalarGPR, 0, ScalarType::Float32);
        Src(ps_add, 1, OperandField::VectorGPR, 0, ScalarType::Float32);
        auto ps_ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        ps_ex.control.exp.target = 0;
        ps_ex.control.exp.en = 0xFu;
        ps_ex.control.exp.done = 1;
        ps_ex.control.exp.vm = 1;
        Src(ps_ex, 0, OperandField::VectorGPR, 0);
        Src(ps_ex, 1, OperandField::VectorGPR, 1);
        Src(ps_ex, 2, OperandField::VectorGPR, 0);
        Src(ps_ex, 3, OperandField::VectorGPR, 1);

        Ps4Abi::CfgState ps_cfg;
        Ps4Abi::IrProgram ps_ir;
        Plan::Plan ps_plan;
        Expect(BuildGcnPipeline(std::array<GcnInst, 3>{ps_add, ps_ex, end}, ps_cfg, ps_ir, ps_plan),
               "MultiDraw PS pipeline");

        Spirv::FragmentStageInfo fs{};
        fs.pos_x = true;
        fs.pos_y = true;

        Spirv::ReadyInfo r_off{};
        r_off.page_shift = 16u;
        r_off.gpu_flat_prep = Spirv::ReadyGpuFlatPrepFlag{true, true, false};
        r_off.typed_spec = true;
        r_off.typed_hw = true;
        r_off.flat_roots = true;
        r_off.tsharp_index = true;
        r_off.uniform_flat = true;

        Spirv::ReadyInfo r_on = r_off;
        r_on.SetMultiDraw(true);

        std::vector<u32> vs_w_off, vs_w_on, ps_w_off, ps_w_on;
        Spirv::Error err{};
        Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_w_off, &err, nullptr,
                               64u, nullptr, nullptr, nullptr, 65535u, &vs, nullptr, 0u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &r_off),
               "MultiDraw=0 VS generates");
        Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_w_on, &err, nullptr,
                               64u, nullptr, nullptr, nullptr, 65535u, &vs, nullptr, 0u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &r_on),
               "MultiDraw=1 VS generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(vs_w_on, "Ready_VS_MultiDraw_1");
        Expect(vs_w_on != vs_w_off, "MultiDraw=1 VS differs from MultiDraw=0 VS");

        Expect(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_w_off, &err, nullptr,
                               64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs, 1u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &r_off),
               "MultiDraw=0 PS generates");
        Expect(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_w_on, &err, nullptr,
                               64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs, 1u, false, false,
                               nullptr, nullptr, nullptr, false, false, 0u, &r_on),
               "MultiDraw=1 PS generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(ps_w_on, "Ready_PS_MultiDraw_1");
        Expect(ps_w_on != ps_w_off, "MultiDraw=1 PS differs from MultiDraw=0 PS");

        // Regression: multistage Ready VS must mask draw_id with DynamicColorSpecRowMask (0x3FFFF)
        // when BB_GPL_FS_DYNAMIC_SPEC=1 and BB_V2_READY_UNIFIED_FS_MULTISTAGE=1, otherwise upper
        // packed color-spec bits multiply the row stride and cause an SQC GPUVM page fault.
        auto has_u32_const = [](const std::vector<u32>& words, u32 val) {
            for (size_t i = 5; i < words.size();) {
                const u32 wc = words[i] >> 16;
                const u32 op = words[i] & 0xFFFFu;
                if (wc == 0) break;
                if (op == u32(spv::Op::OpConstant) && wc == 4 && words[i + 3] == val) {
                    return true;
                }
                i += wc;
            }
            return false;
        };
        Spirv::ReadyInfo r_ms = r_off;
        r_ms.multistage = true;
        Spirv::ReadyInfo r_ms_md = r_on;
        r_ms_md.multistage = true;
        {
            ScopedEnv dyn_env("BB_GPL_FS_DYNAMIC_SPEC", "1");
            ScopedEnv ms_env("BB_V2_READY_UNIFIED_FS_MULTISTAGE", "1");
            std::vector<u32> ms_vs, ms_vs_md;
            Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, ms_vs, &err,
                                   nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs, nullptr,
                                   0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                                   &r_ms),
                   "Multistage unified FS VS generates: " + err.reason + " " + err.detail);
            ValidateSpirvModule(ms_vs, "Ready_VS_Multistage_UnifiedFs");
            Expect(has_u32_const(ms_vs, 0x3FFFFu),
                   "Multistage Ready VS masks draw_id with DynamicColorSpecRowMask (0x3FFFF)");

            Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, ms_vs_md, &err,
                                   nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs, nullptr,
                                   0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                                   &r_ms_md),
                   "Multistage MultiDraw unified FS VS generates: " + err.reason + " " + err.detail);
            ValidateSpirvModule(ms_vs_md, "Ready_VS_Multistage_MultiDraw_UnifiedFs");
            Expect(has_u32_const(ms_vs_md, 0x3FFFFu),
                   "Multistage MultiDraw Ready VS masks draw_id with DynamicColorSpecRowMask");
        }
        {
            ScopedEnv dyn_env("BB_GPL_FS_DYNAMIC_SPEC", "1");
            ScopedEnv ms_env("BB_V2_READY_UNIFIED_FS_MULTISTAGE", "0");
            std::vector<u32> ms_vs_off;
            Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, ms_vs_off, &err,
                                   nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs, nullptr,
                                   0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                                   &r_ms),
                   "Multistage legacy FS VS generates: " + err.reason + " " + err.detail);
            Expect(!has_u32_const(ms_vs_off, 0x3FFFFu),
                   "Multistage Ready VS omits DynamicColorSpecRowMask when unified FS is off");
        }
    }

    // Semantic-ID interpolant locations: VS PARAM0/PARAM1 mapped to semantics 5/2 match FS inputs.
    {
        auto vs_pos = Make("EXP", Encoding::EXP, InstCategory::Export);
        vs_pos.control.exp.target = 12;
        vs_pos.control.exp.en = 0xFu;
        vs_pos.control.exp.vm = 0;
        Src(vs_pos, 0, OperandField::VectorGPR, 0);
        Src(vs_pos, 1, OperandField::VectorGPR, 0);
        Src(vs_pos, 2, OperandField::VectorGPR, 0);
        Src(vs_pos, 3, OperandField::VectorGPR, 0);

        auto vs_p0 = Make("EXP", Encoding::EXP, InstCategory::Export);
        vs_p0.control.exp.target = 32; // PARAM0 -> semantic 5
        vs_p0.control.exp.en = 0x1u;
        Src(vs_p0, 0, OperandField::VectorGPR, 1);

        auto vs_p1 = Make("EXP", Encoding::EXP, InstCategory::Export);
        vs_p1.control.exp.target = 33; // PARAM1 -> semantic 2
        vs_p1.control.exp.en = 0x1u;
        vs_p1.control.exp.done = 1;
        Src(vs_p1, 0, OperandField::VectorGPR, 2);

        const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        Ps4Abi::CfgState vs_cfg;
        Ps4Abi::IrProgram vs_ir;
        Plan::Plan vs_plan;
        Expect(BuildGcnPipeline(std::array<GcnInst, 4>{vs_pos, vs_p0, vs_p1, end}, vs_cfg, vs_ir,
                                vs_plan),
               "SemanticLoc VS pipeline");

        Spirv::VertexStageInfo vs{};
        vs.has_param_locations = true;
        for (u32 i = 0; i < vs.param_locations.size(); ++i) {
            vs.param_locations[i] = u8(i);
        }
        vs.param_locations[0] = 5;
        vs.param_locations[1] = 2;

        std::vector<u32> vs_words;
        Spirv::Error err{};
        Expect(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_words, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs),
               "SemanticLoc VS generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(vs_words, "SemanticLoc_VS");

        auto has_loc_decorate = [](const std::vector<u32>& words, u32 loc) {
            for (size_t i = 5; i < words.size();) {
                const u32 wc = words[i] >> 16;
                const u32 op = words[i] & 0xFFFFu;
                if (wc == 0) break;
                if (op == u32(spv::Op::OpDecorate) && wc >= 4 &&
                    words[i + 2] == u32(spv::Decoration::Location) && words[i + 3] == loc) {
                    return true;
                }
                i += wc;
            }
            return false;
        };
        Expect(has_loc_decorate(vs_words, 5u), "SemanticLoc VS exports PARAM0 at Location 5");
        Expect(has_loc_decorate(vs_words, 2u), "SemanticLoc VS exports PARAM1 at Location 2");

        auto fs_m0 = Make("V_INTERP_MOV_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        fs_m0.control.vintrp.attr = 0;
        fs_m0.control.vintrp.chan = 0;
        Dst(fs_m0, 0, OperandField::VectorGPR, 2);
        Src(fs_m0, 0, OperandField::VectorGPR, 2);

        auto fs_m1 = Make("V_INTERP_MOV_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        fs_m1.control.vintrp.attr = 1;
        fs_m1.control.vintrp.chan = 0;
        Dst(fs_m1, 0, OperandField::VectorGPR, 3);
        Src(fs_m1, 0, OperandField::VectorGPR, 2);

        auto fs_m2_p1 = Make("V_INTERP_P1_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        fs_m2_p1.control.vintrp.attr = 2;
        fs_m2_p1.control.vintrp.chan = 0;
        Dst(fs_m2_p1, 0, OperandField::VectorGPR, 4);
        Src(fs_m2_p1, 0, OperandField::VectorGPR, 0);

        auto fs_m2_p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
        fs_m2_p2.control.vintrp.attr = 2;
        fs_m2_p2.control.vintrp.chan = 0;
        Dst(fs_m2_p2, 0, OperandField::VectorGPR, 4);
        Src(fs_m2_p2, 0, OperandField::VectorGPR, 1);

        auto fs_add = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Dst(fs_add, 0, OperandField::VectorGPR, 2);
        Src(fs_add, 0, OperandField::VectorGPR, 2);
        Src(fs_add, 1, OperandField::VectorGPR, 3);

        auto fs_add2 = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Dst(fs_add2, 0, OperandField::VectorGPR, 2);
        Src(fs_add2, 0, OperandField::VectorGPR, 2);
        Src(fs_add2, 1, OperandField::VectorGPR, 4);

        auto fs_ex = Make("EXP", Encoding::EXP, InstCategory::Export);
        fs_ex.control.exp.target = 0;
        fs_ex.control.exp.en = 0x1u;
        fs_ex.control.exp.done = 1;
        fs_ex.control.exp.vm = 1;
        Src(fs_ex, 0, OperandField::VectorGPR, 2);

        Ps4Abi::CfgState ps_cfg;
        Ps4Abi::IrProgram ps_ir;
        Plan::Plan ps_plan;
        Expect(BuildGcnPipeline(
                   std::array<GcnInst, 8>{fs_m0, fs_m1, fs_m2_p1, fs_m2_p2, fs_add, fs_add2, fs_ex,
                                          end},
                   ps_cfg, ps_ir, ps_plan),
               "SemanticLoc FS pipeline");

        Spirv::FragmentStageInfo fs{};
        fs.persp_center = true;
        fs.num_inputs = 3;
        fs.inputs[0] = {.location = 2, .default_value = 0, .is_default = false, .is_flat = true};
        fs.inputs[1] = {.location = 5, .default_value = 0, .is_default = false, .is_flat = true};
        fs.inputs[2] = {.location = 9, .default_value = 3, .is_default = true, .is_flat = false};

        std::vector<u32> ps_words;
        Expect(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_words, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs),
               "SemanticLoc FS generates: " + err.reason + " " + err.detail);
        ValidateSpirvModule(ps_words, "SemanticLoc_FS");
        Expect(has_loc_decorate(ps_words, 2u), "SemanticLoc FS reads slot 0 at Location 2");
        Expect(has_loc_decorate(ps_words, 5u), "SemanticLoc FS reads slot 1 at Location 5");
        Expect(!has_loc_decorate(ps_words, 9u), "SemanticLoc FS default slot 2 emits no Location 9 input");

        // Regression tests for BB_V2_SEMANTIC_LOCATIONS pair consistency, QuadList/RectList
        // auxiliary tessellation forwarding, and GS output remapping (prevents missing fire/fog/
        // blood decal effects when VS/GS lacks vs_sem or TCS/TES drops semantic locations 15..25).
        {
            using Vulkan::ShaderV2::ShaderScanner;
            ShaderScanner::ClearSemanticsForTest();

            constexpr u64 kVsWithSem = 0x1111111111111111ull;
            constexpr u64 kVsWithoutSem = 0x2222222222222222ull;
            constexpr u64 kPsWithSem = 0x3333333333333333ull;
            constexpr u64 kPsWithoutSem = 0x4444444444444444ull;
            constexpr u64 kGsCopyMissing = 0x5555555555555555ull;

            ShaderScanner::VsSemanticLookup vs_map{};
            for (u32 i = 0; i < 32u; ++i) {
                vs_map.out_to_semantic[i] = u8(i);
            }
            vs_map.out_to_semantic[0] = 15u;
            vs_map.out_to_semantic[1] = 16u;
            vs_map.out_to_semantic[2] = 18u;

            ShaderScanner::PsSemanticLookup ps_map{};
            ps_map.num_inputs = 3u;
            ps_map.input_semantics[0] = 15u;
            ps_map.input_semantics[1] = 16u;
            ps_map.input_semantics[2] = 18u;

            ShaderScanner::SetSemanticsForTest(kVsWithSem, &vs_map, kPsWithSem, &ps_map);

            Shader::Profile prof{};
            prof.max_vertex_output_components = 128u;
            prof.max_fragment_input_components = 128u;

            Shader::HwFragmentRuntimeInfo fs_hw{};
            fs_hw.num_inputs = 3u;
            fs_hw.inputs[0].param_index = 0u;
            fs_hw.inputs[0].is_default = false;
            fs_hw.inputs[1].param_index = 1u;
            fs_hw.inputs[1].is_default = false;
            fs_hw.inputs[2].param_index = 2u;
            fs_hw.inputs[2].is_default = false;

            Expect(Vulkan::ShaderV2::UseSemanticLocationsForPair(prof, kVsWithSem, kPsWithSem,
                                                                 &fs_hw),
                   "SemanticLoc pair: matching VS+PS enabled");
            Expect(!Vulkan::ShaderV2::UseSemanticLocationsForPair(prof, kVsWithoutSem, kPsWithSem,
                                                                  &fs_hw),
                   "SemanticLoc pair: missing VS semantic map disables semantic locations");
            Expect(!Vulkan::ShaderV2::UseSemanticLocationsForPair(prof, kVsWithSem, kPsWithoutSem,
                                                                  &fs_hw),
                   "SemanticLoc pair: missing PS semantic map disables semantic locations");
            Expect(Vulkan::ShaderV2::UseSemanticLocationsForPair(prof, kVsWithSem, 0ull, nullptr),
                   "SemanticLoc pair: depth-only draw with VS semantic map stays enabled");

            // Custom SPI_PS_INPUT_CNTL mismatch (slot 1 reads param 2 = sem 18 != ps_sem 16).
            Shader::HwFragmentRuntimeInfo mismatch_hw = fs_hw;
            mismatch_hw.inputs[1].param_index = 2u;
            Expect(!Vulkan::ShaderV2::UseSemanticLocationsForPair(prof, kVsWithSem, kPsWithSem,
                                                                  &mismatch_hw),
                   "SemanticLoc pair: SPI_PS_INPUT_CNTL mismatch disables semantic locations");

            // QuadList/RectList aux tessellation must forward semantic locations 15, 16, 18.
            const auto aux_sem_locs =
                Vulkan::ShaderV2::ResolveAuxTessLocations(fs_hw, kPsWithSem, true);
            ExpectEq(aux_sem_locs.size(), size_t{3u}, "AuxTess semantic loc count == 3");
            if (aux_sem_locs.size() == 3u) {
                ExpectEq(aux_sem_locs[0], 15u, "AuxTess semantic loc[0] == 15");
                ExpectEq(aux_sem_locs[1], 16u, "AuxTess semantic loc[1] == 16");
                ExpectEq(aux_sem_locs[2], 18u, "AuxTess semantic loc[2] == 18");
            }
            const auto aux_fs = Vulkan::ShaderV2::MakeAuxTessFragmentInfo(aux_sem_locs);
            const auto tcs_words =
                Spirv::EmitAuxTessShader(Spirv::AuxTessKind::QuadListTCS, aux_fs, true);
            const auto tes_words =
                Spirv::EmitAuxTessShader(Spirv::AuxTessKind::PassthroughTES, aux_fs, true);
            Expect(has_loc_decorate(tcs_words, 15u) && has_loc_decorate(tcs_words, 16u) &&
                       has_loc_decorate(tcs_words, 18u),
                   "QuadListTCS forwards semantic locations 15, 16, 18");
            Expect(!has_loc_decorate(tcs_words, 0u) && !has_loc_decorate(tcs_words, 1u),
                   "QuadListTCS does not emit stale raw locations 0/1");
            Expect(has_loc_decorate(tes_words, 15u) && has_loc_decorate(tes_words, 16u) &&
                       has_loc_decorate(tes_words, 18u),
                   "PassthroughTES forwards semantic locations 15, 16, 18");

            const auto aux_raw_locs =
                Vulkan::ShaderV2::ResolveAuxTessLocations(fs_hw, kPsWithSem, false);
            ExpectEq(aux_raw_locs.size(), size_t{3u}, "AuxTess raw loc count == 3");
            if (aux_raw_locs.size() == 3u) {
                ExpectEq(aux_raw_locs[0], 0u, "AuxTess raw loc[0] == 0");
                ExpectEq(aux_raw_locs[1], 1u, "AuxTess raw loc[1] == 1");
                ExpectEq(aux_raw_locs[2], 2u, "AuxTess raw loc[2] == 2");
            }

            // GS copy shader missing from g_vs_semantics still remaps GS outputs to PS semantics
            // 15, 16, 18, keeping all components of each param together and assigning a non-
            // conflicting location to unread param 3.
            std::vector<Spirv::GeometryOutput> gs_outs{
                {.ring_offset = 0u, .location = 0u, .component = 0u, .position = true},
                {.ring_offset = 16u, .location = 0u, .component = 0u, .position = false},
                {.ring_offset = 20u, .location = 0u, .component = 1u, .position = false},
                {.ring_offset = 32u, .location = 1u, .component = 0u, .position = false},
                {.ring_offset = 48u, .location = 2u, .component = 0u, .position = false},
                {.ring_offset = 64u, .location = 3u, .component = 0u, .position = false},
            };
            Expect(Vulkan::ShaderV2::RemapGeometryOutputsForSemantics(
                       prof, kGsCopyMissing, kPsWithSem, &fs_hw, gs_outs),
                   "GS remap succeeds without vs_copy_hash using PS semantic map");
            Expect(gs_outs[0].position && gs_outs[0].location == 0u,
                   "GS remap leaves position untouched");
            ExpectEq(u32(gs_outs[1].location), 15u, "GS param 0.x -> semantic 15");
            ExpectEq(u32(gs_outs[2].location), 15u, "GS param 0.y -> semantic 15");
            ExpectEq(u32(gs_outs[3].location), 16u, "GS param 1.x -> semantic 16");
            ExpectEq(u32(gs_outs[4].location), 18u, "GS param 2.x -> semantic 18");
            Expect(gs_outs[5].location != 15u && gs_outs[5].location != 16u &&
                       gs_outs[5].location != 18u,
                   "GS unread param 3 avoids collision with active semantics");

            // Conflict case: two FS inputs reference the same GS param 0 with different semantics.
            Shader::HwFragmentRuntimeInfo conflict_hw = fs_hw;
            conflict_hw.inputs[1].param_index = 0u;
            std::vector<Spirv::GeometryOutput> gs_conflict{
                {.ring_offset = 16u, .location = 0u, .component = 0u, .position = false},
            };
            Expect(!Vulkan::ShaderV2::RemapGeometryOutputsForSemantics(
                       prof, kGsCopyMissing, kPsWithSem, &conflict_hw, gs_conflict),
                   "GS remap falls back cleanly on conflicting param->semantic mapping");
            ExpectEq(u32(gs_conflict[0].location), 0u,
                     "GS conflict leaves output location unchanged at 0");

            ShaderScanner::ClearSemanticsForTest();
        }
    }

    if (failures != 0) {
        std::printf("v2-spirv-quality-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("v2-spirv-quality-test: PASS\n");
    return 0;
}
