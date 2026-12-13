// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 3: GCN ISA SSA lowering emitter.
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/mimg_modifiers.h"
#include "shader/v2/ir/emitter.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "platform/ps4_core_api.h"

namespace GcnV2::Ir {

u64 Emitter::EntryBits(u32 var) const {
    return program.IsExecVar(var) ? program.InitialExecMask() : 0;
}

u32 Emitter::ValueOfVar(u32 var) {
    if (var >= stacks.size()) {
        return program.Undef(Type::B32, true);
    }
    auto& stack = stacks[var];
    if (!stack.empty()) {
        return stack.back();
    }
    if (entry_values[var] == NoValue) {
        entry_values[var] = program.AddValue(program.VarType(var), program.VarUniform(var),
                                             ValueKind::Entry, var, EntryBits(var));
    }
    stack.push_back(entry_values[var]);
    return entry_values[var];
}

void Emitter::DefineVar(u32 var, u32 value) {
    if (var == NoVar || var >= stacks.size()) {
        return;
    }
    program.SetValueVar(value, var);
    if (lane_region_open &&
        std::ranges::none_of(deferred_vars, [var](const auto& entry) { return entry.first == var; })) {
        deferred_vars.emplace_back(var, ValueOfVar(var));
    }
    auto& stack = stacks[var];
    changes.emplace_back(var, u32(stack.size()));
    stack.push_back(value);
}

namespace {

bool DeferLaneSelectEnabled() {
    return HostDeferLaneSelect();
}

bool IsDecodedDst(const GcnV2::InstOperand& dst) {
    return dst.field != OperandField::Undefined && dst.type != GcnV2::ScalarType::Undefined;
}

bool WritesExec(const GcnV2::Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    if (name.starts_with("V_CMPX") || name.starts_with("V_CMPSX") ||
        name.find("SAVEEXEC") != std::string_view::npos || name.starts_with("S_CBRANCH_JOIN") ||
        name.find("_FORK") != std::string_view::npos) {
        return true;
    }
    for (const GcnV2::InstOperand& dst : inst.dst) {
        if (!IsDecodedDst(dst)) {
            continue;
        }
        if (dst.field == OperandField::ExecLo || dst.field == OperandField::ExecHi) {
            return true;
        }
    }
    return false;
}

bool BlockIsLoopHeader(const CfgState& cfg, u32 block) {
    if (block >= cfg.BlockCount()) {
        return false;
    }
    for (const u32 pred : cfg.BlockPreds(block)) {
        if (cfg.IsReachable(pred) && cfg.Dominates(block, pred)) {
            return true;
        }
    }
    return false;
}

bool LaneRegionsEnabled() {
    return HostLaneRegions();
}

bool SafeInRegion(const GcnV2::Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    if (name.starts_with("S_")) {
        return inst.dst_count == 0 &&
               (name.starts_with("S_WAITCNT") || name.starts_with("S_NOP") ||
                name.starts_with("S_SETPRIO") || name.starts_with("S_SLEEP"));
    }
    for (const GcnV2::InstOperand& dst : inst.dst) {
        if (IsDecodedDst(dst) && dst.field != OperandField::VectorGPR) {
            return false;
        }
    }
    if (name.find("LANE") != std::string_view::npos || name.find("SWIZZLE") != std::string_view::npos ||
        name.find("PERMUTE") != std::string_view::npos || name.starts_with("EXP") ||
        name.starts_with("V_CMP") || name.starts_with("IMAGE_GET_LOD") ||
        name.starts_with("DS_APPEND") || name.starts_with("DS_CONSUME")) {
        return false;
    }
    if (name.starts_with("IMAGE_SAMPLE") || name.starts_with("IMAGE_GATHER")) {
        for (size_t at = 0; at < name.size();) {
            const size_t end = std::min(name.find('_', at), name.size());
            const std::string_view token = name.substr(at, end - at);
            if (token == "L" || token == "LZ" || token == "D") {
                return true;
            }
            at = end + 1;
        }
        return false;
    }
    return true;
}

u32 DeferrableBlock(std::span<const GcnV2::Inst> insts, u32 begin, u32 end, const char*& name_out) {
    u32 result = 0;
    for (u32 i = begin; i <= end && i < insts.size(); ++i) {
        const GcnV2::Inst& inst = insts[i];
        if (WritesExec(inst) && result == 0) {
            name_out = inst.name;
            result = 1;
        }
        const std::string_view name = inst.name ? inst.name : "";
        if (name.find("lane") != std::string_view::npos ||
            name.find("swizzle") != std::string_view::npos ||
            name.find("permute") != std::string_view::npos) {
            name_out = inst.name;
            return 2;
        }
    }
    return result;
}

} // namespace

bool Emitter::DeferLaneSelect(u32 var, u32 entry_value) {
    if (!defer_lane_select) {
        return false;
    }
    if (deferred_exec == NoValue) {
        deferred_exec = Exec();
    }
    if (std::ranges::none_of(deferred_vars, [var](const auto& entry) { return entry.first == var; })) {
        deferred_vars.emplace_back(var, entry_value);
    }
    return true;
}

void Emitter::RenameBlock(u32 cfg_block) {
    if (cfg_block >= cfg.BlockCount()) {
        return;
    }
    const u32 ir_index = program.BlockOfCfg(cfg_block);
    if (ir_index == NoBlock) {
        return;
    }
    const size_t change_mark = changes.size();
    block_index = ir_index;
    const IrBlockInfo ir_block = program.Block(ir_index);
    block_divergent = ir_block.divergent;

    for (u32 phi_idx = 0; phi_idx < ir_block.phi_count; ++phi_idx) {
        const PhiInfo phi = program.Phi(ir_index, phi_idx);
        DefineVar(phi.var, phi.result);
    }

    const CfgBlockInfo machine_block = cfg.BlockInfo(cfg_block);
    const char* refuser = nullptr;
    const u32 refusal = ir_block.divergent ? DeferrableBlock(insts, machine_block.begin_index,
                                                               machine_block.end_index, refuser)
                                            : 0;
    defer_lane_select = DeferLaneSelectEnabled() && ir_block.divergent && refusal != 2;
    static const bool defer_stats = HostDeferStats();
    if (defer_stats && ir_block.divergent) {
        static std::atomic<u64> counts[3]{};
        static std::atomic<u64> total{0};
        counts[refusal].fetch_add(1, std::memory_order_relaxed);
        static std::mutex names_mutex;
        static std::map<std::string, u64> names;
        if (refuser != nullptr) {
            std::scoped_lock lock{names_mutex};
            ++names[refuser];
        }
        if (total.fetch_add(1) % 2000 == 1999) {
            std::scoped_lock lock{names_mutex};
            std::string top;
            for (const auto& [n, c] : names) {
                top += fmt::format(" {}:{}", n, c);
            }
            std::printf("V2 defer: divergent blocks %llu deferrable, %llu write EXEC, %llu cross-lane;%s\n",
                        (unsigned long long)counts[0].load(), (unsigned long long)counts[1].load(),
                        (unsigned long long)counts[2].load(), top.c_str());
        }
    }
    deferred_exec = NoValue;
    deferred_vars.clear();
    lane_region_open = false;
    bool& region_open = lane_region_open;
    const auto flush_deferred = [&] {
        const bool merge = region_open;
        std::vector<u32> merge_values;
        if (region_open) {
            merge_values.reserve(deferred_vars.size());
            for (const auto& [var, entry_value] : deferred_vars) {
                merge_values.push_back(
                    EnsureType(ValueOfVar(var), program.Value(entry_value).type));
            }
            program.AddVoid(block_index, Op::LaneRegionEnd, {}, 0, 0, current_pc);
            region_open = false;
        }
        size_t merge_index = 0;
        for (const auto& [var, entry_value] : deferred_vars) {
            const u32 value = merge ? merge_values[merge_index++] : ValueOfVar(var);
            const Type type =
                merge ? program.Value(entry_value).type : program.Value(value).type;
            DefineVar(var, Emit(Op::LaneSelect, type, false, {deferred_exec, value, entry_value},
                                0, merge ? u32(FlagRegionMerge) : 0u));
        }
        deferred_vars.clear();
        deferred_exec = NoValue;
    };
    bool block_lifted_loop = false;
    if (has_exec_lifts) {
        bool is_branch = false, skip = false, demote = false;
        cfg.QueryExecLift(cfg_block, 0, is_branch, skip, demote, block_lifted_loop);
    }
    const bool regions = defer_lane_select && LaneRegionsEnabled() &&
                         (!BlockIsLoopHeader(cfg, cfg_block) || block_lifted_loop);
    for (u32 i = machine_block.begin_index; i <= machine_block.end_index && i < insts.size();
         ++i) {
        current_pc = cfg.IndexToPc(i);
        if (has_exec_lifts) {
            bool is_branch = false, skip = false, demote = false, lifted_hdr = false;
            cfg.QueryExecLift(cfg_block, i, is_branch, skip, demote, lifted_hdr);
            if (is_branch) {
                if (defer_lane_select) {
                    flush_deferred();
                }
                const std::string_view bname = insts[i].name ? insts[i].name : "";
                u32 branch_cond = NoValue;
                if (bname.starts_with("V_CMPX") || bname.starts_with("V_CMPSX")) {
                    TranslateVopc(insts[i], false, &branch_cond);
                } else {
                    u32 mask_src = 0;
                    if (bname == "S_ANDN2_B64") {
                        mask_src = 1;
                    } else if (bname == "S_AND_B64" && insts[i].src_count >= 2 &&
                               insts[i].src[0].field == OperandField::ExecLo) {
                        mask_src = 1;
                    }
                    const u32 mask = ReadSrc(insts[i], mask_src, Type::B64);
                    branch_cond = Emit(Op::LaneMask, Type::U1, false, {mask});
                }
                program.SetBranchCond(block_index, branch_cond);
                continue;
            }
            if (skip) {
                continue;
            }
            if (demote) {
                TranslateDemote(insts[i]);
                continue;
            }
        }
        if (defer_lane_select && WritesExec(insts[i])) {
            flush_deferred();
        } else if (regions) {
            const bool safe = SafeInRegion(insts[i]);
            if (region_open && !safe) {
                flush_deferred();
            } else if (!region_open && safe && insts[i].name != nullptr &&
                       !std::string_view(insts[i].name).starts_with("S_")) {
                if (deferred_exec == NoValue) {
                    deferred_exec = Exec();
                }
                program.AddVoid(block_index, Op::LaneRegionBegin, {deferred_exec}, 0, 0, current_pc);
                region_open = true;
            }
        }
        TranslateInstruction(insts[i]);
    }
    if (defer_lane_select) {
        flush_deferred();
        defer_lane_select = false;
    }
    if (!bb_env_off("BB_V2_SSA_OPT")) {
        const IrBlockInfo cur_info = program.Block(block_index);
        if (cur_info.branch_cond == NoValue) {
            switch (cur_info.cond) {
            case Ps4Abi::BranchCond::Scc0:
            case Ps4Abi::BranchCond::Scc1:
                program.SetBranchCond(block_index, Scc());
                break;
            case Ps4Abi::BranchCond::Vccz:
            case Ps4Abi::BranchCond::Vccnz:
                program.SetBranchCond(block_index, ValueOfVar(GcnReg::Vcc()));
                break;
            case Ps4Abi::BranchCond::Execz:
            case Ps4Abi::BranchCond::Execnz:
                program.SetBranchCond(block_index, Exec());
                break;
            default:
                break;
            }
        }
    }

    for (const Edge& edge : cfg.BlockSuccs(cfg_block)) {
        if (edge.target == NoBlock) {
            continue;
        }
        const u32 target = program.BlockOfCfg(edge.target);
        if (target == NoBlock) {
            continue;
        }
        const IrBlockInfo target_info = program.Block(target);
        for (u32 phi_idx = 0; phi_idx < target_info.phi_count; ++phi_idx) {
            const PhiInfo phi = program.Phi(target, phi_idx);
            program.SetPhiIncomingAt(target, phi_idx, cfg_block,
                                     EnsureType(ValueOfVar(phi.var), phi.type));
        }
    }

    for (const u32 child : dom_children[cfg_block]) {
        RenameBlock(child);
    }

    while (changes.size() > change_mark) {
        const auto [var, previous_size] = changes.back();
        changes.pop_back();
        stacks[var].resize(previous_size);
    }
    block_index = NoBlock;
    block_divergent = false;
}

void Emitter::FinishPhis() {
    const u32 bc = program.BlockCount();
    for (u32 b = 0; b < bc; ++b) {
        const IrBlockInfo binfo = program.Block(b);
        for (u32 phi_idx = 0; phi_idx < binfo.phi_count; ++phi_idx) {
            const PhiInfo phi = program.Phi(b, phi_idx);
            const auto incoming = program.Incoming(phi);
            for (u32 p = 0; p < u32(incoming.size()); ++p) {
                if (incoming[p] == NoValue) {
                    program.SetPhiIncomingAt(b, phi_idx, p, program.Undef(phi.type, phi.uniform));
                }
            }
        }
    }
}

void Emitter::CollectCubeMemNodes() {
    cube_mem_nodes.clear();
    if (cube_id_values.empty() && cube_uv_values.empty()) {
        return;
    }
    const u32 value_count = program.ValueCount();
    const auto traces_to = [&](u32 root, const std::unordered_set<u32>& seeds) -> bool {
        if (seeds.empty() || root == NoValue || root >= value_count) {
            return false;
        }
        // BFS (not LIFO DFS) so Op::LaneSelect / Phi merges in divergent blocks inspect the
        // direct active-lane arm at depth 1 before traversing deep prior register history.
        std::vector<u32> queue;
        queue.reserve(64);
        std::unordered_set<u32> visited;
        visited.reserve(64);
        queue.push_back(root);
        visited.insert(root);
        for (size_t head = 0; head < queue.size() && visited.size() <= 512u; ++head) {
            const u32 v = queue[head];
            if (seeds.contains(v)) {
                return true;
            }
            if (v >= value_count) {
                continue;
            }
            const auto val = program.Value(v);
            auto push = [&](u32 next) {
                if (next != NoValue && next < value_count && visited.insert(next).second) {
                    queue.push_back(next);
                }
            };
            if (val.kind == ValueKind::Phi && val.block != NoBlock) {
                for (const u32 inc : program.Incoming(program.Phi(val.block, val.index))) {
                    push(inc);
                }
            } else if (val.kind == ValueKind::Inst && val.block != NoBlock) {
                const auto ci = program.Inst(val.block, val.index);
                const auto args = program.Args(ci);
                switch (ci.op) {
                case Op::Copy:
                case Op::Bitcast:
                case Op::CvtIToF:
                case Op::CvtUToF:
                case Op::CvtFToI:
                case Op::CvtFToU:
                case Op::FFloor:
                case Op::FCeil:
                case Op::FTrunc:
                case Op::FRndNe:
                case Op::FAdd:
                case Op::FSub:
                case Op::FMul:
                case Op::FFma:
                case Op::FMin:
                case Op::FMax:
                case Op::FAbs:
                case Op::FNeg:
                    for (const u32 a : args) {
                        push(a);
                    }
                    break;
                case Op::Select:
                case Op::LaneSelect:
                    if (args.size() >= 3) {
                        push(args[1]);
                        push(args[2]);
                    }
                    break;
                default:
                    break;
                }
            }
        }
        return false;
    };

    const u32 bc = program.BlockCount();
    const u32 mem_count = program.MemCount();
    for (u32 b = 0; b < bc; ++b) {
        const u32 ic = program.Block(b).inst_count;
        for (u32 ii = 0; ii < ic; ++ii) {
            const auto inst = program.Inst(b, ii);
            if (inst.imm >= mem_count) {
                continue;
            }
            const auto mem = program.Mem(inst.imm);
            if (inst.op != MemOpcode(mem.kind)) {
                continue;
            }
            if (mem.kind != MemKind::ImageSample && mem.kind != MemKind::ImageGather) {
                continue;
            }
            if (mem.address_arg == NoArg) {
                continue;
            }
            const u32 mods = mem.image_mods;
            u32 mod_words = 0;
            mod_words += (mods & (1u << u32(GcnV2::MimgModifier::Offset))) != 0 ? 1u : 0u;
            mod_words += (mods & (1u << u32(GcnV2::MimgModifier::LodBias))) != 0 ? 1u : 0u;
            mod_words += (mods & (1u << u32(GcnV2::MimgModifier::Pcf))) != 0 ? 1u : 0u;
            if ((mods & ((1u << u32(GcnV2::MimgModifier::Derivative)) |
                         (1u << u32(GcnV2::MimgModifier::CoarseDerivative)))) != 0) {
                mod_words += 4u;
            }
            const auto args = program.Args(inst);
            const u32 u_idx = mem.address_arg + mod_words;
            const u32 v_idx = mem.address_arg + mod_words + 1u;
            const u32 z_idx = mem.address_arg + mod_words + 2u;
            const bool is_cube =
                (z_idx < args.size() && traces_to(args[z_idx], cube_id_values)) ||
                (u_idx < args.size() && v_idx < args.size() &&
                 traces_to(args[u_idx], cube_uv_values) &&
                 traces_to(args[v_idx], cube_uv_values));
            if (is_cube) {
                cube_mem_nodes.push_back(inst.imm);
            }
        }
    }
}

void Emitter::Run() {
    const u32 cfg_count = cfg.BlockCount();
    const u32 entry = cfg.Entry();
    dom_children.assign(cfg_count, {});
    for (u32 b = 0; b < cfg_count; ++b) {
        if (!cfg.IsReachable(b) || b == entry) {
            continue;
        }
        const u32 parent = cfg.Idom(b);
        if (parent < dom_children.size() && parent != b) {
            dom_children[parent].push_back(b);
        }
    }
    if (entry < cfg_count) {
        RenameBlock(entry);
    }
    FinishPhis();
    CollectCubeMemNodes();
    program.AddStats(stats_delta);
    stats_delta = {};
}

u32 Emitter::Emit(Op op, Type type, bool uniform, ArgList args, u32 imm, u32 flags, u32 pc) {
    if (block_index == NoBlock) {
        return NoValue;
    }
    return program.AddInst(block_index, op, type, uniform, args, imm, flags, pc);
}

u32 Emitter::ConvertConst(Type type, u64 bits, bool uniform) {
    if (type == Type::B64 || type == Type::F64) {
        const u32 lo = Emit(Op::Const, Type::B32, uniform, {}, u32(bits));
        const u32 hi = Emit(Op::Const, Type::B32, uniform, {}, u32(bits >> 32));
        const u32 pair = Emit(Op::Make64, Type::B64, uniform, {lo, hi});
        return type == Type::F64 ? BitcastValue(pair, Type::F64) : pair;
    }
    return Emit(Op::Const, type, uniform, {}, u32(bits));
}

u32 Emitter::Const32(u32 bits, bool uniform) {
    return ConvertConst(Type::B32, bits, uniform);
}

u32 Emitter::Const64(u64 bits, bool uniform) {
    return ConvertConst(Type::B64, bits, uniform);
}

u32 Emitter::ConstF32(f32 value, bool uniform) {
    return ConvertConst(Type::F32, std::bit_cast<u32>(value), uniform);
}

u32 Emitter::ConstF64(f64 value, bool uniform) {
    return ConvertConst(Type::F64, std::bit_cast<u64>(value), uniform);
}

u32 Emitter::ConstF16(u16 bits, bool uniform) {
    return ConvertConst(Type::F16, bits, uniform);
}

u32 Emitter::ConstU1(bool value, bool uniform) {
    return ConvertConst(Type::U1, value ? 1 : 0, uniform);
}

u32 Emitter::BitcastValue(u32 value, Type want) {
    if (block_index == NoBlock) {
        return value;
    }
    return program.BitcastInBlock(block_index, value, want, current_pc);
}

u32 Emitter::ExtendValue(u32 value, Type want, bool sign) {
    if (block_index == NoBlock) {
        return value;
    }
    return program.ExtendInBlock(block_index, value, want, sign, current_pc);
}

u32 Emitter::EnsureType(u32 value, Type want) {
    if (block_index == NoBlock) {
        return value;
    }
    return program.EnsureInBlock(block_index, value, want, current_pc);
}

} // namespace GcnV2::Ir
