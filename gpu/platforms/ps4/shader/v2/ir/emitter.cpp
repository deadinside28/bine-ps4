// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 3: GCN ISA SSA lowering emitter.
#include "shader/v2/ir/emitter.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/host.h"
#include "shader/v2/ir/rename.h"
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
    program.Value(value).var = var;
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
    if (const auto fn = GetShaderHostCallbacks().defer_lane_select) {
        return fn();
    }
    return true;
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

bool BlockIsLoopHeader(const Cfg::Program& cfg, const Cfg::Dominators& dominators, u32 block) {
    if (block >= cfg.blocks.size()) {
        return false;
    }
    for (const u32 pred : cfg.blocks[block].pred) {
        if (pred < dominators.reachable.size() && dominators.reachable[pred] != 0 &&
            dominators.Dominates(block, pred)) {
            return true;
        }
    }
    return false;
}

bool LaneRegionsEnabled() {
    if (const auto fn = GetShaderHostCallbacks().lane_regions) {
        return fn();
    }
    return true;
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
    if (cfg_block >= program.block_of_cfg.size()) {
        return;
    }
    const u32 ir_index = program.block_of_cfg[cfg_block];
    if (ir_index == NoBlock) {
        return;
    }
    const size_t change_mark = changes.size();
    block = &program.blocks[ir_index];
    block_index = ir_index;
    Block& ir_block = *block;

    for (Phi& phi : ir_block.phis) {
        DefineVar(phi.var, phi.result);
    }

    const Cfg::Block& machine_block = cfg.blocks[cfg_block];
    const char* refuser = nullptr;
    const u32 refusal = ir_block.divergent ? DeferrableBlock(insts, machine_block.begin_index,
                                                             machine_block.end_index, refuser)
                                           : 0;
    defer_lane_select = DeferLaneSelectEnabled() && ir_block.divergent && refusal != 2;
    static const bool defer_stats = bb_env_on("BB_V2_DEFER_STATS") != 0;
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
            program.AddVoid(*block, Op::LaneRegionEnd, {}, 0, 0, current_pc);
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
    const bool lifted_loop =
        exec_lifts != nullptr && cfg_block < exec_lifts->lifted_loop_header.size() &&
        exec_lifts->lifted_loop_header[cfg_block] != 0;
    const bool regions = defer_lane_select && LaneRegionsEnabled() &&
                         (!BlockIsLoopHeader(cfg, dominators, cfg_block) || lifted_loop);
    for (u32 i = machine_block.begin_index; i <= machine_block.end_index && i < insts.size();
         ++i) {
        current_pc = i < cfg.index_to_pc.size() ? cfg.index_to_pc[i] : 0;
        if (exec_lifts != nullptr) {
            if (cfg_block < exec_lifts->block_branch_inst.size() &&
                exec_lifts->block_branch_inst[cfg_block] == i) {
                if (defer_lane_select) {
                    flush_deferred();
                }
                const std::string_view bname = insts[i].name ? insts[i].name : "";
                if (bname.starts_with("V_CMPX") || bname.starts_with("V_CMPSX")) {
                    TranslateVopc(insts[i], false, &ir_block.branch_cond);
                } else {
                    u32 mask_src = 0;
                    if (bname == "S_ANDN2_B64") {
                        mask_src = 1;
                    } else if (bname == "S_AND_B64" && insts[i].src_count >= 2 &&
                               insts[i].src[0].field == OperandField::ExecLo) {
                        mask_src = 1;
                    }
                    const u32 mask = ReadSrc(insts[i], mask_src, Type::B64);
                    ir_block.branch_cond = Emit(Op::LaneMask, Type::U1, false, {mask});
                }
                continue;
            }
            if (i < exec_lifts->skip_inst.size() && exec_lifts->skip_inst[i] != 0) {
                continue;
            }
            if (i < exec_lifts->demote_inst.size() && exec_lifts->demote_inst[i] != 0) {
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
                program.AddVoid(*block, Op::LaneRegionBegin, {deferred_exec}, 0, 0, current_pc);
                region_open = true;
            }
        }
        TranslateInstruction(insts[i]);
    }
    if (defer_lane_select) {
        flush_deferred();
        defer_lane_select = false;
    }

    for (const Cfg::Edge& edge : machine_block.succ) {
        if (edge.target == Cfg::NoBlock || edge.target >= program.block_of_cfg.size()) {
            continue;
        }
        const u32 target = program.block_of_cfg[edge.target];
        if (target == NoBlock) {
            continue;
        }
        for (Phi& phi : program.blocks[target].phis) {
            program.MutableIncoming(phi)[cfg_block] = EnsureType(ValueOfVar(phi.var), phi.type);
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
    block = nullptr;
}

void Emitter::FinishPhis() {
    for (Block& ir_block : program.blocks) {
        for (Phi& phi : ir_block.phis) {
            for (u32& incoming : program.MutableIncoming(phi)) {
                if (incoming == NoValue) {
                    incoming = program.Undef(phi.type, phi.uniform);
                }
            }
        }
    }
}

void Emitter::Run() {
    dom_children.assign(cfg.blocks.size(), {});
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        if (!cfg.IsReachable(b) || b == cfg.entry) {
            continue;
        }
        const u32 parent = dominators.idom[b];
        if (parent < dom_children.size() && parent != b) {
            dom_children[parent].push_back(b);
        }
    }
    if (cfg.entry < cfg.blocks.size()) {
        RenameBlock(cfg.entry);
    }
    FinishPhis();
}

u32 Emitter::Emit(Op op, Type type, bool uniform, ArgList args, u32 imm, u32 flags, u32 pc) {
    if (block == nullptr) {
        return NoValue;
    }
    return program.AddInst(*block, op, type, uniform, args, imm, flags, pc);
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
    if (block == nullptr) {
        return value;
    }
    return BitcastInBlock(program, *block, value, want);
}

u32 Emitter::ExtendValue(u32 value, Type want, bool sign) {
    if (block == nullptr) {
        return value;
    }
    return ExtendInBlock(program, *block, value, want, sign);
}

u32 Emitter::EnsureType(u32 value, Type want) {
    if (block == nullptr) {
        return value;
    }
    return EnsureInBlock(program, *block, value, want);
}

} // namespace GcnV2::Ir
