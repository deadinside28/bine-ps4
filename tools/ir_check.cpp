// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bb-probe --ir-check replacement: scan a game's shader files, decode every unique program,
// build the step-2 CFG/structured tree, build the step-3 SSA IR, and report ALU coverage and the
// unsupported opcode list. No GPU, no game run.
#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "render/shader_scan.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/plan/plan.h"

extern bool g_bb_assert_throws;

namespace {

using namespace GcnV2;

struct Stats {
    u64 programs = 0;
    u64 instructions = 0;
    u64 blocks = 0;
    u64 values = 0;
    u64 phis = 0;
    u64 ir_insts = 0;
    u64 alu = 0;
    u64 alu_translated = 0;
    u64 alu_unsupported = 0;
    u64 memory = 0;
    u64 control = 0;
    u64 other = 0;
    u64 decode_failures = 0;
    u64 cfg_failures = 0;
    u64 dom_failures = 0;
    u64 build_failures = 0;
    u64 order_fallback = 0;
    u64 memory_decoded = 0;
    u64 opaque_memory = 0;      ///< Op::Opaque nodes that name a memory instruction
    u64 memory_unsupported = 0; ///< memory the translator explicitly refuses
    u64 missing_memory = 0;     ///< decoded memory instructions without a typed node
    u64 typed_memory_nodes = 0;
    Plan::Stats plan;
    std::map<std::string, u64> unsupported;
};

Stats game;
Stats total;
std::mutex visit_mutex;

void Add(Stats& to, const Stats& from) {
    to.programs += from.programs;
    to.instructions += from.instructions;
    to.blocks += from.blocks;
    to.values += from.values;
    to.phis += from.phis;
    to.ir_insts += from.ir_insts;
    to.alu += from.alu;
    to.alu_translated += from.alu_translated;
    to.alu_unsupported += from.alu_unsupported;
    to.memory += from.memory;
    to.control += from.control;
    to.other += from.other;
    to.decode_failures += from.decode_failures;
    to.cfg_failures += from.cfg_failures;
    to.dom_failures += from.dom_failures;
    to.build_failures += from.build_failures;
    to.order_fallback += from.order_fallback;
    to.memory_decoded += from.memory_decoded;
    to.opaque_memory += from.opaque_memory;
    to.memory_unsupported += from.memory_unsupported;
    to.missing_memory += from.missing_memory;
    to.typed_memory_nodes += from.typed_memory_nodes;
    Plan::Merge(to.plan, from.plan);
    for (const auto& [name, count] : from.unsupported) {
        to.unsupported[name] += count;
    }
}

/// The same routing rule as EmitMemory: a category or an encoding (the PS4 B96/B128 DS forms
/// keep an Undefined category and are routed by encoding).
bool IsMemoryInstruction(const Inst& inst) {
    switch (inst.format.inst_category) {
    case InstCategory::ScalarMemory:
    case InstCategory::VectorMemory:
    case InstCategory::DataShare:
    case InstCategory::VectorInterpolation:
    case InstCategory::Export:
        return true;
    default:
        break;
    }
    // Mirror TranslateInstruction: the encoding fallback exists only for the Undefined
    // category. FlowControl keeps its own handling (DS_GWS_BARRIER is DS-encoded but sync).
    if (inst.format.inst_category != InstCategory::Undefined) {
        return false;
    }
    switch (inst.encoding) {
    case Encoding::SMRD:
    case Encoding::MUBUF:
    case Encoding::MTBUF:
    case Encoding::MIMG:
    case Encoding::DS:
    case Encoding::EXP:
    case Encoding::VINTRP:
        return true;
    default:
        return false;
    }
}

void Fail(Stats& local, const BbShaderScan::Program& program, const char* what,
          std::string_view detail) {
    std::fprintf(stderr, "ir-check: %s failure hash %llx stage %s: %s\n", what,
                 (unsigned long long)program.hash, BbShaderScan::StageName(program.type),
                 std::string(detail).c_str());
    if (std::string_view{what} == "decode") {
        ++local.decode_failures;
    } else if (std::string_view{what} == "cfg") {
        ++local.cfg_failures;
    } else if (std::string_view{what} == "dominator") {
        ++local.dom_failures;
    } else {
        ++local.build_failures;
    }
}

void Visit(void*, const BbShaderScan::Program& program, std::span<const u8> code) {
    Stats local;
    ++local.programs;
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(code, insts, &decode_error)) {
        Fail(local, program, "decode",
             decode_error.message + " at " + std::to_string(decode_error.offset));
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    local.instructions += insts.size();
    std::set<std::string_view> memory_names;
    for (const Inst& inst : insts) {
        if (IsMemoryInstruction(inst)) {
            memory_names.insert(inst.name);
        }
    }

    const auto flow_insts = BuildGcnFlowInsts(insts);
    Cfg::Program cfg;
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(flow_insts, cfg, &cfg_error)) {
        Fail(local, program, "cfg", cfg_error.message + " at " + std::to_string(cfg_error.pc));
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    Cfg::AnalyzeExec(flow_insts, cfg);
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        const Cfg::Block& block = cfg.blocks[b];
        if (!cfg.IsReachable(b)) {
            continue; // translation only visits reachable blocks
        }
        for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
            if (IsMemoryInstruction(insts[i])) {
                ++local.memory_decoded;
            }
        }
    }
    Cfg::Dominators dominators;
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(cfg, dominators, &dom_error)) {
        Fail(local, program, "dominator", dom_error.message);
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(cfg, dominators, loops, &loop_error)) {
        Fail(local, program, "dominator", loop_error.message);
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    Cfg::Tree tree;
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(cfg, dominators, loops, tree, &structure_error)) {
        Fail(local, program, "build", structure_error.message);
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    Ir::Program ir;
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, cfg, dominators, tree, ir, &ir_error)) {
        Fail(local, program, "build", ir_error.message);
        std::lock_guard lock{visit_mutex};
        Add(game, local);
        return;
    }
    local.values += ir.values.size();
    local.blocks += ir.blocks.size();
    for (const Ir::Block& block : ir.blocks) {
        local.phis += block.phis.size();
        local.ir_insts += block.insts.size();
    }
    local.alu += ir.alu_translated + ir.alu_unsupported;
    local.alu_translated += ir.alu_translated;
    local.alu_unsupported += ir.alu_unsupported;
    local.memory += ir.memory_nodes;
    local.control += ir.control_ignored;
    local.other += ir.other_nodes;
    if (ir.order_fallback) {
        ++local.order_fallback;
    }
    // Direct check for a memory instruction that fell back to Op::Opaque. Its name is the
    // machine mnemonic stored in opaque_names, so it can be matched against the decoded list.
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op != Ir::Op::Opaque || inst.imm >= ir.opaque_names.size()) {
                continue;
            }
            if (memory_names.contains(std::string_view{ir.opaque_names[inst.imm]})) {
                ++local.opaque_memory;
            }
        }
    }
    local.memory_unsupported += ir.memory_unsupported;
    const Plan::Plan plan = Plan::BuildPlan(ir);
    Plan::Add(local.plan, plan);
    local.typed_memory_nodes += plan.memory_instructions;
    // Every reachable memory instruction must end up either as a typed node that the plan
    // counts, or as an explicit unsupported one. This catches a silent early return that the
    // Op::Opaque and memory_unsupported counters do not see.
    const u64 accounted = plan.memory_instructions + ir.memory_unsupported;
    if (accounted != local.memory_decoded) {
        local.missing_memory += accounted < local.memory_decoded
                                    ? local.memory_decoded - accounted
                                    : accounted - local.memory_decoded;
    }
    for (const std::string& name : ir.unsupported) {
        const auto space = name.find(' ');
        ++local.unsupported[name.substr(0, space)];
    }

    std::lock_guard lock{visit_mutex};
    Add(game, local);
}

void PrintStats(const char* label, const Stats& s) {
    const double support = s.alu == 0 ? 100.0 : 100.0 * double(s.alu_translated) / double(s.alu);
    std::printf(
        "ir-check %s: programs %llu, instructions %llu, IR blocks %llu, values %llu, phis %llu, "
        "IR nodes %llu\n",
        label, (unsigned long long)s.programs, (unsigned long long)s.instructions,
        (unsigned long long)s.blocks, (unsigned long long)s.values, (unsigned long long)s.phis,
        (unsigned long long)s.ir_insts);
    std::printf(
        "  ALU %llu: translated %llu (%.2f%%), unsupported %llu; memory/export/interp nodes %llu, "
        "control ignored %llu, other %llu\n",
        (unsigned long long)s.alu, (unsigned long long)s.alu_translated, support,
        (unsigned long long)s.alu_unsupported, (unsigned long long)s.memory,
        (unsigned long long)s.control, (unsigned long long)s.other);
    std::printf(
        "  failures: decode %llu, cfg %llu, dominators %llu, IR %llu; tree order fallback %llu; "
        "memory instructions %llu: typed %llu, untyped %llu, unsupported %llu, unrouted %llu\n",
        (unsigned long long)s.decode_failures, (unsigned long long)s.cfg_failures,
        (unsigned long long)s.dom_failures, (unsigned long long)s.build_failures,
        (unsigned long long)s.order_fallback, (unsigned long long)s.memory_decoded,
        (unsigned long long)s.typed_memory_nodes, (unsigned long long)s.opaque_memory,
        (unsigned long long)s.memory_unsupported, (unsigned long long)s.missing_memory);
    Plan::Print(label, s.plan);
    std::vector<std::pair<u64, std::string>> unsupported;
    unsupported.reserve(s.unsupported.size());
    for (const auto& [name, count] : s.unsupported) {
        unsupported.emplace_back(count, name);
    }
    std::sort(unsupported.begin(), unsupported.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (!unsupported.empty()) {
        std::printf("  unsupported ALU opcodes (%zu):\n", unsupported.size());
        for (const auto& [count, name] : unsupported) {
            std::printf("    %8llu %s\n", (unsigned long long)count, name.c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s GAME_DIR...\n", argv[0]);
        return 2;
    }
    g_bb_assert_throws = true;
    for (int i = 1; i < argc; ++i) {
        game = Stats{};
        if (BbShaderScan::ScanGame(argv[i], nullptr, Visit, nullptr) != 0) {
            std::fprintf(stderr, "ir-check: scan of %s failed\n", argv[i]);
            return 1;
        }
        PrintStats(argv[i], game);
        Add(total, game);
    }
    PrintStats("total", total);
    const bool failed = total.decode_failures != 0 || total.cfg_failures != 0 ||
                        total.dom_failures != 0 || total.build_failures != 0 ||
                        total.opaque_memory != 0 || total.memory_unsupported != 0 ||
                        total.missing_memory != 0;
    if (failed) {
        std::fprintf(stderr,
                     "ir-check: failures or memory not lowered to a typed node, see the counts "
                     "above\n");
    }
    return failed ? 1 : 0;
}
