// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Diagnostic: structure a dumped GCN program (BB_SHADER_V2_SPIRV_DUMP's .gcn) without a GPU.
// usage: v2-cfg-dump <program.gcn> [--edges] [--tree]
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/ir/build.h"

namespace {

using namespace GcnV2;

void PrintTree(const Cfg::Node& node, int depth) {
    const char* names[] = {"Sequence", "Block", "If", "Loop", "Break", "Continue", "Exit",
                           "StateMachine"};
    std::printf("%*s%s", depth * 2, "", names[int(node.kind)]);
    if (node.kind == Cfg::NodeKind::Block) {
        std::printf(" %u", node.block);
    } else if (node.kind == Cfg::NodeKind::If) {
        std::printf(" block %u merge %u cond %u", node.block, node.merge, u32(node.cond));
    } else if (node.kind == Cfg::NodeKind::Loop) {
        std::printf(" header %u merge %u", node.header, node.merge);
    } else if (node.kind == Cfg::NodeKind::StateMachine) {
        std::printf(" %zu cases", node.cases.size());
    }
    std::printf("\n");
    for (const Cfg::Node& child : node.children) {
        PrintTree(child, depth + 1);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <program.gcn> [--edges] [--tree]\n", argv[0]);
        return 2;
    }
    bool edges = false, tree = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--edges") == 0) {
            edges = true;
        } else if (std::strcmp(argv[i], "--tree") == 0) {
            tree = true;
        }
    }
    std::ifstream file{argv[1], std::ios::binary};
    const std::vector<u8> bytes{std::istreambuf_iterator<char>(file), {}};
    if (bytes.empty() || bytes.size() % sizeof(u32) != 0) {
        std::fprintf(stderr, "%s: not a word-aligned GCN dump\n", argv[1]);
        return 1;
    }
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(bytes, insts, &decode_error)) {
        std::fprintf(stderr, "decode: offset %u: %s\n", decode_error.offset,
                     decode_error.message.c_str());
        return 1;
    }
    std::printf("instructions %zu\n", insts.size());
    const auto flow_insts = BuildGcnFlowInsts(insts);
    Cfg::Program cfg;
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(flow_insts, cfg, &cfg_error)) {
        std::fprintf(stderr, "cfg: pc %u: %s\n", cfg_error.pc, cfg_error.message.c_str());
        return 1;
    }
    Cfg::AnalyzeExec(flow_insts, cfg);
    Cfg::Dominators dominators;
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(cfg, dominators, &dom_error)) {
        std::fprintf(stderr, "dominators: %s\n", dom_error.message.c_str());
        return 1;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(cfg, dominators, loops, &loop_error)) {
        std::fprintf(stderr, "loops: %s\n", loop_error.message.c_str());
        return 1;
    }
    std::printf("blocks %zu entry %u exit %u irreducible_sccs %u back_edges %u\n",
                cfg.blocks.size(), cfg.entry, cfg.exit, loops.irreducible_sccs,
                loops.back_edges);
    for (u32 i = 0; i < loops.loops.size(); ++i) {
        const Cfg::Loop& loop = loops.loops[i];
        std::printf("loop %u header %u blocks %zu merge %u simple %u divergent %u exits:", i,
                    loop.header, loop.blocks.size(), loop.merge, u32(loop.simple),
                    u32(loop.divergent));
        for (const u32 b : loop.blocks) {
            for (const Cfg::Edge& edge : cfg.blocks[b].succ) {
                if (!loops.Contains(i, edge.target)) {
                    std::printf(" %u", edge.target);
                }
            }
        }
        std::printf("\n");
    }
    if (edges) {
        for (u32 b = 0; b < cfg.blocks.size(); ++b) {
            const Cfg::Block& block = cfg.blocks[b];
            std::printf("block %u pc %u..%u cond %u divergent %u idom %u pd %u succ", b,
                        block.begin_pc, block.end_pc, u32(block.cond), u32(block.divergent),
                        dominators.idom[b], dominators.pd[b]);
            for (const Cfg::Edge& edge : block.succ) {
                std::printf(" %u(%u%s)", edge.target, u32(edge.kind),
                            edge.divergent ? "d" : "");
            }
            std::printf("\n");
        }
    }
    Cfg::Tree structured;
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(cfg, dominators, loops, structured, &structure_error)) {
        std::fprintf(stderr, "structure: %s\n", structure_error.message.c_str());
        return 1;
    }
    std::printf("tree fallback %u reason '%s' ifs %u loops %u breaks %u continues %u "
                "state_machines %u\n",
                u32(structured.fallback), structured.fallback_reason.c_str(), structured.ifs,
                structured.loops, structured.breaks, structured.continues,
                structured.state_machines);
    if (tree) {
        PrintTree(structured.root, 0);
    }
    Ir::Program ir;
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, cfg, dominators, structured, ir, &ir_error)) {
        std::fprintf(stderr, "ir: %s\n", ir_error.message.c_str());
        return 1;
    }
    std::printf("ir blocks %zu order_fallback %u\n", ir.blocks.size(),
                u32(ir.order_fallback));
    return 0;
}
