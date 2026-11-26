// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Synthetic CFG shapes for the v2 translator: diamond, natural loops, break/continue, an
// irreducible SCC, an unreachable block and EXEC divergence. The full-game corpus is checked by
// the cfg-check tool.
#include <cstdio>
#include <string_view>
#include <vector>

#include "shader/core/shader_c_abi.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/cfg/verify.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/isa.h"

namespace {

using namespace GcnV2;
using namespace GcnV2::Cfg;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

Inst Make(const char* name, s32 simm = 0) {
    Inst inst;
    inst.name = name;
    inst.length = 4;
    inst.control.sopp.simm = simm;
    return inst;
}

Inst MakeSaveExec(u32 saved = 0) {
    Inst inst = Make("S_AND_SAVEEXEC_B64");
    inst.dst_count = 1;
    inst.dst[0].field = OperandField::ScalarGPR;
    inst.dst[0].code = saved;
    inst.src_count = 1;
    inst.src[0].field = OperandField::ScalarGPR;
    inst.src[0].code = 1;
    return inst;
}

Inst MakeMovExec(u32 source) {
    Inst inst = Make("S_MOV_B64");
    inst.dst_count = 1;
    inst.dst[0].field = OperandField::ExecLo;
    inst.dst[0].code = u32(OperandField::ExecLo);
    inst.src_count = 1;
    inst.src[0].field = OperandField::ScalarGPR;
    inst.src[0].code = source;
    return inst;
}

Inst MakeOrExec(u32 source) {
    Inst inst = Make("S_OR_B64");
    inst.dst_count = 1;
    inst.dst[0].field = OperandField::ExecLo;
    inst.dst[0].code = u32(OperandField::ExecLo);
    inst.src_count = 2;
    inst.src[0].field = OperandField::ExecLo;
    inst.src[0].code = u32(OperandField::ExecLo);
    inst.src[1].field = OperandField::ScalarGPR;
    inst.src[1].code = source;
    return inst;
}

Inst MakeScalar(const char* name, OperandField dst_field) {
    Inst inst = Make(name);
    inst.dst_count = 1;
    inst.dst[0].field = dst_field;
    inst.dst[0].code = 0;
    return inst;
}

struct Result {
    Program program;
    Dominators dominators;
    LoopInfo loops;
    Tree tree;
    Coverage coverage;
    ExecInfo exec;
};

bool Analyze(const std::vector<Inst>& insts, Result& result) {
    const auto flow_insts = CoreAbi::ToCfgFlowInsts(BuildGcnFlowInsts(insts));
    Cfg::BuildError build_error;
    if (!Build(flow_insts, result.program, &build_error)) {
        std::printf("FAIL: build at %u: %s\n", build_error.pc, build_error.message.c_str());
        ++failures;
        return false;
    }
    DomError dom_error;
    if (!ComputeDominators(result.program, result.dominators, &dom_error)) {
        std::printf("FAIL: dominators: %s\n", dom_error.message.c_str());
        ++failures;
        return false;
    }
    LoopError loop_error;
    if (!FindLoops(result.program, result.dominators, result.loops, &loop_error)) {
        std::printf("FAIL: loops: %s\n", loop_error.message.c_str());
        ++failures;
        return false;
    }
    AnalyzeExec(flow_insts, result.program, &result.exec);
    StructureError structure_error;
    if (!Structure(result.program, result.dominators, result.loops, result.tree,
                   &structure_error)) {
        std::printf("FAIL: structure: %s\n", structure_error.message.c_str());
        ++failures;
        return false;
    }
    std::string verify_error;
    if (!VerifyTree(result.program, result.tree, result.coverage, &verify_error)) {
        std::printf("FAIL: coverage: %s\n", verify_error.c_str());
        ++failures;
        return false;
    }
    return true;
}

void TestDiamond() {
    const std::vector<Inst> insts{
        Make("S_CBRANCH_SCC1", 1), // 0 -> 8, else 4
        Make("S_BRANCH", 1),       // 4 -> 12
        Make("S_NOP"),             // 8, falls to 12
        Make("S_ENDPGM"),          // 12
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 4, "diamond has four blocks");
    Expect(result.program.blocks[0].succ.size() == 2, "diamond branch has two edges");
    Expect(result.loops.loops.empty(), "diamond has no loops");
    Expect(!result.tree.fallback && result.tree.ifs == 1, "diamond becomes one if");
    Expect(result.coverage.covered == 4 && result.coverage.missing == 0 &&
               result.coverage.duplicates == 0,
           "diamond coverage is exact");
    Expect(result.coverage.max_depth >= 3, "diamond tree has depth");
}

void TestLoopWithBreak() {
    const std::vector<Inst> insts{
        Make("S_MOV_B64"),          // 0, header
        Make("S_CBRANCH_SCC1", 1),  // 4 -> 12 (exit), else 8
        Make("S_BRANCH", -3),       // 8 -> 0
        Make("S_ENDPGM"),           // 12
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 3, "the branch is the end of its block");
    Expect(result.loops.loops.size() == 1, "one natural loop");
    if (!result.loops.loops.empty()) {
        Expect(result.loops.loops[0].header == 0, "loop header is block 0");
        Expect(result.loops.loops[0].merge == 2, "loop merge is block 2");
        Expect(result.loops.loops[0].simple, "loop is single-entry/single-exit");
    }
    Expect(!result.tree.fallback && result.tree.loops == 1, "loop is structured");
    Expect(result.tree.breaks >= 1 && result.tree.continues >= 1, "break and continue exist");
    Expect(result.coverage.covered == 3, "loop coverage is exact");
}

void TestNestedLoops() {
    const std::vector<Inst> insts{
        Make("S_MOV_B64"),         // 0, outer header
        Make("S_CBRANCH_SCC0", 4), // 4 -> 24, else 8
        Make("S_MOV_B64"),         // 8, inner header
        Make("S_CBRANCH_SCC1", 1), // 12 -> 20, else 16
        Make("S_BRANCH", -3),      // 16 -> 8
        Make("S_BRANCH", -6),      // 20 -> 0
        Make("S_ENDPGM"),          // 24
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 5, "nested loops have five blocks");
    Expect(result.loops.loops.size() == 2, "two nested loops");
    Expect(!result.tree.fallback && result.tree.loops == 2, "nested loops are structured");
    Expect(result.coverage.covered == 5 && result.coverage.duplicates == 0,
           "nested loop coverage is exact");
}

void TestIrreducible() {
    const std::vector<Inst> insts{
        Make("S_CBRANCH_SCC0", 1), // 0 -> 8, else 4
        Make("S_BRANCH", 0),       // 4 -> 8
        Make("S_CBRANCH_SCC1", -2),// 8 -> 4, else 12
        Make("S_ENDPGM"),          // 12
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.loops.irreducible_sccs == 1, "one irreducible SCC");
    Expect(result.tree.irreducible && result.tree.fallback, "irreducible graph falls back");
    Expect(result.tree.state_machines == 1, "fallback is a state machine");
    Expect(result.coverage.covered == 4 && result.coverage.missing == 0,
           "irreducible coverage is exact");
}

void TestUnreachable() {
    const std::vector<Inst> insts{
        Make("S_BRANCH", 1), // 0 -> 8
        Make("S_NOP"),       // 4, unreachable
        Make("S_ENDPGM"),    // 8
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.unreachable_blocks == 1, "one unreachable block is marked");
    Expect(result.coverage.covered == 2 && result.coverage.missing == 0,
           "unreachable block is not required in the tree");
}

void TestExecDivergence() {
    const std::vector<Inst> insts{
        MakeSaveExec(),            // 0, narrows EXEC
        Make("S_CBRANCH_EXECZ", 1),// 4 -> 12, else 8
        MakeMovExec(0),            // 8, restores the saved mask
        Make("S_ENDPGM"),          // 12
    };
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 3, "saveexec and the branch share one block");
    Expect(result.program.counts.exec_save_mask == 1, "s_and_saveexec is counted");
    Expect(result.exec.saveexec == 1 && result.exec.restores == 1, "save and restore are seen");
    Expect(result.program.blocks[0].divergent && result.program.blocks[0].exec_write,
           "the saveexec block is divergent");
    Expect(result.program.blocks[2].divergent, "the join is still under the mask");
    Expect(result.program.blocks[0].succ.size() == 2 &&
               result.program.blocks[0].succ[0].divergent,
           "an EXEC branch marks its edges divergent");
    Expect(result.tree.ifs == 1 && result.tree.fallback == false, "the EXEC if is structured");
}

void TestSetPcPattern() {
    Inst getpc = MakeScalar("S_GETPC_B64", OperandField::ScalarGPR);
    Inst add = Make("S_ADD_U32");
    add.dst_count = 1;
    add.dst[0].field = OperandField::ScalarGPR;
    add.dst[0].code = 0;
    add.src_count = 2;
    add.src[0].field = OperandField::ScalarGPR;
    add.src[0].code = 0;
    add.src[1].field = OperandField::LiteralConst;
    add.src[1].code = 0xFFFFFFFCu; // -4: base 4, target 0
    Inst setpc = Make("S_SETPC_B64");
    setpc.src_count = 1;
    setpc.src[0].field = OperandField::ScalarGPR;
    setpc.src[0].code = 0;
    const std::vector<Inst> insts{getpc, add, Make("S_NOP"), setpc, Make("S_ENDPGM")};
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.counts.indirect_jump == 1, "setpc is counted");
    Expect(result.program.unreachable_blocks == 1, "the endpgm after setpc-0 is unreachable");
    Expect(result.loops.loops.size() == 1 && result.loops.loops[0].header == 0,
           "a negative setpc offset resolves to block 0");
    Expect(result.coverage.covered == 1, "setpc self-loop coverage is exact");
}

void TestUnresolvedSetPc() {
    const std::vector<Inst> insts{Make("S_SETPC_B64")};
    const auto flow_insts = CoreAbi::ToCfgFlowInsts(BuildGcnFlowInsts(insts));
    Cfg::Program program;
    Cfg::BuildError error;
    Expect(!Build(flow_insts, program, &error), "an unresolved setpc is a build error");
}

void TestConditionalToEnd() {
    const std::vector<Inst> insts{Make("S_CBRANCH_SCC0", 1), Make("S_ENDPGM")};
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 2, "the fallthrough after a conditional is live");
    Expect(result.program.blocks[0].succ.size() == 2, "both conditional edges exist");
    Expect(result.program.unreachable_blocks == 0, "the fallthrough is reachable");
    Expect(result.coverage.covered == 2, "conditional-to-end coverage is exact");
}

void TestOrRestore() {
    // Save and restore in the same block, which enters uniform: the restore clears. The s_or
    // keeps the saved register in src[1], which the src[0]-only code missed.
    const std::vector<Inst> insts{MakeSaveExec(0),
                                  MakeOrExec(0),
                                  Make("S_CBRANCH_SCC1", 0), // 8 -> 12, fall 12
                                  Make("S_ENDPGM")};         // 12
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 2, "save/restore and the end are two blocks");
    Expect(result.program.unreachable_blocks == 0, "the end is reachable");
    Expect(result.exec.restores == 1, "s_or_b64 exec, exec, saved is a restore");
    Expect(result.program.blocks[0].exec_restore, "the or block restores EXEC");
    Expect(!result.program.blocks[1].divergent, "after the restore the next block is uniform");
}

void TestNestedExec() {
    // Outer save at 0, inner save at 8, inner restore at 12. The outer mask is still active,
    // so the block after the inner restore must stay divergent.
    const std::vector<Inst> insts{MakeSaveExec(0),
                                  Make("S_CBRANCH_SCC1", 1), // 4 -> 12, fall 8
                                  MakeSaveExec(2),
                                  MakeOrExec(2),
                                  Make("S_BRANCH", 0), // 16 -> 20
                                  Make("S_ENDPGM")};
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks.size() == 4, "outer, inner save, inner restore, end");
    Expect(result.exec.restores == 1, "the inner s_or is a restore");
    Expect(result.program.blocks[2].exec_restore, "the inner restore is seen");
    Expect(result.program.blocks[3].divergent,
           "an inner restore does not clear the outer divergence");
}

void TestXorSaveExec() {
    // XOR_SAVEEXEC with -1 is not an identity form: it still leaves a non-full mask.
    Inst save = Make("S_XOR_SAVEEXEC_B64");
    save.dst_count = 1;
    save.dst[0].field = OperandField::ScalarGPR;
    save.dst[0].code = 0;
    save.src_count = 1;
    save.src[0].field = OperandField::SignedConstIntNeg;
    save.src[0].code = 193; // -1
    const std::vector<Inst> insts{save, Make("S_CBRANCH_SCC1", 0), Make("S_ENDPGM")};
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.blocks[0].divergent, "XOR_SAVEEXEC -1 narrows EXEC");
    Expect(result.program.blocks[1].divergent, "the block after XOR_SAVEEXEC is divergent");
}

void TestCmpsx() {
    const std::vector<Inst> insts{Make("V_CMPSX_F_F32"),
                                  Make("S_CBRANCH_SCC1", 0), // 4 -> 8, fall 8
                                  Make("S_ENDPGM")};
    Result result;
    if (!Analyze(insts, result)) {
        return;
    }
    Expect(result.program.counts.exec_compare_write == 1, "V_CMPSX is counted as a CMPX");
    Expect(result.program.blocks[0].exec_write, "V_CMPSX writes EXEC");
    Expect(result.exec.divergent_blocks == 2, "V_CMPSX makes the following block divergent");
}

} // namespace

int main() {
    TestDiamond();
    TestLoopWithBreak();
    TestNestedLoops();
    TestIrreducible();
    TestUnreachable();
    TestExecDivergence();
    TestSetPcPattern();
    TestUnresolvedSetPc();
    TestConditionalToEnd();
    TestOrRestore();
    TestNestedExec();
    TestXorSaveExec();
    TestCmpsx();
    if (failures != 0) {
        std::printf("gcn-cfg-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("gcn-cfg-test: PASS\n");
    return 0;
}
