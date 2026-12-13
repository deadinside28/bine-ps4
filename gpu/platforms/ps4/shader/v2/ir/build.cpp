// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/ir/build.h"

#include <utility>
#include <vector>

#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/defs.h"
#include "shader/v2/ir/emitter.h"

namespace GcnV2::Ir {

bool BuildIr(std::span<const GcnV2::Inst> insts, const Ps4Abi::CfgState& cfg,
             Ps4Abi::IrProgram& out, BuildError* error, bool has_exec_lifts,
             std::vector<u32>* cube_mem_nodes_out) {
    if (!out.Valid()) {
        out.Reset(&GcnAbiRegisterModel());
    }
    BineShaderIrStats delta{};
    delta.machine_instructions = insts.size();
    out.AddStats(delta);

    std::string prep_err;
    if (!out.PrepareBlocks(cfg, &prep_err)) {
        if (error != nullptr) {
            error->message = std::move(prep_err);
        }
        return false;
    }

    std::vector<std::vector<u32>> def_blocks;
    CollectDefinitionBlocks(insts, cfg, def_blocks, has_exec_lifts);
    out.InsertPhis(cfg, def_blocks);

    Emitter emitter{insts, cfg, out, has_exec_lifts};
    emitter.Run();
    if (cube_mem_nodes_out != nullptr) {
        *cube_mem_nodes_out = emitter.CubeMemNodes();
    }
    return true;
}

bool BuildFromInstructions(std::span<const GcnV2::Inst> insts, Ps4Abi::IrProgram& out,
                           BuildError* error) {
    const auto flow_insts = BuildGcnFlowInsts(insts);
    Ps4Abi::CfgState cfg;
    std::string err_msg;
    u32 err_pc = 0;
    if (!cfg.Build(flow_insts, &err_msg, &err_pc)) {
        if (error != nullptr) {
            error->pc = err_pc;
            error->message = "CFG: " + err_msg;
        }
        return false;
    }
    cfg.AnalyzeExec(flow_insts);
    if (!cfg.ComputeDominators(&err_msg)) {
        if (error != nullptr) {
            error->message = "dominators: " + err_msg;
        }
        return false;
    }
    if (!cfg.FindLoops(&err_msg)) {
        if (error != nullptr) {
            error->message = "loops: " + err_msg;
        }
        return false;
    }
    if (!cfg.Structure(&err_msg)) {
        if (error != nullptr) {
            error->message = "structure: " + err_msg;
        }
        return false;
    }
    return BuildIr(insts, cfg, out, error, false);
}

} // namespace GcnV2::Ir
