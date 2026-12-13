// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <span>
#include <string>
#include <vector>

#include "shader/v2/decode/isa.h"
#include "shader/v2/ps4_core_proxy.h"

namespace GcnV2::Ir {

struct BuildError {
    u32 pc = 0;
    std::string message;
};

/// Builds SSA over the given CFG/dominance/structured tree (`Ps4Abi::CfgState`) into `out`.
[[nodiscard]] bool BuildIr(std::span<const GcnV2::Inst> insts, const Ps4Abi::CfgState& cfg,
                           Ps4Abi::IrProgram& out, BuildError* error = nullptr,
                           bool has_exec_lifts = false,
                           std::vector<u32>* cube_mem_nodes_out = nullptr);

/// Convenience pipeline for decoded GCN instructions.
[[nodiscard]] bool BuildFromInstructions(std::span<const GcnV2::Inst> insts,
                                         Ps4Abi::IrProgram& out, BuildError* error = nullptr);

} // namespace GcnV2::Ir
