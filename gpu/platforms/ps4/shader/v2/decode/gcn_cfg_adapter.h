// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: converts decoded GCN instructions into neutral BineCfgFlowInst records.
#pragma once

#include <span>
#include <vector>

#include "bine/shader_frontend_abi.h"
#include "shader/v2/decode/isa.h"

namespace GcnV2 {

[[nodiscard]] std::vector<BineCfgFlowInst> BuildGcnFlowInsts(std::span<const Inst> insts);

} // namespace GcnV2
