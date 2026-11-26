// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: converts decoded GCN instructions into neutral Cfg::FlowInst records.
#pragma once

#include <span>
#include <vector>

#include "shader/v2/cfg/flow_inst.h"
#include "shader/v2/decode/isa.h"

namespace GcnV2 {

[[nodiscard]] std::vector<Cfg::FlowInst> BuildGcnFlowInsts(std::span<const Inst> insts);

} // namespace GcnV2