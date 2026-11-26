// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <span>
#include <vector>

#include "shader/v2/decode/isa.h"
#include "shader/v2/ps4_core_proxy.h"

namespace GcnV2::Ir {

void CollectWrites(const GcnV2::Inst& inst, std::vector<u32>& out);
[[nodiscard]] u32 MemoryWordCount(const GcnV2::Inst& inst) noexcept;
[[nodiscard]] bool WritesScc(const GcnV2::Inst& inst);

void CollectDefinitionBlocks(std::span<const GcnV2::Inst> insts, const Ps4Abi::CfgState& cfg,
                             std::vector<std::vector<u32>>& def_blocks, bool has_exec_lifts);

[[nodiscard]] const GcnV2::InstOperand* CompareDestination(const GcnV2::Inst& inst) noexcept;
[[nodiscard]] bool MemoryHasDestination(const GcnV2::Inst& inst) noexcept;

} // namespace GcnV2::Ir
