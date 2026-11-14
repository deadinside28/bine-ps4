// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_gate.h"
#include "render/v2_ready.h"
#include "render/pipeline.h"
#include "shader/info.h"
#include <algorithm>
#include "common/hash.h"
#include "shader/v2/ir/program.h"

namespace Vulkan::V2Ready {
bool PipelineAllowed(const Pipeline& pipeline) {
    if (!pipeline.UsesReady()) return true;
    if (!Available()) return false;
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) continue;
        const auto& summary = pipeline.GetV2StageSummary(u32(stage->sw_stage));
        if (StageTouchesCe(u16(summary.pending_read_mask), stage->UserData(),
                            summary.pending_read_bytes)) return false;
    }
    return true;
}

u64 StageState(u64 state, u32 page_shift) {
    return HashCombine(HashCombine(state, 0x5245414459303031ull), u64(page_shift));
}

bool RootSpans(const GcnV2::Ir::Program& program, u16& mask,
               std::array<u32, 16>& bytes, std::string& reason) {
    using namespace GcnV2::Ir;
    const auto def = [&](u32 value) -> const Inst* {
        if (value == NoValue || value >= program.values.size()) return nullptr;
        const auto& info = program.Value(value);
        return info.kind == ValueKind::Inst && info.block != NoBlock
            ? &program.blocks[info.block].insts[info.index] : nullptr;
    };
    const auto strip = [&](u32 value) {
        for (u32 depth = 0; depth < 32; ++depth) {
            const auto* inst = def(value);
            if (!inst || (inst->op != Op::Copy && inst->op != Op::Bitcast) || inst->args.empty()) break;
            value = inst->args[0];
        }
        return value;
    };
    const auto sgpr = [&](u32 value) -> u32 {
        value = strip(value);
        if (value == NoValue || value >= program.values.size()) return ~0u;
        const auto& info = program.Value(value);
        if (info.kind != ValueKind::Entry || info.var == NoVar) return ~0u;
        const auto var = VariableOf(info.var);
        return var.kind == VarKind::Sgpr ? var.index : ~0u;
    };
    mask = 0;
    bytes.fill(0);
    for (const auto& block : program.blocks) for (const auto& inst : block.insts) {
        if (!IsMemoryOp(inst.op) || inst.imm >= program.mem.size()) continue;
        const auto& mem = program.mem[inst.imm];
        if (mem.kind != MemKind::ScalarLoad || mem.resource_arg != NoArg) continue;
        const auto reject = [&] { reason = "ready_srt_unbounded"; return false; };
        if (mem.address_arg == NoArg || mem.address_arg >= inst.args.size()) return reject();
        const auto* pointer = def(strip(inst.args[mem.address_arg]));
        if (!pointer || pointer->op != Op::Make64 || pointer->args.size() != 2) return reject();
        const u32 root = sgpr(pointer->args[0]);
        if (root >= 15 || sgpr(pointer->args[1]) != root + 1) return reject();
        u64 extent = u64(mem.offset) + u64(mem.words) * 4;
        if (mem.offset_arg != NoArg) {
            const auto* offset = def(strip(inst.args[mem.offset_arg]));
            if (!offset || offset->op != Op::Const) return reject();
            extent += offset->imm;
        }
        if (extent > 4096) return reject();
        mask |= u16(1u << root);
        bytes[root] = std::max(bytes[root], u32(extent));
    }
    return true;
}
}
