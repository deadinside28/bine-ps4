// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 4: appending typed memory nodes and defining their result words.
#include <utility>

#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/emitter.h"

namespace GcnV2::Ir {

u32 Emitter::AddMemory(const GcnV2::Inst& inst, MemInfo info, ArgList args, Type type,
                       bool uniform) {
    const u32 payload = program.AddMem(info, inst.name);
    return program.AddInst(block_index, MemOpcode(info.kind), type, uniform, args, payload,
                           0, current_pc);
}

void Emitter::AddMemoryVoid(const GcnV2::Inst& inst, MemInfo info, ArgList args) {
    const u32 payload = program.AddMem(info, inst.name);
    program.AddVoid(block_index, MemOpcode(info.kind), args, payload, 0, current_pc);
}

void Emitter::DefineMemoryWords(const GcnV2::Inst& inst, const GcnV2::InstOperand& dst,
                                MemInfo info, ArgList args, u32 words) {
    if (words == 0) {
        // A legal zero-result access (e.g. MIMG with dmask 0) still has to appear as a typed
        // node, otherwise ir-check's decoded/typed accounting reports it as unrouted.
        AddMemoryVoid(inst, info, args);
        return;
    }
    const bool uniform_kind = info.kind == MemKind::ScalarLoad || info.kind == MemKind::Clock;
    if (dst.field != GcnV2::OperandField::ScalarGPR &&
        dst.field != GcnV2::OperandField::VectorGPR) {
        MemInfo scalar = info;
        scalar.word = 0;
        scalar.words = u8(words);
        const u32 value = AddMemory(inst, scalar, args, Type::B32, uniform_kind);
        WriteDstOperand(dst, value);
        return;
    }
    const bool scalar = dst.field == GcnV2::OperandField::ScalarGPR;
    const u32 first = program.MemCount();
    for (u32 i = 0; i < words; ++i) {
        MemInfo word = info;
        word.word = u8(i);
        word.words = u8(words);
        word.group = first;
        // `offset` stays the instruction's base offset; the planner adds 4*word for the
        // consecutive results of scalar/buffer loads.
        const u32 value = AddMemory(inst, word, args, Type::B32, scalar ? true : uniform_kind);
        const u32 var = scalar ? GcnReg::Sgpr(u16(dst.code + i))
                               : GcnReg::Vgpr(u16(dst.code + i));
        // EXEC masks a vector load's writeback like an ALU result: a lane outside the mask
        // keeps the register's previous value (a light colour loaded in a branch must not
        // reach the lanes that skipped it and kept the zero written before the branch).
        // With BB_V2_DEFER_LANE_SELECT the stretch's end restores them, as for an ALU write.
        const bool masked = !scalar && block_divergent;
        if (masked && DeferLaneSelect(var, ValueOfVar(var))) {
            DefineVar(var, value);
            continue;
        }
        DefineVar(var, masked ? Emit(Op::LaneSelect, Type::B32, false,
                                     {Exec(), value, ValueOfVar(var)})
                              : value);
    }
}

} // namespace GcnV2::Ir
