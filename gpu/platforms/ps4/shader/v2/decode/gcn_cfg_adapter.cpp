// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/decode/gcn_cfg_adapter.h"

#include <algorithm>
#include <string_view>

#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/defs.h"

namespace GcnV2 {

namespace {

bool Is(const Inst& inst, std::string_view name) {
    return (inst.name ? std::string_view{inst.name} : std::string_view{}) == name;
}

bool IsDecodedDst(const InstOperand& dst) {
    return dst.field != OperandField::Undefined && dst.type != ScalarType::Undefined;
}

bool Is64BitType(ScalarType type) {
    return type == ScalarType::Uint64 || type == ScalarType::Sint64 ||
           type == ScalarType::Float64;
}

bool IsCmpx(const Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    return name.starts_with("V_CMPX") || name.starts_with("V_CMPSX");
}

bool IsSaveExec(const Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    return name.find("SAVEEXEC_B64") != std::string_view::npos;
}

bool IsAllOnes(const InstOperand& operand) {
    if (operand.field == OperandField::SignedConstIntNeg && operand.code == 193) {
        return true;
    }
    return operand.field == OperandField::LiteralConst && operand.code == 0xFFFFFFFFu;
}

bool IsForbiddenCrossLane(const Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    if (name.find("READLANE") != std::string_view::npos ||
        name.find("READFIRSTLANE") != std::string_view::npos ||
        name.find("WRITELANE") != std::string_view::npos ||
        name.find("SWIZZLE") != std::string_view::npos ||
        name.find("PERMUTE") != std::string_view::npos ||
        name.starts_with("V_MBCNT") || name.starts_with("DS_APPEND") ||
        name.starts_with("DS_CONSUME") || name.starts_with("S_BARRIER") ||
        name.starts_with("S_SENDMSG")) {
        return true;
    }
    // VOP2/VOP3B integer add/sub with carry-out lower VCC carry via Op::Ballot.
    if (name.starts_with("V_ADD_I32") || name.starts_with("V_SUB_I32") ||
        name.starts_with("V_SUBREV_I32") || name.starts_with("V_ADDC_U32") ||
        name.starts_with("V_SUBB_U32") || name.starts_with("V_SUBBREV_U32")) {
        return true;
    }
    return false;
}

bool IsImplicitLodSample(const Inst& inst) {
    const std::string_view name = inst.name ? inst.name : "";
    if (name.starts_with("IMAGE_GET_LOD")) {
        return true;
    }
    if (!name.starts_with("IMAGE_SAMPLE") && !name.starts_with("IMAGE_GATHER")) {
        return false;
    }
    for (size_t at = 0; at < name.size();) {
        const size_t end = std::min(name.find('_', at), name.size());
        const std::string_view token = name.substr(at, end - at);
        if (token == "L" || token == "LZ" || token == "D") {
            return false;
        }
        at = end + 1;
    }
    return true;
}

bool IsMemoryOrResourceOp(const Inst& inst) {
    return inst.encoding == Encoding::SMRD || inst.encoding == Encoding::MUBUF ||
           inst.encoding == Encoding::MTBUF || inst.encoding == Encoding::MIMG ||
           inst.encoding == Encoding::DS;
}

bool WritesNonVgpr(const Inst& inst) {
    if (inst.encoding == Encoding::SMRD || inst.encoding == Encoding::SOP1 ||
        inst.encoding == Encoding::SOP2 || inst.encoding == Encoding::SOPC ||
        inst.encoding == Encoding::SOPK || inst.encoding == Encoding::SOPP) {
        return true;
    }
    for (const InstOperand& dst : inst.dst) {
        if (IsDecodedDst(dst) && dst.field != OperandField::VectorGPR) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] s64 BranchTarget(const Inst& inst, u32 pc) {
    return s64(pc) + s64(inst.control.sopp.simm) * 4 + 4;
}

/// The target of s_setpc_b64 in the s_getpc_b64 / s_add_u32|s_sub_u32 / s_setpc_b64 pattern the
/// PS4 compiler emits for position-independent jumps. NoBlock when the pattern does not match.
u32 SetPcTarget(std::span<const Inst> insts, std::span<const u32> pc_of, u32 index) {
    if (index < 3) {
        return Cfg::NoBlock;
    }
    const Inst& getpc = insts[index - 3];
    const Inst& arith = insts[index - 2];
    const Inst& setpc = insts[index];
    if (!Is(getpc, "S_GETPC_B64") || !Is(setpc, "S_SETPC_B64") ||
        (!Is(arith, "S_ADD_U32") && !Is(arith, "S_SUB_U32"))) {
        return Cfg::NoBlock;
    }
    if (getpc.dst_count == 0 || arith.dst_count == 0 || setpc.src_count == 0 ||
        arith.src_count < 2) {
        return Cfg::NoBlock;
    }
    if (getpc.dst[0].field != OperandField::ScalarGPR ||
        arith.dst[0].field != OperandField::ScalarGPR ||
        setpc.src[0].field != OperandField::ScalarGPR ||
        arith.src[0].field != OperandField::ScalarGPR ||
        getpc.dst[0].code != setpc.src[0].code || arith.dst[0].code != setpc.src[0].code ||
        arith.src[0].code != getpc.dst[0].code ||
        arith.src[1].field != OperandField::LiteralConst) {
        return Cfg::NoBlock;
    }
    // The literal is a signed 32-bit offset; s64(u32) would turn -16 into 4294967280.
    const s64 literal = s64(s32(arith.src[1].code));
    const s64 offset = Is(arith, "S_ADD_U32") ? literal : -literal;
    const s64 base = s64(pc_of[index - 3]) + s64(getpc.length);
    return u32((base + offset) & ~s64(3));
}

Cfg::FlowOperand TranslateOperand(const InstOperand& op) {
    Cfg::FlowOperand out;
    if (IsAllOnes(op)) {
        out.kind = Cfg::FlowOpKind::AllOnes;
        return out;
    }
    switch (op.field) {
    case OperandField::Undefined:
        out.kind = Cfg::FlowOpKind::None;
        break;
    case OperandField::ScalarGPR:
        out.kind = Cfg::FlowOpKind::UniformReg;
        out.reg = u16(op.code);
        out.is_pair = Is64BitType(op.type);
        break;
    case OperandField::VectorGPR:
        out.kind = Cfg::FlowOpKind::VectorReg;
        out.reg = u16(op.code);
        out.is_pair = Is64BitType(op.type);
        break;
    case OperandField::ExecLo:
    case OperandField::ExecHi:
        out.kind = Cfg::FlowOpKind::Exec;
        break;
    case OperandField::VccLo:
    case OperandField::VccHi:
        out.kind = Cfg::FlowOpKind::Carry;
        break;
    case OperandField::Scc:
        out.kind = Cfg::FlowOpKind::Cond;
        break;
    case OperandField::M0:
        out.kind = Cfg::FlowOpKind::Aux;
        break;
    default:
        out.kind = Cfg::FlowOpKind::Other;
        break;
    }
    return out;
}

void AddOperandUse(const Inst& inst, const InstOperand& op, Cfg::ScalarRegMask& uses) {
    switch (op.field) {
    case OperandField::ScalarGPR: {
        if (IsMemoryOrResourceOp(inst)) {
            // Resource descriptors (T#/V#/S#) span up to 8 SGPRs; mark conservatively.
            const u32 end = std::min(op.code + 8u, u32(Ir::GcnReg::SgprCount));
            for (u32 r = op.code; r < end; ++r) {
                uses.Set(r);
            }
        } else if (op.code < Ir::GcnReg::SgprCount) {
            uses.Set(op.code);
            if (Is64BitType(op.type) && op.code + 1 < Ir::GcnReg::SgprCount) {
                uses.Set(op.code + 1);
            }
        }
        break;
    }
    case OperandField::VccLo:
    case OperandField::VccHi:
        uses.Set(Cfg::ScalarRegMask::kCarryBit);
        break;
    case OperandField::Scc:
        uses.Set(Cfg::ScalarRegMask::kCondBit);
        break;
    case OperandField::M0:
        uses.Set(Cfg::ScalarRegMask::kAuxBit);
        break;
    default:
        break;
    }
}

void AddOperandDef(const Inst& inst, const InstOperand& dst, Cfg::ScalarRegMask& defs) {
    switch (dst.field) {
    case OperandField::ScalarGPR: {
        if (Ir::MemoryHasDestination(inst)) {
            const u32 words = Ir::MemoryWordCount(inst);
            const u32 end = std::min(dst.code + words, u32(Ir::GcnReg::SgprCount));
            for (u32 r = dst.code; r < end; ++r) {
                defs.Set(r);
            }
        } else if (dst.code < Ir::GcnReg::SgprCount) {
            defs.Set(dst.code);
            if (Is64BitType(dst.type) && dst.code + 1 < Ir::GcnReg::SgprCount) {
                defs.Set(dst.code + 1);
            }
        }
        break;
    }
    case OperandField::VccLo:
    case OperandField::VccHi:
        defs.Set(Cfg::ScalarRegMask::kCarryBit);
        break;
    case OperandField::Scc:
        defs.Set(Cfg::ScalarRegMask::kCondBit);
        break;
    case OperandField::M0:
        defs.Set(Cfg::ScalarRegMask::kAuxBit);
        break;
    default:
        break;
    }
}

} // namespace

std::vector<Cfg::FlowInst> BuildGcnFlowInsts(std::span<const Inst> insts) {
    std::vector<Cfg::FlowInst> out;
    out.resize(insts.size());

    std::vector<u32> pc_of(insts.size() + 1, 0);
    u32 pc = 0;
    for (u32 i = 0; i < insts.size(); ++i) {
        pc_of[i] = pc;
        const Inst& inst = insts[i];
        Cfg::FlowInst& f = out[i];
        f.length = inst.length;

        const std::string_view name = inst.name ? inst.name : "";
        if (name == "S_BRANCH") {
            f.kind = Cfg::FlowKind::Branch;
            f.branch_cond = Cfg::BranchCond::None;
            f.branch_target = u32(BranchTarget(inst, pc));
        } else if (name == "S_CBRANCH_SCC0" || name == "S_CBRANCH_SCC1" ||
                   name == "S_CBRANCH_VCCZ" || name == "S_CBRANCH_VCCNZ" ||
                   name == "S_CBRANCH_EXECZ" || name == "S_CBRANCH_EXECNZ") {
            f.kind = Cfg::FlowKind::CondBranch;
            f.branch_cond = name == "S_CBRANCH_SCC0"    ? Cfg::BranchCond::CondZero
                            : name == "S_CBRANCH_SCC1"  ? Cfg::BranchCond::CondNonZero
                            : name == "S_CBRANCH_VCCZ"  ? Cfg::BranchCond::CarryZero
                            : name == "S_CBRANCH_VCCNZ" ? Cfg::BranchCond::CarryNonZero
                            : name == "S_CBRANCH_EXECZ" ? Cfg::BranchCond::ExecZero
                                                        : Cfg::BranchCond::ExecNonZero;
            f.branch_target = u32(BranchTarget(inst, pc));
        } else if (name == "S_SETPC_B64") {
            f.kind = Cfg::FlowKind::IndirectJump;
            f.branch_cond = Cfg::BranchCond::Indirect;
            f.branch_target = SetPcTarget(insts, pc_of, i);
        } else if (name == "S_SWAPPC_B64") {
            f.kind = Cfg::FlowKind::IndirectCall;
            f.branch_cond = Cfg::BranchCond::Indirect;
        } else if (name == "S_GETPC_B64") {
            f.kind = Cfg::FlowKind::GetPc;
        } else if (name == "S_ENDPGM") {
            f.kind = Cfg::FlowKind::EndProgram;
            f.branch_cond = Cfg::BranchCond::End;
        } else if (name == "S_CBRANCH_I_FORK" || name == "S_CBRANCH_G_FORK" ||
                   name == "S_CBRANCH_JOIN") {
            f.kind = Cfg::FlowKind::UnsupportedFork;
        }

        const bool writes_exec_dst0 =
            inst.dst_count != 0 && inst.dst[0].field == OperandField::ExecLo;
        bool writes_exec_any_decoded = false;
        for (const InstOperand& dst : inst.dst) {
            if (IsDecodedDst(dst) &&
                (dst.field == OperandField::ExecLo || dst.field == OperandField::ExecHi)) {
                writes_exec_any_decoded = true;
                break;
            }
        }
        if (IsCmpx(inst)) {
            f.exec_op = Cfg::ExecOpKind::CompareWrite;
        } else if (name == "S_AND_SAVEEXEC_B64") {
            f.exec_op = Cfg::ExecOpKind::SaveAndMask;
        } else if (IsSaveExec(inst)) {
            f.exec_op = Cfg::ExecOpKind::SaveOther;
        } else if (writes_exec_dst0 && name == "S_MOV_B64") {
            f.exec_op = Cfg::ExecOpKind::MovRestore;
        } else if (writes_exec_dst0 && name == "S_OR_B64") {
            f.exec_op = Cfg::ExecOpKind::OrRestore;
        } else if (writes_exec_dst0 && name == "S_XOR_B64") {
            f.exec_op = Cfg::ExecOpKind::XorFlip;
        } else if (writes_exec_dst0 && name == "S_AND_B64") {
            f.exec_op = Cfg::ExecOpKind::AndMask;
        } else if (writes_exec_dst0 && name == "S_ANDN2_B64") {
            f.exec_op = Cfg::ExecOpKind::AndNotMask;
        } else if (writes_exec_dst0 || writes_exec_any_decoded) {
            f.exec_op = Cfg::ExecOpKind::OtherWrite;
        }

        if (inst.dst_count != 0) {
            f.dst = TranslateOperand(inst.dst[0]);
        }
        f.is_uniform_mov =
            (name == "S_MOV_B64") && f.dst.kind == Cfg::FlowOpKind::UniformReg;

        const u32 nsrc = std::min<u32>(inst.src_count, u32(f.srcs.size()));
        f.src_count = u8(nsrc);
        for (u32 s = 0; s < nsrc; ++s) {
            f.srcs[s] = TranslateOperand(inst.src[s]);
            AddOperandUse(inst, inst.src[s], f.scalar_uses);
            if (inst.src[s].field == OperandField::ExecLo ||
                inst.src[s].field == OperandField::ExecHi) {
                f.reads_raw_exec = true;
            }
            if (inst.src[s].field == OperandField::VectorGPR) {
                f.vec_srcs[s] = u16(inst.src[s].code);
            }
        }
        for (size_t d = 0; d < inst.dst.size(); ++d) {
            if (IsDecodedDst(inst.dst[d])) {
                AddOperandDef(inst, inst.dst[d], f.scalar_defs);
                if (inst.dst[d].field == OperandField::VectorGPR) {
                    f.vec_dsts[d] = u16(inst.dst[d].code);
                }
            }
        }

        if (name == "S_CBRANCH_SCC0" || name == "S_CBRANCH_SCC1" ||
            name.starts_with("S_ADDC_") || name.starts_with("S_SUBB_") ||
            name.starts_with("S_CSELECT_")) {
            f.scalar_uses.Set(Cfg::ScalarRegMask::kCondBit);
        }
        if (name == "S_CBRANCH_VCCZ" || name == "S_CBRANCH_VCCNZ" ||
            name.starts_with("V_ADDC_") || name.starts_with("V_SUBB_") ||
            name.starts_with("V_SUBBREV_") || name.starts_with("V_CNDMASK_")) {
            f.scalar_uses.Set(Cfg::ScalarRegMask::kCarryBit);
        }
        if (inst.encoding == Encoding::DS) {
            f.scalar_uses.Set(Cfg::ScalarRegMask::kAuxBit);
        }
        if (Ir::WritesScc(inst) || IsSaveExec(inst)) {
            f.scalar_defs.Set(Cfg::ScalarRegMask::kCondBit);
        }

        f.is_nop_or_wait = name.starts_with("S_NOP") || name.starts_with("S_WAITCNT");
        f.is_forbidden_cross_lane = IsForbiddenCrossLane(inst);
        f.is_wqm = name.starts_with("S_WQM");
        f.is_implicit_lod_sample = IsImplicitLodSample(inst);
        f.writes_non_vector = WritesNonVgpr(inst);
        f.is_export = inst.encoding == Encoding::EXP;
        f.is_fragment_export = f.is_export && inst.control.exp.target <= 9;
        f.is_null_export = f.is_export && inst.control.exp.en == 0;
        f.is_memory_or_resource = IsMemoryOrResourceOp(inst);
        f.reads_active_mask_count =
            name.starts_with("S_BCNT1") || name.starts_with("S_FF1");

        pc += inst.length;
    }
    return out;
}

} // namespace GcnV2