// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/decode/gcn_cfg_adapter.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/defs.h"

namespace GcnV2 {

namespace {

inline constexpr uint32_t kMaxUniformRegs = 252;
inline constexpr uint32_t kCarryBit = 252;
inline constexpr uint32_t kCondBit = 253;
inline constexpr uint32_t kAuxBit = 254;
inline constexpr uint32_t kNumMaskBits = 255;

void SetMaskBit(uint64_t (&words)[4], uint32_t bit) {
    if (bit < kNumMaskBits) {
        words[bit >> 6] |= uint64_t{1} << (bit & 63u);
    }
}

struct FlowOperandTmp {
    BineCfgFlowOpKind kind = BINE_CFG_OP_NONE;
    uint16_t reg = 0;
    bool is_pair = false;
};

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
        return BINE_SHADER_NO_BLOCK;
    }
    const Inst& getpc = insts[index - 3];
    const Inst& arith = insts[index - 2];
    const Inst& setpc = insts[index];
    if (!Is(getpc, "S_GETPC_B64") || !Is(setpc, "S_SETPC_B64") ||
        (!Is(arith, "S_ADD_U32") && !Is(arith, "S_SUB_U32"))) {
        return BINE_SHADER_NO_BLOCK;
    }
    if (getpc.dst_count == 0 || arith.dst_count == 0 || setpc.src_count == 0 ||
        arith.src_count < 2) {
        return BINE_SHADER_NO_BLOCK;
    }
    if (getpc.dst[0].field != OperandField::ScalarGPR ||
        arith.dst[0].field != OperandField::ScalarGPR ||
        setpc.src[0].field != OperandField::ScalarGPR ||
        arith.src[0].field != OperandField::ScalarGPR ||
        getpc.dst[0].code != setpc.src[0].code || arith.dst[0].code != setpc.src[0].code ||
        arith.src[0].code != getpc.dst[0].code ||
        arith.src[1].field != OperandField::LiteralConst) {
        return BINE_SHADER_NO_BLOCK;
    }
    // The literal is a signed 32-bit offset; s64(u32) would turn -16 into 4294967280.
    const s64 literal = s64(s32(arith.src[1].code));
    const s64 offset = Is(arith, "S_ADD_U32") ? literal : -literal;
    const s64 base = s64(pc_of[index - 3]) + s64(getpc.length);
    return u32((base + offset) & ~s64(3));
}

FlowOperandTmp TranslateOperand(const InstOperand& op) {
    FlowOperandTmp out;
    if (IsAllOnes(op)) {
        out.kind = BINE_CFG_OP_ALL_ONES;
        return out;
    }
    switch (op.field) {
    case OperandField::Undefined:
        out.kind = BINE_CFG_OP_NONE;
        break;
    case OperandField::ScalarGPR:
        out.kind = BINE_CFG_OP_UNIFORM_REG;
        out.reg = u16(op.code);
        out.is_pair = Is64BitType(op.type);
        break;
    case OperandField::VectorGPR:
        out.kind = BINE_CFG_OP_VECTOR_REG;
        out.reg = u16(op.code);
        out.is_pair = Is64BitType(op.type);
        break;
    case OperandField::ExecLo:
    case OperandField::ExecHi:
        out.kind = BINE_CFG_OP_EXEC;
        break;
    case OperandField::VccLo:
    case OperandField::VccHi:
        out.kind = BINE_CFG_OP_CARRY;
        break;
    case OperandField::Scc:
        out.kind = BINE_CFG_OP_COND;
        break;
    case OperandField::M0:
        out.kind = BINE_CFG_OP_AUX;
        break;
    default:
        out.kind = BINE_CFG_OP_OTHER;
        break;
    }
    return out;
}

void AddOperandUse(const Inst& inst, const InstOperand& op, uint64_t (&uses)[4]) {
    switch (op.field) {
    case OperandField::ScalarGPR: {
        if (IsMemoryOrResourceOp(inst)) {
            // Resource descriptors (T#/V#/S#) span up to 8 SGPRs; mark conservatively.
            const u32 end = std::min(op.code + 8u, u32(Ir::GcnReg::SgprCount));
            for (u32 r = op.code; r < end; ++r) {
                SetMaskBit(uses, r);
            }
        } else if (op.code < Ir::GcnReg::SgprCount) {
            SetMaskBit(uses, op.code);
            if (Is64BitType(op.type) && op.code + 1 < Ir::GcnReg::SgprCount) {
                SetMaskBit(uses, op.code + 1);
            }
        }
        break;
    }
    case OperandField::VccLo:
    case OperandField::VccHi:
        SetMaskBit(uses, kCarryBit);
        break;
    case OperandField::Scc:
        SetMaskBit(uses, kCondBit);
        break;
    case OperandField::M0:
        SetMaskBit(uses, kAuxBit);
        break;
    default:
        break;
    }
}

void AddOperandDef(const Inst& inst, const InstOperand& dst, uint64_t (&defs)[4]) {
    switch (dst.field) {
    case OperandField::ScalarGPR: {
        if (Ir::MemoryHasDestination(inst)) {
            const u32 words = Ir::MemoryWordCount(inst);
            const u32 end = std::min(dst.code + words, u32(Ir::GcnReg::SgprCount));
            for (u32 r = dst.code; r < end; ++r) {
                SetMaskBit(defs, r);
            }
        } else if (dst.code < Ir::GcnReg::SgprCount) {
            SetMaskBit(defs, dst.code);
            if (Is64BitType(dst.type) && dst.code + 1 < Ir::GcnReg::SgprCount) {
                SetMaskBit(defs, dst.code + 1);
            }
        }
        break;
    }
    case OperandField::VccLo:
    case OperandField::VccHi:
        SetMaskBit(defs, kCarryBit);
        break;
    case OperandField::Scc:
        SetMaskBit(defs, kCondBit);
        break;
    case OperandField::M0:
        SetMaskBit(defs, kAuxBit);
        break;
    default:
        break;
    }
}

} // namespace

std::vector<BineCfgFlowInst> BuildGcnFlowInsts(std::span<const Inst> insts) {
    std::vector<BineCfgFlowInst> out(insts.size());

    std::vector<u32> pc_of(insts.size() + 1, 0);
    u32 pc = 0;
    for (u32 i = 0; i < insts.size(); ++i) {
        pc_of[i] = pc;
        const Inst& inst = insts[i];
        BineCfgFlowInst& f = out[i];
        f.length = inst.length;
        f.branch_target = BINE_SHADER_NO_BLOCK;
        f.kind = BINE_CFG_FLOW_NORMAL;
        f.branch_cond = BINE_CFG_BRANCH_NONE;
        f.exec_op = BINE_CFG_EXEC_NONE;
        f.vec_dsts[0] = 0xFFFFu;
        f.vec_dsts[1] = 0xFFFFu;
        for (size_t k = 0; k < 4; ++k) f.vec_srcs[k] = 0xFFFFu;

        const std::string_view name = inst.name ? inst.name : "";
        if (name == "S_BRANCH") {
            f.kind = BINE_CFG_FLOW_BRANCH;
            f.branch_cond = BINE_CFG_BRANCH_NONE;
            f.branch_target = u32(BranchTarget(inst, pc));
        } else if (name == "S_CBRANCH_SCC0" || name == "S_CBRANCH_SCC1" ||
                   name == "S_CBRANCH_VCCZ" || name == "S_CBRANCH_VCCNZ" ||
                   name == "S_CBRANCH_EXECZ" || name == "S_CBRANCH_EXECNZ") {
            f.kind = BINE_CFG_FLOW_COND_BRANCH;
            f.branch_cond = uint8_t(name == "S_CBRANCH_SCC0"    ? BINE_CFG_BRANCH_COND_ZERO
                                    : name == "S_CBRANCH_SCC1"  ? BINE_CFG_BRANCH_COND_NONZERO
                                    : name == "S_CBRANCH_VCCZ"  ? BINE_CFG_BRANCH_CARRY_ZERO
                                    : name == "S_CBRANCH_VCCNZ" ? BINE_CFG_BRANCH_CARRY_NONZERO
                                    : name == "S_CBRANCH_EXECZ" ? BINE_CFG_BRANCH_EXEC_ZERO
                                                                : BINE_CFG_BRANCH_EXEC_NONZERO);
            f.branch_target = u32(BranchTarget(inst, pc));
        } else if (name == "S_SETPC_B64") {
            f.kind = BINE_CFG_FLOW_INDIRECT_JUMP;
            f.branch_cond = BINE_CFG_BRANCH_INDIRECT;
            f.branch_target = SetPcTarget(insts, pc_of, i);
        } else if (name == "S_SWAPPC_B64") {
            f.kind = BINE_CFG_FLOW_INDIRECT_CALL;
            f.branch_cond = BINE_CFG_BRANCH_INDIRECT;
        } else if (name == "S_GETPC_B64") {
            f.kind = BINE_CFG_FLOW_GET_PC;
        } else if (name == "S_ENDPGM") {
            f.kind = BINE_CFG_FLOW_END_PROGRAM;
            f.branch_cond = BINE_CFG_BRANCH_END;
        } else if (name == "S_CBRANCH_I_FORK" || name == "S_CBRANCH_G_FORK" ||
                   name == "S_CBRANCH_JOIN") {
            f.kind = BINE_CFG_FLOW_UNSUPPORTED_FORK;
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
            f.exec_op = BINE_CFG_EXEC_COMPARE_WRITE;
        } else if (name == "S_AND_SAVEEXEC_B64") {
            f.exec_op = BINE_CFG_EXEC_SAVE_AND_MASK;
        } else if (IsSaveExec(inst)) {
            f.exec_op = BINE_CFG_EXEC_SAVE_OTHER;
        } else if (writes_exec_dst0 && name == "S_MOV_B64") {
            f.exec_op = BINE_CFG_EXEC_MOV_RESTORE;
        } else if (writes_exec_dst0 && name == "S_OR_B64") {
            f.exec_op = BINE_CFG_EXEC_OR_RESTORE;
        } else if (writes_exec_dst0 && name == "S_XOR_B64") {
            f.exec_op = BINE_CFG_EXEC_XOR_FLIP;
        } else if (writes_exec_dst0 && name == "S_AND_B64") {
            f.exec_op = BINE_CFG_EXEC_AND_MASK;
        } else if (writes_exec_dst0 && name == "S_ANDN2_B64") {
            f.exec_op = BINE_CFG_EXEC_AND_NOT_MASK;
        } else if (writes_exec_dst0 || writes_exec_any_decoded) {
            f.exec_op = BINE_CFG_EXEC_OTHER_WRITE;
        }

        if (inst.dst_count != 0) {
            const FlowOperandTmp d = TranslateOperand(inst.dst[0]);
            f.dst_kind = uint8_t(d.kind);
            f.dst_reg = d.reg;
            f.dst_is_pair = d.is_pair ? 1u : 0u;
        }
        if (name == "S_MOV_B64" && f.dst_kind == BINE_CFG_OP_UNIFORM_REG) {
            f.flags |= BINE_CFG_FLOW_FLAG_UNIFORM_MOV;
        }

        const u32 nsrc = std::min<u32>(inst.src_count, 4u);
        f.src_count = u8(nsrc);
        for (u32 s = 0; s < nsrc; ++s) {
            const FlowOperandTmp src = TranslateOperand(inst.src[s]);
            f.src_kind[s] = uint8_t(src.kind);
            f.src_reg[s] = src.reg;
            f.src_is_pair[s] = src.is_pair ? 1u : 0u;
            AddOperandUse(inst, inst.src[s], f.scalar_uses);
            if (inst.src[s].field == OperandField::ExecLo ||
                inst.src[s].field == OperandField::ExecHi) {
                f.flags |= BINE_CFG_FLOW_FLAG_READS_RAW_EXEC;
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
            SetMaskBit(f.scalar_uses, kCondBit);
        }
        if (name == "S_CBRANCH_VCCZ" || name == "S_CBRANCH_VCCNZ" ||
            name.starts_with("V_ADDC_") || name.starts_with("V_SUBB_") ||
            name.starts_with("V_SUBBREV_") || name.starts_with("V_CNDMASK_")) {
            SetMaskBit(f.scalar_uses, kCarryBit);
        }
        if (inst.encoding == Encoding::DS) {
            SetMaskBit(f.scalar_uses, kAuxBit);
        }
        if (Ir::WritesScc(inst) || IsSaveExec(inst)) {
            SetMaskBit(f.scalar_defs, kCondBit);
        }

        if (name.starts_with("S_NOP") || name.starts_with("S_WAITCNT")) {
            f.flags |= BINE_CFG_FLOW_FLAG_NOP_OR_WAIT;
        }
        if (IsForbiddenCrossLane(inst)) {
            f.flags |= BINE_CFG_FLOW_FLAG_FORBIDDEN_CROSS_LANE;
        }
        if (name.starts_with("S_WQM")) {
            f.flags |= BINE_CFG_FLOW_FLAG_WQM;
        }
        if (IsImplicitLodSample(inst)) {
            f.flags |= BINE_CFG_FLOW_FLAG_IMPLICIT_LOD_SAMPLE;
        }
        if (WritesNonVgpr(inst)) {
            f.flags |= BINE_CFG_FLOW_FLAG_WRITES_NON_VECTOR;
        }
        if (inst.encoding == Encoding::EXP) {
            f.flags |= BINE_CFG_FLOW_FLAG_EXPORT;
            if (inst.control.exp.target <= 9) {
                f.flags |= BINE_CFG_FLOW_FLAG_FRAGMENT_EXPORT;
            }
            if (inst.control.exp.en == 0) {
                f.flags |= BINE_CFG_FLOW_FLAG_NULL_EXPORT;
            }
        }
        if (IsMemoryOrResourceOp(inst)) {
            f.flags |= BINE_CFG_FLOW_FLAG_MEMORY_OR_RESOURCE;
        }
        if (name.starts_with("S_BCNT1") || name.starts_with("S_FF1")) {
            f.flags |= BINE_CFG_FLOW_FLAG_READS_ACTIVE_MASK_CNT;
        }

        pc += inst.length;
    }
    (void)kMaxUniformRegs;
    return out;
}

} // namespace GcnV2