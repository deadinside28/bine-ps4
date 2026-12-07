// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>

#include "platform/ps4_core_api.h"
#include "gcn/decoder.h"
#include "shader/frontend/copy_shader.h"
#include "shader/frontend/instruction.h"

namespace Shader {

namespace {

/// An inline positive integer constant's value.
s32 PositiveConstant(const GcnIsa::InstOperand& operand) {
    ASSERT(operand.field == GcnIsa::OperandField::SignedConstIntPos);
    return s32(operand.code - GcnIsa::OperandFieldRange::SignedConstIntPosMin + 1);
}

/// Evaluates a scalar operand (inline integer constant, literal, or tracked SGPR) to a 32-bit
/// signed integer. Returns false if the operand is an untracked SGPR or unsupported field.
bool EvalScalarOperand(const GcnIsa::InstOperand& operand, const std::array<s32, 256>& sgprs,
                       s32& out) {
    switch (operand.field) {
    case GcnIsa::OperandField::ConstZero:
        out = 0;
        return true;
    case GcnIsa::OperandField::SignedConstIntPos:
        out = PositiveConstant(operand);
        return true;
    case GcnIsa::OperandField::SignedConstIntNeg:
        out = -(s32(operand.code) - GcnIsa::OperandFieldRange::SignedConstIntNegMin + 1);
        return true;
    case GcnIsa::OperandField::LiteralConst:
        out = s32(operand.code);
        return true;
    case GcnIsa::OperandField::ScalarGPR:
        if (operand.code < sgprs.size() && sgprs[operand.code] != -1) {
            out = sgprs[operand.code];
            return true;
        }
        return false;
    default:
        return false;
    }
}

} // namespace

/// The copy shader loads each component with buffer_load_dword (offset, plus an SGPR that
/// scalar code set to a constant) and exports it.
CopyShaderData ParseCopyShader(std::span<const u32> code) {
    using GcnIsa::Opcode;
    constexpr u32 MovVccHiLiteral = 0xBEEB03FF; // s_mov_b32 vcc_hi, #imm
    ASSERT_MSG(code[0] == MovVccHiLiteral, "First instruction is not s_mov_b32 vcc_hi, #imm");

    std::array<s32, 64> vgpr_offsets;
    vgpr_offsets.fill(-1);
    std::array<s32, 256> sgpr_values;
    sgpr_values.fill(-1);

    CopyShaderData parsed{};
    IR::Attribute highest_attr = IR::Attribute::Position0;
    const u32* cursor = code.data();
    const u32* const limit = cursor + code.size();
    while (cursor < limit) {
        const auto inst = GcnIsa::Decode(cursor);
        if (inst.opcode == Opcode::S_LSHL_B32) {
            sgpr_values[inst.dst[0].code] =
                PositiveConstant(inst.src[0]) << PositiveConstant(inst.src[1]);
        } else if (inst.opcode == Opcode::S_MOVK_I32) {
            sgpr_values[inst.dst[0].code] = inst.control.sopk.simm;
        } else if (inst.opcode == Opcode::S_MOV_B32) {
            s32 val = 0;
            sgpr_values[inst.dst[0].code] =
                EvalScalarOperand(inst.src[0], sgpr_values, val) ? val : s32(inst.src[0].code);
        } else if (inst.opcode == Opcode::S_ADDK_I32) {
            sgpr_values[inst.dst[0].code] += inst.control.sopk.simm;
        } else if (inst.opcode == Opcode::S_ADD_U32 || inst.opcode == Opcode::S_ADD_I32) {
            s32 lhs = 0;
            s32 rhs = 0;
            if (EvalScalarOperand(inst.src[0], sgpr_values, lhs) &&
                EvalScalarOperand(inst.src[1], sgpr_values, rhs)) {
                sgpr_values[inst.dst[0].code] = lhs + rhs;
            }
        } else if (inst.opcode == Opcode::S_BFM_B32) {
            const s32 width = PositiveConstant(inst.src[0]);
            const s32 shift = PositiveConstant(inst.src[1]);
            sgpr_values[inst.dst[0].code] = ((1 << width) - 1) << shift;
        } else if (inst.opcode == Opcode::BUFFER_LOAD_DWORD) {
            const u32 vgpr = inst.src[1].code;
            ASSERT_MSG(vgpr < vgpr_offsets.size(),
                       "offsets array for geometry shaders is too short");
            s32 off = inst.control.mubuf.offset;
            if (inst.src[3].field != GcnIsa::OperandField::ConstZero) {
                const u32 sgpr = inst.src[3].code;
                ASSERT(sgpr_values[sgpr] != -1);
                off += sgpr_values[sgpr];
            }
            vgpr_offsets[vgpr] = off;
            ++parsed.num_comps;
        } else if (inst.opcode == Opcode::EXP) {
            const auto& exp = inst.control.exp;
            const auto attr = static_cast<IR::Attribute>(exp.target);
            for (int lane = 0; lane < inst.src_count; ++lane) {
                if ((exp.en & (1 << lane)) == 0) {
                    continue;
                }
                const s32 off = vgpr_offsets[inst.src[lane].code];
                if (off != -1) {
                    parsed.attr_map[off] = {attr, lane};
                    if (attr > highest_attr) {
                        highest_attr = attr;
                    }
                }
            }
        }
    }
    if (!IsPosition(highest_attr)) {
        parsed.num_attrs =
            static_cast<u32>(highest_attr) - static_cast<u32>(IR::Attribute::Param0) + 1;
    }
    // Consecutive components lie output_vertices * 64 apart in the ring.
    if (parsed.attr_map.size() > 1) {
        auto it = parsed.attr_map.begin();
        const u32 first_off = it->first;
        ++it;
        parsed.output_vertices = (it->first - first_off) / 64;
    }
    return parsed;
}

} // namespace Shader
