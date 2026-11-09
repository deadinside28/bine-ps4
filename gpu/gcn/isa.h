// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn isa: GCN3 shader instructions as the translator sees them. The encodings, the
// unified opcode (one enum over all encodings; VOP3 forms of VOPC/VOP2/VOP1 instructions share
// their opcode), each instruction's format (class, operand counts and types), and a decoded
// instruction (GcnInst: operands with their modifiers, the encoding's control fields).
#pragma once

#include <array>
#include <optional>
#include <string_view>

#include "common/assert.h"
#include "common/enum.h"
#include "common/types.h"
#include "gcn/isa_defs.h"

namespace GcnIsa {

/// An encoding by the fixed bits of its first dword (InstEncoding::VOP2 has bit 31 clear).
enum class InstEncoding : u32 {
    BB_GCN_ENCODINGS(BB_X_VALUE)
    ILLEGAL,
};

/// The encoding of the instruction starting with `token` (ILLEGAL when none matches).
constexpr InstEncoding EncodingOf(u32 token) noexcept {
    // Longest fixed bit patterns first: 9, 7, 6, 5, 4, 2 and 1 bits.
    switch (InstEncoding(token & (0x1FFu << 23))) {
    case InstEncoding::SOP1:
    case InstEncoding::SOPP:
    case InstEncoding::SOPC:
        return InstEncoding(token & (0x1FFu << 23));
    default:
        break;
    }
    switch (InstEncoding(token & (0x7Fu << 25))) {
    case InstEncoding::VOP1:
    case InstEncoding::VOPC:
        return InstEncoding(token & (0x7Fu << 25));
    default:
        break;
    }
    switch (InstEncoding(token & (0x3Fu << 26))) {
    case InstEncoding::MIMG:
    case InstEncoding::MTBUF:
    case InstEncoding::MUBUF:
    case InstEncoding::DS:
    case InstEncoding::VINTRP:
    case InstEncoding::EXP:
    case InstEncoding::VOP3P:
    case InstEncoding::VOP3:
        return InstEncoding(token & (0x3Fu << 26));
    default:
        break;
    }
    if ((token & (0x1Fu << 27)) == u32(InstEncoding::SMRD)) {
        return InstEncoding::SMRD;
    }
    if ((token & (0xFu << 28)) == u32(InstEncoding::SOPK)) {
        return InstEncoding::SOPK;
    }
    if ((token & (0x3u << 30)) == u32(InstEncoding::SOP2)) {
        return InstEncoding::SOP2;
    }
    if ((token & (1u << 31)) == 0) {
        return InstEncoding::VOP2;
    }
    return InstEncoding::ILLEGAL;
}

/// Bytes of an encoding without literals or SDWA/DPP dwords.
constexpr u32 EncodingLength(InstEncoding encoding) noexcept {
    switch (encoding) {
    case InstEncoding::EXP:
    case InstEncoding::DS:
    case InstEncoding::MIMG:
    case InstEncoding::MTBUF:
    case InstEncoding::MUBUF:
    case InstEncoding::VOP3P:
    case InstEncoding::VOP3:
        return 8;
    case InstEncoding::ILLEGAL:
        return 0;
    default:
        return 4;
    }
}

enum class InstClass : u32 {
    BB_GCN_INST_CLASSES(BB_X_NAME)
};

enum class InstCategory : u32 {
    BB_GCN_INST_CATEGORIES(BB_X_NAME)
};

enum class ScalarType : u32 {
    BB_GCN_SCALAR_TYPES(BB_X_NAME)
};

/// What an operand's 9-bit (or 8-bit) code names.
enum class OperandField : u32 {
    BB_GCN_OPERAND_FIELDS(BB_X_VALUE)
};

/// Ranges of operand codes.
enum OperandFieldRange : u32 {
    BB_GCN_OPERAND_RANGES(BB_X_VALUE)
};

/// The field of an operand code (ranges folded to their first value).
constexpr OperandField FieldOf(u32 code) noexcept {
    if (code <= ScalarGPRMax) {
        return OperandField::ScalarGPR;
    }
    if (code >= SignedConstIntPosMin && code <= SignedConstIntPosMax) {
        return OperandField::SignedConstIntPos;
    }
    if (code >= SignedConstIntNegMin && code <= SignedConstIntNegMax) {
        return OperandField::SignedConstIntNeg;
    }
    if (code >= VectorGPRMin && code <= VectorGPRMax) {
        return OperandField::VectorGPR;
    }
    return OperandField(code);
}

/// Number of opcodes of each encoding (their places in the unified opcode).
namespace OpcodeRange {
constexpr u32 SOP2 = 45, SOPK = 22, SOP1 = 54, SOPC = 17, SOPP = 27, VOPC = 248, VOP2 = 60,
              VOP1 = 86, VOP3 = 1024, VINTRP = 3, SMRD = 32, DS = 256, MUBUF = 114, MTBUF = 8,
              MIMG = 112, EXP = 1, VOP3P = 35;
}

/// Where each encoding's opcodes start in the unified opcode.
namespace OpcodeBase {
constexpr u32 SOP2 = 0;
constexpr u32 SOPK = SOP2 + OpcodeRange::SOP2;
constexpr u32 SOP1 = SOPK + OpcodeRange::SOPK;
constexpr u32 SOPC = SOP1 + OpcodeRange::SOP1;
constexpr u32 SOPP = SOPC + OpcodeRange::SOPC;
constexpr u32 VOPC = SOPP + OpcodeRange::SOPP;
constexpr u32 VOP2 = VOPC + OpcodeRange::VOPC;
constexpr u32 VOP1 = VOP2 + OpcodeRange::VOP2;
constexpr u32 VOP3 = VOP1 + OpcodeRange::VOP1;
constexpr u32 VINTRP = VOP3 + OpcodeRange::VOP3;
constexpr u32 SMRD = VINTRP + OpcodeRange::VINTRP;
constexpr u32 DS = SMRD + OpcodeRange::SMRD;
constexpr u32 MUBUF = DS + OpcodeRange::DS;
constexpr u32 MTBUF = MUBUF + OpcodeRange::MUBUF;
constexpr u32 MIMG = MTBUF + OpcodeRange::MTBUF;
constexpr u32 EXP = MIMG + OpcodeRange::MIMG;
constexpr u32 VOP3P = EXP + OpcodeRange::EXP;
constexpr u32 End = VOP3P + OpcodeRange::VOP3P;
} // namespace OpcodeBase

/// VOP3 opcode numbers of VOPC, VOP2 and VOP1 instructions: their number plus these.
namespace Vop3Form {
constexpr u32 VopcFirst = 0, VopcLast = 247;
constexpr u32 Vop2First = 256, Vop2Last = 315;
constexpr u32 Vop1First = 384, Vop1Last = 469;
} // namespace Vop3Form

enum class Opcode : u32 {
#define GCN_OP(enc, number, name, ...) name = OpcodeBase::enc + number,
#define GCN_FORM(...)
#include "gcn/isa_table.inc"
#undef GCN_OP
#undef GCN_FORM
};

/// The opcode's name ("?" for none).
std::string_view NameOf(Opcode opcode) noexcept;

/// An instruction's format in an encoding.
struct InstFormat {
    BB_GCN_INST_FORMAT_FIELDS(BB_X_MEMBER)
};

/// The format of opcode number `number` in `encoding` (all Undefined for unknown ones).
const InstFormat& FormatOf(InstEncoding encoding, u32 number) noexcept;

/// The opcode number of `opcode` in `encoding` (VOP3 numbers of VOPC/VOP2/VOP1 opcodes).
u32 NumberIn(InstEncoding encoding, Opcode opcode) noexcept;

// Operands.

/// Applied after an operand register is read.
struct InputModifiers {
    bool neg{};
    bool neg_hi{};
    bool abs{};
    bool sext{};
};

/// Applied before the result is written. A zero multiplier means none.
struct OutputModifiers {
    bool clamp{};
    float multiplier{};
};

/// Halves of packed 16-bit operands.
struct OperandSelection {
    bool op_sel{};
    bool op_sel_hi{};
};

enum class SdwaSelector : u32 {
    BB_GCN_SDWA_SELECTORS(BB_X_VALUE)
};

enum class SdwaDstUnused : u32 {
    BB_GCN_SDWA_DST_UNUSED(BB_X_VALUE)
};

enum class DppCtrl : u16 {
    BB_GCN_DPP_CTRLS(BB_X_VALUE)
};

struct DppOperation {
    BB_GCN_DPP_OPERATION_FIELDS(BB_X_MEMBER)
};

/// `code` is a register number, a constant code or a literal.
struct InstOperand {
    BB_GCN_INST_OPERAND_FIELDS(BB_X_MEMBER)
};

// Control fields of the encodings, at their bit positions in the instruction.

struct InstControlSOPK {
    s16 simm{};
};
struct InstControlSOPP {
    s16 simm{};
};
struct InstControlVOP3 {
    BB_GCN_VOP3_FIELDS(BB_X_FIELD)
};
struct InstControlVOP3P {
    BB_GCN_VOP3P_FIELDS(BB_X_FIELD)

    bool get_op_sel_hi(int index) const {
        ASSERT_MSG(index >= 0 && index < 3, "op_sel_hi of source {}", index);
        return index == 2 ? op_sel_hi_2 : (op_sel_hi_01 >> index) & 1;
    }
};
struct InstControlSMRD {
    BB_GCN_SMRD_FIELDS(BB_X_FIELD)
};
struct InstControlMUBUF {
    BB_GCN_MUBUF_FIELDS(BB_X_FIELD)
};
struct InstControlMTBUF {
    BB_GCN_MTBUF_FIELDS(BB_X_FIELD)
};
struct InstControlMIMG {
    BB_GCN_MIMG_FIELDS(BB_X_FIELD)
};
struct InstControlDS {
    BB_GCN_DS_FIELDS(BB_X_FIELD)
};
struct InstControlVINTRP {
    BB_GCN_VINTRP_FIELDS(BB_X_FIELD)
};
struct InstControlEXP {
    BB_GCN_EXP_FIELDS(BB_X_FIELD)
};

union InstControl {
    BB_GCN_CONTROL_MEMBERS(BB_X_ALIAS)
};
static_assert(sizeof(InstControlSOPK) == 2 && sizeof(InstControlSOPP) == 2);
static_assert(sizeof(InstControlVOP3) == 8 && sizeof(InstControlVOP3P) == 8);
static_assert(sizeof(InstControl) == 8);

/// The SDWA dword of VOPC and of VOP1/VOP2.
struct SdwaVopc {
    BB_GCN_SDWA_VOPC_FIELDS(BB_X_FIELD)
};
struct SdwaVop12 {
    BB_GCN_SDWA_VOP12_FIELDS(BB_X_FIELD)
};
union Sdwa {
    BB_GCN_SDWA_MEMBERS(BB_X_ALIAS)
};
static_assert(sizeof(SdwaVopc) == 4 && sizeof(SdwaVop12) == 4 && sizeof(Sdwa) == 4);

/// The DPP dword of VOP1/VOP2.
struct Dpp {
    BB_GCN_DPP_FIELDS(BB_X_FIELD)

    DppOperation GetOperation() const;
};
static_assert(sizeof(Dpp) == 4);

constexpr u32 GcnMaxSrcCount = 4;
constexpr u32 GcnMaxDstCount = 2;

/// A decoded instruction.
struct GcnInst {
    Opcode opcode{};
    InstEncoding encoding{};
    InstClass inst_class{};
    InstCategory category{};
    InstControl control{};
    u32 length{}; ///< bytes, literals included
    u32 src_count{};
    u32 dst_count{};
    std::array<InstOperand, GcnMaxSrcCount> src{};
    std::array<InstOperand, GcnMaxDstCount> dst{};

    /// The target of a branch at `pc`.
    u32 BranchTarget(u32 pc) const {
        return pc + 4 + 4 * s32(control.sopp.simm);
    }
    bool IsTerminateInstruction() const {
        return IsFork() || IsUnconditionalBranch() || IsConditionalBranch() ||
               opcode == Opcode::S_ENDPGM;
    }
    bool IsUnconditionalBranch() const {
        return opcode == Opcode::S_SETPC_B64 || opcode == Opcode::S_BRANCH;
    }
    bool IsConditionalBranch() const;
    bool IsFork() const {
        return opcode == Opcode::S_CBRANCH_JOIN || opcode == Opcode::S_CBRANCH_I_FORK ||
               opcode == Opcode::S_CBRANCH_G_FORK;
    }
    bool IsCmpx() const;
};

/// Addressing variants of image sampling instructions.
enum class MimgModifier : u32 {
    Lod,              ///< LOD given instead of computed
    LodBias,          ///< added to the computed LOD
    LodClamp,         ///< LOD clamped to at most this
    Derivative,       ///< derivatives given for the LOD computation
    CoarseDerivative, ///< coarse derivatives given
    Level0,           ///< level 0
    Pcf,              ///< depth comparison
    Offset,           ///< integer texel offsets (packed in one dword)
};
using MimgModifierFlags = Common::Flags<MimgModifier>;

/// The modifiers of an image sampling opcode.
MimgModifierFlags MimgModifiersOf(Opcode opcode) noexcept;

enum class ImageResComponent : u32 { Width, Height, Depth, MipCount };
using ImageResFlags = Common::Flags<ImageResComponent>;

/// S_SENDMSG's immediate.
struct SendMsgSimm {
    enum class Message : u32 {
        BB_GCN_SENDMSG_MESSAGES(BB_X_VALUE)
    };
    enum class GsOp : u32 {
        BB_GCN_SENDMSG_GS_OPS(BB_X_VALUE)
    };
    Message msg : 4;
    GsOp op : 2;
};

} // namespace GcnIsa
