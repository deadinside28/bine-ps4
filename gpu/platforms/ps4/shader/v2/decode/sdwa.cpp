// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <span>

#include "shader/v2/decode/common.h"
#include "shader/v2/decode/extra.h"

namespace GcnV2 {

template <typename SdwaWord>
static void ApplySdwaSources(Inst& inst, SdwaWord sdwa) {
    InstOperand& s1 = inst.src[1];
    InstOperand& s0 = inst.src[0];
    s1.input_modifier.sext = sdwa.src1_sext;
    s1.input_modifier.abs = sdwa.src1_abs;
    s1.input_modifier.neg = sdwa.src1_neg;
    s1.sdwa_sel = SdwaSelector(sdwa.src1_sel);
    s1.field = sdwa.s1 ? FieldOf(s1.code) : OperandField::VectorGPR;

    s0.input_modifier.sext = sdwa.src0_sext;
    s0.input_modifier.abs = sdwa.src0_abs;
    s0.input_modifier.neg = sdwa.src0_neg;
    s0.sdwa_sel = SdwaSelector(sdwa.src0_sel);
    s0.code = sdwa.src0;
    s0.field = sdwa.s0 ? FieldOf(sdwa.src0) : OperandField::VectorGPR;
}

bool ReadSdwa(Inst& inst, Encoding encoding, std::span<const u8> code, size_t& offset) {
    if (inst.src[0].field == OperandField::Sdwa) {
        if (code.size() - offset < 4) {
            return false;
        }
        u32 raw_word = 0;
        for (u32 b = 0; b < 4; ++b) {
            raw_word |= static_cast<u32>(code[offset + b]) << (b * 8u);
        }
        offset += 4;
        inst.src[0].code = raw_word;
        inst.length += 4;
        if (encoding == Encoding::VOP1 || encoding == Encoding::VOP2) {
            const auto sdwa = ControlOf<SdwaVop12>(raw_word);
            ApplySdwaSources(inst, sdwa);
            inst.dst[0].sdwa_sel = SdwaSelector(sdwa.dst_sel);
            inst.dst[0].sdwa_dst = SdwaDstUnused(sdwa.dst_u);
            inst.dst[0].output_modifier.clamp = sdwa.clamp;
            inst.dst[0].output_modifier.multiplier = OutputMultiplier(sdwa.omod);
        } else if (encoding == Encoding::VOPC) {
            const auto sdwa = ControlOf<SdwaVopc>(raw_word);
            ApplySdwaSources(inst, sdwa);
            inst.dst[0].field = sdwa.sd ? OperandField::ScalarGPR : OperandField::VccLo;
            inst.dst[0].code = sdwa.sdst;
        }
    }
    return true;
}

} // namespace GcnV2
