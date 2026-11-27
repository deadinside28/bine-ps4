// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/ir/type.h"

#include <array>
#include <bit>

namespace Shader::IR {

std::string NameOf(Type type) {
    u32 bits = u32(type);
    if (bits == 0) {
        return "Void";
    }
    const auto bit_name = [](u32 bit) -> const char* {
        switch (bit) {
        case 0: return "Opaque";
        case 1: return "ScalarReg";
        case 2: return "VectorReg";
        case 3: return "VirtualReg";
        case 4: return "Attribute";
        case 5: return "Patch";
        case 6: return "U1";
        case 7: return "U8";
        case 8: return "U16";
        case 9: return "U32";
        case 10: return "U64";
        case 11: return "F16";
        case 12: return "F32";
        case 13: return "F64";
        case 14: return "U32x2";
        case 15: return "U32x3";
        case 16: return "U32x4";
        case 17: return "F16x2";
        case 18: return "F16x3";
        case 19: return "F16x4";
        case 20: return "F32x2";
        case 21: return "F32x3";
        case 22: return "F32x4";
        case 23: return "F64x2";
        case 24: return "F64x3";
        case 25: return "F64x4";
        case 26: return "StringLiteral";
        default: return "?";
        }
    };
    std::string out;
    while (bits != 0) {
        const u32 bit = u32(std::countr_zero(bits));
        bits &= bits - 1;
        if (!out.empty()) {
            out.push_back('|');
        }
        out.append(bit_name(bit));
    }
    return out;
}

} // namespace Shader::IR
