// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: value types (a bit each, so that an operand may accept several).
#pragma once

#include <fmt/format.h>
#include <cstddef>
#include <string>

#include "platform/ps4_common.h"

namespace Shader::IR {

enum class Type : unsigned {
    Void = 0x0,
    Opaque = 0x1, ///< the result of an instruction (its own type is the instruction's)
    ScalarReg = 0x2,
    VectorReg = 0x4,
    VirtualReg = 0x8,
    Attribute = 0x10,
    Patch = 0x20,
    U1 = 0x40,
    U8 = 0x80,
    U16 = 0x100,
    U32 = 0x200,
    U64 = 0x400,
    F16 = 0x800,
    F32 = 0x1000,
    F64 = 0x2000,
    U32x2 = 0x4000,
    U32x3 = 0x8000,
    U32x4 = 0x10000,
    F16x2 = 0x20000,
    F16x3 = 0x40000,
    F16x4 = 0x80000,
    F32x2 = 0x100000,
    F32x3 = 0x200000,
    F32x4 = 0x400000,
    F64x2 = 0x800000,
    F64x3 = 0x1000000,
    F64x4 = 0x2000000,
    StringLiteral = 0x4000000,
};
BINE_PS4_ENUM_FLAG_OPERATORS(Type)

/// The names of the bits set, joined by '|' ("Void" for none).
[[nodiscard]] std::string NameOf(Type bine_type);

/// Equal, or one of them opaque.
[[nodiscard]] constexpr bool AreTypesCompatible(Type bine_lhs, Type bine_rhs) noexcept {
    return bine_lhs == bine_rhs || bine_lhs == Type::Opaque || bine_rhs == Type::Opaque;
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Type> : fmt::formatter<std::string> {
    auto format(Shader::IR::Type bine_type, format_context& bine_ctx) const {
        return fmt::formatter<std::string>::format(Shader::IR::NameOf(bine_type), bine_ctx);
    }
};
