// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: registers (GCN scalar and vector registers, virtual registers of
// the translator) and the flag words of texture and buffer instructions.
#pragma once

#include <type_traits>
#include <cstddef>

#include <fmt/format.h>

#include "common/bit_field.h"
#include "common/assert.h"
#include "common/enum.h"
#include "common/types.h"
#include "gcn/formats.h"
#include "gcn/xmacro.h"
#include "shader/ir/type.h"

namespace Shader::IR {

/// V_CMP_CLASS tests.
#define BB_IR_FLOAT_CLASSES(X)                                                                    \
    X(SignalingNan, 1 << 0)                                                                       \
    X(QuietNan, 1 << 1)                                                                           \
    X(NegativeInfinity, 1 << 2)                                                                   \
    X(NegativeNormal, 1 << 3)                                                                     \
    X(NegativeDenorm, 1 << 4)                                                                     \
    X(NegativeZero, 1 << 5)                                                                       \
    X(PositiveZero, 1 << 6)                                                                       \
    X(PositiveDenorm, 1 << 7)                                                                     \
    X(PositiveNormal, 1 << 8)                                                                     \
    X(PositiveInfinity, 1 << 9)

enum class FloatClassFunc : u32 {
    BB_IR_FLOAT_CLASSES(BB_X_VALUE)

    Finite = NegativeNormal | NegativeDenorm | NegativeZero | PositiveNormal | PositiveDenorm |
             PositiveZero,
    Infinity = PositiveInfinity | NegativeInfinity,
    NaN = SignalingNan | QuietNan,
    Negative = NegativeInfinity | NegativeNormal | NegativeDenorm | NegativeZero,
};
#undef BB_IR_FLOAT_CLASSES
DECLARE_ENUM_FLAG_OPERATORS(FloatClassFunc)

/// The flags of image instructions.
#define BB_IR_TEX_FLAG(bit, name) BitField<bit, 1, u32> name;
#define BB_IR_TEX_FIELD(bit, width, name) BitField<bit, width, u32> name;
union TextureInstInfo {
    BB_X_PLAIN(u32, raw)
    BB_IR_TEX_FLAG(0, is_depth)
    BB_IR_TEX_FLAG(1, has_bias)
    BB_IR_TEX_FLAG(2, has_lod_clamp)
    BB_IR_TEX_FLAG(3, force_level0)
    BB_IR_TEX_FLAG(4, has_lod)
    BB_IR_TEX_FLAG(5, has_offset)
    BB_IR_TEX_FIELD(6, 2, gather_comp)
    BB_IR_TEX_FLAG(8, has_derivatives)
    BB_IR_TEX_FLAG(9, is_array)
    BB_IR_TEX_FLAG(10, is_unnormalized)
    BB_IR_TEX_FLAG(11, is_gather)
    BB_IR_TEX_FLAG(12, is_r128)
    BB_IR_TEX_FIELD(16, 16, pc)
};
#undef BB_IR_TEX_FLAG
#undef BB_IR_TEX_FIELD

/// The flags of buffer instructions.
#define BB_IR_BUF_FLAG(bit, type, name) BitField<bit, 1, type> name;
#define BB_IR_BUF_FIELD(bit, width, type, name) BitField<bit, width, type> name;
union BufferInstInfo {
    BB_X_PLAIN(u64, raw)
    BB_IR_BUF_FLAG(0, u64, index_enable)
    BB_IR_BUF_FLAG(1, u64, voffset_enable)
    BB_IR_BUF_FIELD(2, 12, u64, inst_offset)
    BB_IR_BUF_FLAG(14, u64, system_coherent)
    BB_IR_BUF_FLAG(15, u64, globally_coherent)
    BB_IR_BUF_FLAG(16, u64, typed)
    BB_IR_BUF_FIELD(17, 4, ::Gcn::DataFormat, inst_data_fmt)
    BB_IR_BUF_FIELD(21, 3, ::Gcn::NumberFormat, inst_num_fmt)
    BB_IR_BUF_FLAG(24, u64, sharp_source)
    BB_IR_BUF_FIELD(32, 16, u64, pc)
    BB_IR_BUF_FIELD(48, 16, u64, flatbuf_off_dw)
};
#undef BB_IR_BUF_FLAG
#undef BB_IR_BUF_FIELD

enum class ScalarReg : u32 {
    S0,
    Max = 0x68,
};
constexpr size_t NumScalarRegs = static_cast<std::size_t>(ScalarReg::Max);

enum class VectorReg : u32 {
    V0,
    V1,
    V2,
    V3,
    V4,
    V5,
    V6,
    Max = 0x100,
};
constexpr size_t NumVectorRegs = static_cast<std::size_t>(VectorReg::Max);

/// A register of the translator: an index and a type.
struct VirtualReg {
    explicit VirtualReg() = default;
    explicit VirtualReg(u32 bine_regIndex, Type bine_regType) : index{bine_regIndex}, type{bine_regType} {
        ASSERT(bine_regType != Type::Opaque);
    }

    auto operator<=>(const VirtualReg& bine_other) const noexcept {
        if (index != bine_other.index) {
            return index <=> bine_other.index;
        }
        return type <=> bine_other.type;
    }

    constexpr u64 Key() const noexcept {
        return (static_cast<u64>(type) << 32) | static_cast<u64>(index);
    }

    BB_X_MEMBER(u32, index, {})
    BB_X_MEMBER(Type, type, {})
};
static_assert(0 == offsetof(VirtualReg, index), "RegTag reads the index of any register");

template <class T>
concept RegT = std::is_same_v<ScalarReg, T> || std::is_same_v<VectorReg, T>;

template <RegT Register>
[[nodiscard]] constexpr Register operator+(Register bine_reg, int bine_num) {
    const int bine_sum = static_cast<int>(bine_reg) + bine_num;
    ASSERT_MSG(bine_sum >= 0 && bine_sum < static_cast<int>(Register::Max), "register {} + {} out of range",
               static_cast<int>(bine_reg), bine_num);
    return static_cast<Register>(bine_sum);
}

template <RegT Register>
[[nodiscard]] constexpr Register operator-(Register bine_reg, int bine_num) {
    return operator+<Register>(bine_reg, -bine_num);
}

template <RegT Register>
constexpr Register operator++(Register& bine_reg) {
    bine_reg = operator+<Register>(bine_reg, 1);
    return bine_reg;
}

template <RegT Register>
constexpr Register operator++(Register& bine_reg, int) {
    const Register bine_previous = bine_reg;
    bine_reg = operator+<Register>(bine_reg, 1);
    return bine_previous;
}

template <RegT Register>
[[nodiscard]] constexpr size_t RegIndex(Register bine_reg) noexcept {
    return static_cast<size_t>(static_cast<u32>(bine_reg));
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::ScalarReg> : fmt::formatter<u32> {
    auto format(Shader::IR::ScalarReg bine_reg, format_context& bine_ctx) const {
        const u32 bine_number = static_cast<u32>(bine_reg);
        return fmt::format_to(bine_ctx.out(), "SGPR{}", bine_number);
    }
};
template <>
struct fmt::formatter<Shader::IR::VectorReg> : fmt::formatter<u32> {
    auto format(Shader::IR::VectorReg bine_reg, format_context& bine_ctx) const {
        const u32 bine_number = static_cast<u32>(bine_reg);
        return fmt::format_to(bine_ctx.out(), "VGPR{}", bine_number);
    }
};
template <>
struct fmt::formatter<Shader::IR::VirtualReg> : fmt::formatter<u32> {
    auto format(Shader::IR::VirtualReg bine_reg, format_context& bine_ctx) const {
        const u32 bine_regIndex = bine_reg.index;
        return fmt::format_to(bine_ctx.out(), "REG{}_{}", bine_regIndex, bine_reg.type);
    }
};
