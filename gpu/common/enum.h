// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: bitwise enum operator generator and compact enum-indexed bitset.
#pragma once

#include <type_traits>
#include <utility>

#include "common/types.h"

#define BINE_ENUM_BIN_OP(EnumType, op)                                                             \
    [[nodiscard]] constexpr EnumType operator op(EnumType lhs, EnumType rhs) noexcept {            \
        return static_cast<EnumType>(std::to_underlying(lhs) op std::to_underlying(rhs));          \
    }

#define BINE_ENUM_MUT_OP(EnumType, mut_op, bin_op)                                                 \
    constexpr EnumType& operator mut_op(EnumType& lhs, EnumType rhs) noexcept {                    \
        lhs = lhs bin_op rhs;                                                                      \
        return lhs;                                                                                \
    }

#define DECLARE_ENUM_FLAG_OPERATORS(EnumType)                                                      \
    BINE_ENUM_BIN_OP(EnumType, |)                                                                  \
    BINE_ENUM_BIN_OP(EnumType, &)                                                                  \
    BINE_ENUM_BIN_OP(EnumType, ^)                                                                  \
    BINE_ENUM_BIN_OP(EnumType, <<)                                                                 \
    BINE_ENUM_BIN_OP(EnumType, >>)                                                                 \
    [[nodiscard]] constexpr EnumType operator~(EnumType val) noexcept {                            \
        return static_cast<EnumType>(~std::to_underlying(val));                                    \
    }                                                                                              \
    BINE_ENUM_MUT_OP(EnumType, |=, |)                                                              \
    BINE_ENUM_MUT_OP(EnumType, &=, &)                                                              \
    BINE_ENUM_MUT_OP(EnumType, ^=, ^)                                                              \
    BINE_ENUM_MUT_OP(EnumType, <<=, <<)                                                            \
    BINE_ENUM_MUT_OP(EnumType, >>=, >>)                                                            \
    [[nodiscard]] constexpr bool False(EnumType val) noexcept {                                    \
        return std::to_underlying(val) == 0;                                                       \
    }                                                                                              \
    [[nodiscard]] constexpr bool True(EnumType val) noexcept {                                     \
        return std::to_underlying(val) != 0;                                                       \
    }

namespace Common {

template <typename EnumT>
class Flags {
public:
    using IntType = std::underlying_type_t<EnumT>;

    constexpr Flags() noexcept = default;
    constexpr Flags(IntType raw_mask) noexcept : mask_{raw_mask} {}

    template <typename... Tail>
    constexpr Flags(EnumT head, Tail... tail) noexcept : mask_{PackBits(head, tail...)} {}

    [[nodiscard]] constexpr u32 raw() const noexcept {
        return static_cast<u32>(mask_);
    }
    [[nodiscard]] constexpr bool isClear() const noexcept {
        return mask_ == 0;
    }
    constexpr void clrAll() noexcept {
        mask_ = 0;
    }

    template <typename... Bits>
    constexpr void set(Bits... bits) noexcept {
        mask_ |= PackBits(bits...);
    }
    constexpr void set(Flags other) noexcept {
        mask_ |= other.mask_;
    }

    template <typename... Bits>
    constexpr void clr(Bits... bits) noexcept {
        mask_ &= ~PackBits(bits...);
    }
    constexpr void clr(Flags other) noexcept {
        mask_ &= ~other.mask_;
    }

    template <typename... Bits>
    [[nodiscard]] constexpr bool any(Bits... bits) const noexcept {
        return (mask_ & PackBits(bits...)) != 0;
    }
    template <typename... Bits>
    [[nodiscard]] constexpr bool all(Bits... bits) const noexcept {
        const IntType wanted = PackBits(bits...);
        return (mask_ & wanted) == wanted;
    }
    [[nodiscard]] constexpr bool test(EnumT bit) const noexcept {
        return any(bit);
    }

    [[nodiscard]] constexpr Flags operator|(const Flags& rhs) const noexcept {
        return Flags{static_cast<IntType>(mask_ | rhs.mask_)};
    }
    [[nodiscard]] constexpr Flags operator&(const Flags& rhs) const noexcept {
        return Flags{static_cast<IntType>(mask_ & rhs.mask_)};
    }
    [[nodiscard]] constexpr Flags operator^(const Flags& rhs) const noexcept {
        return Flags{static_cast<IntType>(mask_ ^ rhs.mask_)};
    }
    constexpr bool operator==(const Flags&) const noexcept = default;

private:
    template <typename... Bits>
    static constexpr IntType PackBits(Bits... bits) noexcept {
        return static_cast<IntType>((IntType{0} | ... | (IntType{1} << static_cast<IntType>(bits))));
    }

    IntType mask_ = 0;
};

} // namespace Common
