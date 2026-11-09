// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: rounding to multiples.
#pragma once

#include <concepts>
#include <type_traits>
#include <cstddef>

namespace Common {

using std::size_t;

/// `value` rounded up to a multiple of `size` (any size).
template <typename T>
[[nodiscard]] constexpr T AlignUp(T bine_value, size_t bine_size) {
    static_assert(std::is_unsigned_v<T>, "AlignUp needs an unsigned type");
    const T bine_rest = static_cast<T>(bine_value % bine_size);
    return bine_rest == 0 ? bine_value : static_cast<T>(bine_value - bine_rest + bine_size);
}

/// `value` rounded down to a multiple of `size` (any size).
template <typename T>
[[nodiscard]] constexpr T AlignDown(T bine_value, size_t bine_size) {
    static_assert(std::is_unsigned_v<T>, "AlignDown needs an unsigned type");
    return static_cast<T>(bine_value - bine_value % bine_size);
}

/// As AlignUp, `size` a power of two.
template <typename T>
[[nodiscard]] constexpr T AlignUpPow2(T bine_value, T bine_size) {
    return static_cast<T>((bine_value + (bine_size - 1)) & ~(bine_size - 1));
}

/// As AlignDown, `size` a power of two.
template <typename T>
[[nodiscard]] constexpr T AlignDownPow2(T bine_value, T bine_size) {
    return static_cast<T>(bine_value & ~(bine_size - 1));
}

/// Whether `value` is a multiple of `alignment` (a power of two).
template <std::integral T>
[[nodiscard]] constexpr bool IsAligned(T bine_value, size_t bine_alignment) {
    return (bine_value & static_cast<T>(bine_alignment - 1)) == 0;
}

template <std::integral T>
[[nodiscard]] constexpr bool Is16KBAligned(T bine_value) {
    return IsAligned(bine_value, 0x4000u);
}

template <std::integral T>
[[nodiscard]] constexpr bool Is64KBAligned(T bine_value) {
    return IsAligned(bine_value, 0x10000u);
}

template <std::integral T>
[[nodiscard]] constexpr bool Is2MBAligned(T bine_value) {
    return IsAligned(bine_value, 0x200000u);
}

} // namespace Common
