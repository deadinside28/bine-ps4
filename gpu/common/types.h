// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: fixed-width numeric aliases, guest address types, and byte-size literals.
#pragma once

#include <array>
#include <cstdint>

#ifndef BINE_FIXED_WIDTH_TYPES_DEFINED
#define BINE_FIXED_WIDTH_TYPES_DEFINED

/// Guest virtual and physical address space (mapped 1:1 into host virtual memory).
using VAddr = std::uintptr_t;
using PAddr = std::uintptr_t;

/// PS4 guest System V AMD64 ABI attribute.
#define PS4_SYSV_ABI __attribute__((sysv_abi))

/// 8-bit, 16-bit, 32-bit, 64-bit, and 128-bit scalar types grouped by width.
using s8 = std::int8_t;
using u8 = std::uint8_t;

using s16 = std::int16_t;
using u16 = std::uint16_t;

using f32 = float;
using s32 = std::int32_t;
using u32 = std::uint32_t;

using f64 = double;
using s64 = std::int64_t;
using u64 = std::uint64_t;

/// 128-bit integer represented as two 64-bit words (little-endian: low word first).
using u128 = std::array<u64, 2>;

namespace Common::Detail {
consteval unsigned long long ScaleBytes(unsigned long long count, unsigned shift) noexcept {
    return count << shift;
}
} // namespace Common::Detail

consteval unsigned long long operator""_GB(unsigned long long count) noexcept {
    return Common::Detail::ScaleBytes(count, 30u);
}
consteval unsigned long long operator""_MB(unsigned long long count) noexcept {
    return Common::Detail::ScaleBytes(count, 20u);
}
consteval unsigned long long operator""_KB(unsigned long long count) noexcept {
    return Common::Detail::ScaleBytes(count, 10u);
}

#endif // BINE_FIXED_WIDTH_TYPES_DEFINED
