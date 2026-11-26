// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: packed bit-slice wrapper for hardware register and descriptor unions.
#pragma once

#include <cstddef>
#include <type_traits>

namespace Common::Detail {

template <typename T>
struct BitStorageTraits {
    using ValueType = T;
    using BaseInt = std::conditional_t<std::is_enum_v<T>, std::underlying_type<T>,
                                       std::type_identity<T>>::type;
    using UnsignedInt = std::make_unsigned_t<BaseInt>;
    static constexpr std::size_t TotalBits = 8 * sizeof(UnsignedInt);
};

template <typename UnsignedInt, std::size_t Offset, std::size_t Width>
consteval UnsignedInt BuildFieldMask() noexcept {
    constexpr std::size_t total = 8 * sizeof(UnsignedInt);
    if constexpr (Width == total) {
        return ~UnsignedInt{0};
    } else {
        return static_cast<UnsignedInt>(((UnsignedInt{1} << Width) - 1) << Offset);
    }
}

} // namespace Common::Detail

#pragma pack(push, 1)
template <std::size_t Position, std::size_t Bits, typename T>
struct BitField {
    using Type = T;
    using UnderlyingType = typename Common::Detail::BitStorageTraits<T>::BaseInt;
    using StorageType = typename Common::Detail::BitStorageTraits<T>::UnsignedInt;

    static constexpr std::size_t position = Position;
    static constexpr std::size_t bits = Bits;
    static constexpr std::size_t width = Common::Detail::BitStorageTraits<T>::TotalBits;

    static_assert(Bits > 0 && Position + Bits <= width, "BitField exceeds underlying integer");
    static_assert(std::is_trivially_copyable_v<T>, "BitField value type must be trivially copyable");

    static constexpr StorageType mask =
        Common::Detail::BuildFieldMask<StorageType, Position, Bits>();

    constexpr BitField() noexcept = default;
    constexpr BitField(const BitField&) noexcept = default;
    constexpr BitField(BitField&&) noexcept = default;
    constexpr BitField& operator=(const BitField&) noexcept = default;
    constexpr BitField& operator=(BitField&&) noexcept = default;

    BitField(T) = delete;
    BitField& operator=(T) = delete;

    constexpr void Assign(const T& val) noexcept {
        raw_bits = static_cast<StorageType>((raw_bits & ~mask) | FormatValue(val));
    }

    [[nodiscard]] constexpr T Value() const noexcept {
        return ExtractValue(raw_bits);
    }

    [[nodiscard]] constexpr operator T() const noexcept {
        return Value();
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return (raw_bits & mask) != 0;
    }

    [[nodiscard]] static constexpr StorageType FormatValue(const T& val) noexcept {
        return static_cast<StorageType>(static_cast<StorageType>(val) << Position) & mask;
    }

    [[nodiscard]] static constexpr T ExtractValue(const StorageType& raw) noexcept {
        if constexpr (std::is_signed_v<UnderlyingType>) {
            constexpr std::size_t shift_left = width - Position - Bits;
            const auto aligned_msb =
                static_cast<UnderlyingType>(static_cast<StorageType>(raw << shift_left));
            return static_cast<T>(static_cast<UnderlyingType>(aligned_msb >> (width - Bits)));
        } else {
            return static_cast<T>((raw & mask) >> Position);
        }
    }

private:
    StorageType raw_bits;
};
#pragma pack(pop)
