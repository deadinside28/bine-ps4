// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: fmtlib formatters for enum types and UTF-8 u8string views.
#pragma once

#include <string>
#include <string_view>
#include <type_traits>

#include <fmt/format.h>

namespace fmt {

template <typename Storage = std::string_view>
struct UTF {
    Storage data;

    explicit UTF(std::u8string_view utf8_view) noexcept
        : data{reinterpret_cast<const char*>(utf8_view.data()), utf8_view.size()} {}

    explicit UTF(const std::u8string& utf8_str) noexcept : UTF(std::u8string_view{utf8_str}) {}
};

template <typename EnumT>
    requires std::is_enum_v<EnumT>
struct formatter<EnumT, char> : formatter<std::underlying_type_t<EnumT>> {
    template <typename FormatCtx>
    auto format(EnumT enum_val, FormatCtx& ctx) const -> decltype(ctx.out()) {
        using Raw = std::underlying_type_t<EnumT>;
        return formatter<Raw>::format(static_cast<Raw>(enum_val), ctx);
    }
};

template <>
struct formatter<UTF<std::string_view>, char> : formatter<std::string_view> {
    template <typename FormatCtx>
    auto format(const UTF<std::string_view>& wrapped, FormatCtx& ctx) const {
        return formatter<std::string_view>::format(wrapped.data, ctx);
    }
};

} // namespace fmt
