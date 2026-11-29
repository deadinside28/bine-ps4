// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>

namespace BineVkProf {

// A disjoint sample-ID range on the existing frontend profiling callback.
inline constexpr std::uint32_t Pm4Base = 0x100;
inline constexpr std::uint32_t Pm4MarkerNop = 0x100;
inline constexpr std::uint32_t Pm4OpcodeCount = 0x101;
inline constexpr std::uint32_t Pm4Retry = 0x200;

bool NotePm4Sample(std::uint32_t id, std::uint64_t ns) noexcept;
void ReportPm4(std::uint64_t frames) noexcept;

} // namespace BineVkProf
