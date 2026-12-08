// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "shader/v2/ps4_core_proxy.h"

namespace GcnV2::Plan {

struct ReadyNestedSrtSpanRaw {
    uint8_t root = 0;
    uint32_t ptr_offset = 0;
    uint32_t bytes = 0;
};

[[nodiscard]] bool AnalyzeReadyRootSpans(
    const Ps4Abi::IrProgram& program, uint16_t& mask, std::array<uint32_t, 16>& bytes,
    std::string& reason, std::vector<ReadyNestedSrtSpanRaw>* nested_spans = nullptr,
    bool allow_nested = false, bool allow_unbounded = false,
    bool* out_has_unbounded = nullptr);

} // namespace GcnV2::Plan
