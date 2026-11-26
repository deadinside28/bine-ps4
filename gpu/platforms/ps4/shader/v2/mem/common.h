// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 4: operand helpers shared by the memory emitters. A resource
// descriptor is a group of consecutive scalar registers; the helpers read each dword as an
// ordinary b32 value so the SSA builder keeps the descriptor's provenance.
#pragma once

#include <string_view>
#include <vector>

#include "shader/v2/ir/emitter.h"

namespace GcnV2::Ir {

/// DS element size in bytes. The decoder leaves `size` at zero for the PS4 B96/B128 forms, so
/// the mnemonic is the remaining source of truth.
[[nodiscard]] constexpr u32 DsElementBytes(std::string_view name, u8 size) noexcept {
    if (size != 0) {
        return size;
    }
    if (name.find("B128") != std::string_view::npos) {
        return 16;
    }
    if (name.find("B96") != std::string_view::npos) {
        return 12;
    }
    if (name.find("B64") != std::string_view::npos) {
        return 8;
    }
    if (name.find("B32") != std::string_view::npos) {
        return 4;
    }
    if (name.find("B16") != std::string_view::npos) {
        return 2;
    }
    if (name.find("B8") != std::string_view::npos) {
        return 1;
    }
    return 0;
}

/// One scalar register dword (an undefined register reads as the shared Undef value).
u32 ReadSgprDword(Emitter& emitter, u32 code);

/// A 64-bit scalar pair, assembled as Make64(lo, hi).
u32 ReadSgprPair(Emitter& emitter, u32 code);

/// One vector register dword.
u32 ReadVgprDword(Emitter& emitter, u32 code);

/// Appends `count` consecutive SGPR dwords starting at `base`.
void AppendSgprDwords(Emitter& emitter, std::vector<u32>& args, u32 base, u32 count);

} // namespace GcnV2::Ir
