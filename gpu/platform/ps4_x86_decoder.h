// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <cstddef>
#include <Zydis/Zydis.h>

#include "platform/ps4_core_api.h"

namespace BinePs4 {

ZyanStatus DecodeX86Instruction(ZydisDecodedInstruction& inst, ZydisDecodedOperand* operands,
                                const u8* code, std::size_t max_len = 15) noexcept;

} // namespace BinePs4
