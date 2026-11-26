// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
#include "platform/ps4_x86_decoder.h"

namespace BinePs4 {

ZyanStatus DecodeX86Instruction(ZydisDecodedInstruction& inst, ZydisDecodedOperand* operands,
                                const u8* code, std::size_t max_len) noexcept {
    static const ZydisDecoder kDecoder = [] {
        ZydisDecoder d{};
        ZydisDecoderInit(&d, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
        return d;
    }();
    return ZydisDecoderDecodeFull(&kDecoder, code, max_len, &inst, operands);
}

} // namespace BinePs4
