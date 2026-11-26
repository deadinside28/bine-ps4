// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "fast_entry_hook.h"

#include "bbport_guest_code_hooks.h"

#include <array>
#include <cstdio>

#include <xbyak/xbyak.h>
#include <Zydis/Zydis.h>

#include "common/decoder.h"

namespace Core {
namespace {

using namespace Xbyak::util;

/// `reg` is a view (r10d, r11b ...) of the 64-bit register `wanted`.
bool ReadsOrWrites(ZydisRegister reg, ZydisRegister wanted) {
    return reg != ZYDIS_REGISTER_NONE &&
           ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg) == wanted;
}

} // namespace

bool FastEntryPrologueSafe(const std::uint8_t* code, std::size_t span) {
    constexpr std::size_t Lookahead = 16;
    // The whole replaced prologue is inspected, not just a few instructions (the signature's hook
    // length bounds it); a branch ends the linear path (WholeAndAbsolute refuses relative branches
    // at install), and a call defines the registers it may clobber.
    constexpr int MaxInstructions = 32;
    ZyanU32 flags_written = 0;
    bool r10_written = false;
    bool r11_written = false;
    std::size_t offset = 0;
    for (int count = 0; count < MaxInstructions && offset < span + Lookahead; ++count) {
        ZydisDecodedInstruction instruction{};
        std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> operands{};
        const auto status = Common::Decoder::Instance()->decodeInstruction(
            instruction, operands.data(), const_cast<std::uint8_t*>(code) + offset,
            span + Lookahead - offset);
        if (!ZYAN_SUCCESS(status) || instruction.length == 0 ||
            instruction.length > span + Lookahead - offset) {
            // The bounded lookahead may end in the middle of an instruction; the replaced
            // prologue itself is whole instructions (the signature gave its length).
            return offset >= span;
        }
        if (instruction.cpu_flags) {
            if (instruction.cpu_flags->tested & ~flags_written) {
                return false; // jcc, cmovcc, setcc, adc, sbb, pushfq, lahf ... on live flags
            }
            flags_written |= instruction.cpu_flags->modified | instruction.cpu_flags->set_0 |
                             instruction.cpu_flags->set_1;
        }
        bool reads_r10 = false;
        bool reads_r11 = false;
        bool writes_r10 = false;
        bool writes_r11 = false;
        for (std::uint8_t i = 0; i < instruction.operand_count; ++i) {
            const auto& operand = operands[i];
            if (operand.type == ZYDIS_OPERAND_TYPE_REGISTER) {
                const bool read = (operand.actions & ZYDIS_OPERAND_ACTION_READ) != 0;
                // Only a write of 32 bits or more replaces the whole register.
                const bool write = (operand.actions & ZYDIS_OPERAND_ACTION_WRITE) != 0 &&
                                   operand.size >= 32;
                reads_r10 |= read && ReadsOrWrites(operand.reg.value, ZYDIS_REGISTER_R10);
                reads_r11 |= read && ReadsOrWrites(operand.reg.value, ZYDIS_REGISTER_R11);
                writes_r10 |= write && ReadsOrWrites(operand.reg.value, ZYDIS_REGISTER_R10);
                writes_r11 |= write && ReadsOrWrites(operand.reg.value, ZYDIS_REGISTER_R11);
            } else if (operand.type == ZYDIS_OPERAND_TYPE_MEMORY) {
                for (const ZydisRegister reg : {operand.mem.base, operand.mem.index}) {
                    reads_r10 |= ReadsOrWrites(reg, ZYDIS_REGISTER_R10);
                    reads_r11 |= ReadsOrWrites(reg, ZYDIS_REGISTER_R11);
                }
            }
        }
        if ((reads_r10 && !r10_written) || (reads_r11 && !r11_written)) {
            return false;
        }
        r10_written |= writes_r10;
        r11_written |= writes_r11;
        const auto category = instruction.meta.category;
        offset += instruction.length;
        if (category == ZYDIS_CATEGORY_CALL) {
            // The callee defines what the ABI lets it clobber, and the re-executed call gives the
            // continuation the same answer.
            flags_written = ~ZyanU32{0};
            r10_written = true;
            r11_written = true;
            continue;
        }
        if (category == ZYDIS_CATEGORY_RET || category == ZYDIS_CATEGORY_UNCOND_BR ||
            category == ZYDIS_CATEGORY_COND_BR) {
            // The linear path ends here; a branch is refused by WholeAndAbsolute at the install,
            // so only the instructions before it can run.
            return true;
        }
    }
    return offset >= span;
}

bool InstallFastGuestEntryHook(void* address, std::span<const std::uint8_t> expected,
                               std::uint64_t tag, FastEntryObserver observer) {
    // 128 bytes of xmm0-7 at the bottom, then the six arguments (the FastEntryArgs the observer
    // sees), then rax. Entry rsp is 8 mod 16 ([rsp] = return address): 184 more keeps the call
    // 16-aligned.
    constexpr int XmmBytes = 8 * 16;
    constexpr int ArgsOffset = XmmBytes;
    constexpr int RaxOffset = ArgsOffset + int(sizeof(FastEntryArgs));
    constexpr int Frame = RaxOffset + 8;
    static_assert(Frame % 16 == 8);
    if (!observer || expected.size() < 5) {
        return false;
    }
    if (!FastEntryPrologueSafe(static_cast<const std::uint8_t*>(address), expected.size())) {
        std::fprintf(stderr, "Fast entry hook at %p: the prologue reads the flags or r10/r11\n",
                     address);
        return false;
    }
    return InstallTrampoline(address, expected, 0, [&](Xbyak::CodeGenerator& t) {
        const auto slot = [](int offset) { return qword[rsp + offset]; };
        // lea, not sub: the flags are not live here, but nothing needs to touch them.
        t.lea(rsp, ptr[rsp - Frame]);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, rdi))), rdi);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, rsi))), rsi);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, rdx))), rdx);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, rcx))), rcx);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, r8))), r8);
        t.mov(slot(ArgsOffset + int(offsetof(FastEntryArgs, r9))), r9);
        t.mov(slot(RaxOffset), rax);
        for (int i = 0; i < 8; ++i) {
            t.movaps(xword[rsp + i * 16], Xbyak::Xmm(i));
        }
        t.mov(rdi, tag);
        t.lea(rsi, ptr[rsp + ArgsOffset]);
        t.mov(rax, reinterpret_cast<std::uint64_t>(observer));
        t.call(rax);
        for (int i = 0; i < 8; ++i) {
            t.movaps(Xbyak::Xmm(i), xword[rsp + i * 16]);
        }
        t.mov(rdi, slot(ArgsOffset + int(offsetof(FastEntryArgs, rdi))));
        t.mov(rsi, slot(ArgsOffset + int(offsetof(FastEntryArgs, rsi))));
        t.mov(rdx, slot(ArgsOffset + int(offsetof(FastEntryArgs, rdx))));
        t.mov(rcx, slot(ArgsOffset + int(offsetof(FastEntryArgs, rcx))));
        t.mov(r8, slot(ArgsOffset + int(offsetof(FastEntryArgs, r8))));
        t.mov(r9, slot(ArgsOffset + int(offsetof(FastEntryArgs, r9))));
        t.mov(rax, slot(RaxOffset));
        t.lea(rsp, ptr[rsp + Frame]);
    });
}

} // namespace Core
