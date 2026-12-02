// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "fast_entry_hook.h"

#include "bbport_guest_code_hooks.h"

#include <array>
#include <cstdio>

#include <xbyak/xbyak.h>
#include <Zydis/Zydis.h>

#include "platform/ps4_x86_decoder.h"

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
        const auto status = BinePs4::DecodeX86Instruction(
            instruction, operands.data(), code + offset, span + Lookahead - offset);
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
            const auto& op = operands[i];
            if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) {
                if (ReadsOrWrites(op.mem.base, ZYDIS_REGISTER_R10) ||
                    ReadsOrWrites(op.mem.index, ZYDIS_REGISTER_R10)) {
                    reads_r10 = true;
                }
                if (ReadsOrWrites(op.mem.base, ZYDIS_REGISTER_R11) ||
                    ReadsOrWrites(op.mem.index, ZYDIS_REGISTER_R11)) {
                    reads_r11 = true;
                }
            } else if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) {
                const bool is_read = (op.actions & ZYDIS_OPERAND_ACTION_READ) != 0;
                // Only a write of 32 bits or more replaces the whole register.
                const bool is_full_write =
                    (op.actions & ZYDIS_OPERAND_ACTION_WRITE) != 0 && op.size >= 32;
                if (ReadsOrWrites(op.reg.value, ZYDIS_REGISTER_R10)) {
                    reads_r10 |= is_read;
                    writes_r10 |= is_full_write;
                }
                if (ReadsOrWrites(op.reg.value, ZYDIS_REGISTER_R11)) {
                    reads_r11 |= is_read;
                    writes_r11 |= is_full_write;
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
        if (category == ZYDIS_CATEGORY_COND_BR || category == ZYDIS_CATEGORY_UNCOND_BR ||
            category == ZYDIS_CATEGORY_RET) {
            // The linear path ends here; a branch is refused by WholeAndAbsolute at the install,
            // so only the instructions before it can run.
            return true;
        }
    }
    return span <= offset;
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
        const std::array<std::pair<Xbyak::Reg64, int>, 7> saved_regs{{
            {rdi, ArgsOffset + int(offsetof(FastEntryArgs, rdi))},
            {rsi, ArgsOffset + int(offsetof(FastEntryArgs, rsi))},
            {rdx, ArgsOffset + int(offsetof(FastEntryArgs, rdx))},
            {rcx, ArgsOffset + int(offsetof(FastEntryArgs, rcx))},
            {r8, ArgsOffset + int(offsetof(FastEntryArgs, r8))},
            {r9, ArgsOffset + int(offsetof(FastEntryArgs, r9))},
            {rax, RaxOffset},
        }};
        // lea, not sub: the flags are not live here, but nothing needs to touch them.
        t.lea(rsp, ptr[rsp - Frame]);
        for (const auto& [reg, off] : saved_regs) {
            t.mov(qword[rsp + off], reg);
        }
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
        for (const auto& [reg, off] : saved_regs) {
            t.mov(reg, qword[rsp + off]);
        }
        t.lea(rsp, ptr[rsp + Frame]);
    });
}

bool InstallFastGuestReplaceHook(void* address, std::span<const std::uint8_t> expected,
                                 std::uint64_t tag, FastEntryReplacer replacer) {
    // Identical frame layout to InstallFastGuestEntryHook so FastXmmU32(args, idx) works unchanged:
    // [rsp + 0 .. 127] = xmm0-7, [rsp + 128 .. 175] = FastEntryArgs (rdi..r9), [rsp + 176] = rax.
    constexpr int XmmBytes = 8 * 16;
    constexpr int ArgsOffset = XmmBytes;
    constexpr int RaxOffset = ArgsOffset + int(sizeof(FastEntryArgs));
    constexpr int Frame = RaxOffset + 8;
    static_assert(Frame % 16 == 8);
    if (!replacer || expected.size() < 5) {
        return false;
    }
    // The replacer may dynamically return skip_orig == 0 (e.g. CommandBuffer overflow needing
    // guest m_callback), which falls through into the relocated original prologue.
    if (!FastEntryPrologueSafe(static_cast<const std::uint8_t*>(address), expected.size())) {
        std::fprintf(stderr, "Fast replace hook at %p: the prologue reads the flags or r10/r11\n",
                     address);
        return false;
    }
    return InstallTrampoline(address, expected, 0, [&](Xbyak::CodeGenerator& t) {
        const std::array<std::pair<Xbyak::Reg64, int>, 7> saved_regs{{
            {rdi, ArgsOffset + int(offsetof(FastEntryArgs, rdi))},
            {rsi, ArgsOffset + int(offsetof(FastEntryArgs, rsi))},
            {rdx, ArgsOffset + int(offsetof(FastEntryArgs, rdx))},
            {rcx, ArgsOffset + int(offsetof(FastEntryArgs, rcx))},
            {r8, ArgsOffset + int(offsetof(FastEntryArgs, r8))},
            {r9, ArgsOffset + int(offsetof(FastEntryArgs, r9))},
            {rax, RaxOffset},
        }};
        t.lea(rsp, ptr[rsp - Frame]);
        for (const auto& [reg, off] : saved_regs) {
            t.mov(qword[rsp + off], reg);
        }
        for (int i = 0; i < 8; ++i) {
            t.movaps(xword[rsp + i * 16], Xbyak::Xmm(i));
        }
        t.mov(rdi, tag);
        t.lea(rsi, ptr[rsp + ArgsOffset]);
        t.mov(rax, reinterpret_cast<std::uint64_t>(replacer));
        t.call(rax);
        // System V ABI: FastReplaceOutcome returned in (rax = ret_rax, rdx = skip_orig).
        for (int i = 0; i < 8; ++i) {
            t.movaps(Xbyak::Xmm(i), xword[rsp + i * 16]);
        }
        Xbyak::Label run_original;
        t.test(rdx, rdx);
        t.jz(run_original);
        // Fast replace path (skip_orig != 0): return ret_rax directly to guest caller.
        t.lea(rsp, ptr[rsp + Frame]);
        t.ret();
        // Fallback path (skip_orig == 0): restore entry GPRs and fall through into original code.
        t.L(run_original);
        for (const auto& [reg, off] : saved_regs) {
            t.mov(reg, qword[rsp + off]);
        }
        t.lea(rsp, ptr[rsp + Frame]);
    });
}

} // namespace Core
