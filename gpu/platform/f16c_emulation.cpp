// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: F16C emulation for CPUs without it (Intel before Haswell, AMD before Bulldozer) and the
// forced path for testing on a CPU that has it. The conversion is scalar and follows the hardware:
// VCVTPS2PH's imm8[2:0] rounding (4 means MXCSR.RC), the NaN quiet bit and payload, overflow to
// infinity or the largest finite value by rounding mode, and VEX's zeroing of the destination's
// upper bits. The trampoline lacks the instruction and runs the following whole instructions.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "platform/f16c_emulation.h"

#include "platform/ps4_core_api.h"
#ifndef BB_F16C_TEST
#include "shim/bbport_guest_code_hooks.h"
#endif

#include <Zydis/Zydis.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <span>
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace Platform {
namespace {

constexpr std::size_t MaxSites = 1024;
constexpr std::size_t MaxSpan = 32;

ZydisDecoder g_decoder;
struct DecoderInit {
    DecoderInit() {
        ZydisDecoderInit(&g_decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    }
} g_decoder_init;

#ifndef BB_F16C_TEST
bool ForceEnabled() {
    static const bool forced = bb_env_on("BB_FORCE_F16C_EMU");
    return forced;
}
#endif

bool IsXmm(ZydisRegister reg) {
    return reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15;
}

bool IsYmm(ZydisRegister reg) {
    return reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15;
}

bool IsVector(ZydisRegister reg) {
    return IsXmm(reg) || IsYmm(reg);
}

unsigned VectorIndex(ZydisRegister reg) {
    return IsYmm(reg) ? unsigned(reg - ZYDIS_REGISTER_YMM0)
                      : unsigned(reg - ZYDIS_REGISTER_XMM0);
}

bool IsGpr32(ZydisRegister reg) {
    return reg >= ZYDIS_REGISTER_EAX && reg <= ZYDIS_REGISTER_R15D;
}

int GprIndex(ZydisRegister reg) {
    switch (reg) {
    case ZYDIS_REGISTER_RAX: case ZYDIS_REGISTER_EAX: return 0;
    case ZYDIS_REGISTER_RCX: case ZYDIS_REGISTER_ECX: return 1;
    case ZYDIS_REGISTER_RDX: case ZYDIS_REGISTER_EDX: return 2;
    case ZYDIS_REGISTER_RBX: case ZYDIS_REGISTER_EBX: return 3;
    case ZYDIS_REGISTER_RSP: case ZYDIS_REGISTER_ESP: return 4;
    case ZYDIS_REGISTER_RBP: case ZYDIS_REGISTER_EBP: return 5;
    case ZYDIS_REGISTER_RSI: case ZYDIS_REGISTER_ESI: return 6;
    case ZYDIS_REGISTER_RDI: case ZYDIS_REGISTER_EDI: return 7;
    case ZYDIS_REGISTER_R8: case ZYDIS_REGISTER_R8D: return 8;
    case ZYDIS_REGISTER_R9: case ZYDIS_REGISTER_R9D: return 9;
    case ZYDIS_REGISTER_R10: case ZYDIS_REGISTER_R10D: return 10;
    case ZYDIS_REGISTER_R11: case ZYDIS_REGISTER_R11D: return 11;
    case ZYDIS_REGISTER_R12: case ZYDIS_REGISTER_R12D: return 12;
    case ZYDIS_REGISTER_R13: case ZYDIS_REGISTER_R13D: return 13;
    case ZYDIS_REGISTER_R14: case ZYDIS_REGISTER_R14D: return 14;
    case ZYDIS_REGISTER_R15: case ZYDIS_REGISTER_R15D: return 15;
    default: return -1;
    }
}

bool ReadGpr(const F16cRegisters& registers, ZydisRegister reg, std::uint64_t* value) {
    const int index = GprIndex(reg);
    if (index < 0) {
        return false;
    }
    *value = registers.gpr[index];
    if (IsGpr32(reg)) {
        *value &= 0xffffffffu;
    }
    return true;
}

bool EffectiveAddress(const F16cRegisters& registers, const ZydisDecodedOperand& operand,
                      std::uintptr_t next_rip, std::uintptr_t* address) {
    if (operand.type != ZYDIS_OPERAND_TYPE_MEMORY ||
        operand.mem.segment == ZYDIS_REGISTER_FS || operand.mem.segment == ZYDIS_REGISTER_GS) {
        return false;
    }
    std::uint64_t value = 0;
    bool address32 = false;
    if (operand.mem.base != ZYDIS_REGISTER_NONE) {
        if (operand.mem.base == ZYDIS_REGISTER_RIP) {
            value = next_rip;
        } else if (operand.mem.base == ZYDIS_REGISTER_EIP) {
            value = next_rip & 0xffffffffu;
            address32 = true;
        } else if (!ReadGpr(registers, operand.mem.base, &value)) {
            return false;
        } else {
            address32 |= IsGpr32(operand.mem.base);
        }
    }
    if (operand.mem.index != ZYDIS_REGISTER_NONE) {
        std::uint64_t index = 0;
        if (!ReadGpr(registers, operand.mem.index, &index)) {
            return false;
        }
        value += index * operand.mem.scale;
        address32 |= IsGpr32(operand.mem.index);
    }
    if (operand.mem.disp.has_displacement) {
        value += std::uint64_t(operand.mem.disp.value);
    }
    if (address32) {
        value &= 0xffffffffu;
    }
    *address = std::uintptr_t(value);
    return true;
}

std::uint32_t HalfToFloat(std::uint16_t value) {
    const std::uint32_t sign = std::uint32_t(value >> 15) << 31;
    const std::uint32_t exponent = (value >> 10) & 0x1f;
    const std::uint32_t mantissa = value & 0x3ff;
    if (exponent == 0) {
        if (mantissa == 0) {
            return sign;
        }
        const unsigned top = 31u - unsigned(__builtin_clz(mantissa));
        const std::uint32_t float_exponent = (103u + top) << 23;
        const std::uint32_t float_mantissa = (mantissa << (23u - top)) & 0x7fffffu;
        return sign | float_exponent | float_mantissa;
    }
    if (exponent == 0x1f) {
        if (mantissa == 0) {
            return sign | 0x7f800000u;
        }
        return sign | 0x7f800000u | (mantissa << 13) | 0x400000u;
    }
    return sign | ((exponent + 112u) << 23) | (mantissa << 13);
}

std::uint16_t OverflowBits(bool negative, unsigned mode) {
    const bool infinity = mode == 0 || (mode == 2 && !negative) || (mode == 1 && negative);
    return std::uint16_t((negative ? 0x8000u : 0) | (infinity ? 0x7c00u : 0x7bffu));
}

bool RoundUp(std::uint32_t quotient, std::uint32_t remainder, unsigned shift, bool negative,
             unsigned mode) {
    if (remainder == 0) {
        return false;
    }
    if (mode == 0) {
        const std::uint32_t half = 1u << (shift - 1);
        return remainder > half || (remainder == half && (quotient & 1));
    }
    if (mode == 1) {
        return negative;
    }
    if (mode == 2) {
        return !negative;
    }
    return false;
}

std::uint16_t FloatToHalf(std::uint32_t bits, unsigned mode) {
    const bool negative = (bits >> 31) != 0;
    const std::uint16_t sign = std::uint16_t(negative ? 0x8000u : 0);
    const std::uint32_t exponent = (bits >> 23) & 0xff;
    const std::uint32_t mantissa = bits & 0x7fffff;
    if (exponent == 0xff) {
        if (mantissa == 0) {
            return sign | 0x7c00u;
        }
        const std::uint32_t payload = (mantissa >> 13) | 0x200u;
        return std::uint16_t(sign | 0x7c00u | (payload & 0x3ffu));
    }
    if (exponent == 0) {
        if (mantissa == 0) {
            return sign;
        }
        // Every float32 subnormal is far below the smallest float16 subnormal. Directed
        // rounding may still produce the smallest one.
        if ((mode == 2 && !negative) || (mode == 1 && negative)) {
            return std::uint16_t(sign | 1u);
        }
        return sign;
    }

    const int unbiased = int(exponent) - 127;
    const std::uint32_t full = 0x800000u | mantissa;
    if (unbiased >= -14) {
        std::uint32_t quotient = full >> 13;
        const std::uint32_t remainder = full & 0x1fffu;
        if (RoundUp(quotient, remainder, 13, negative, mode)) {
            ++quotient;
        }
        int half_exponent = unbiased + 15;
        if (quotient == 2048) {
            quotient = 1024;
            ++half_exponent;
        }
        if (half_exponent > 30) {
            return OverflowBits(negative, mode);
        }
        return std::uint16_t(sign | (std::uint16_t(half_exponent) << 10) |
                             (quotient & 0x3ffu));
    }

    // float16 subnormal: the value is full * 2^(unbiased - 23), the unit is 2^-24.
    const int shift = -unbiased - 1;
    std::uint32_t quotient = 0;
    if (shift < 32) {
        quotient = full >> shift;
        const std::uint32_t remainder = full & ((std::uint32_t(1) << shift) - 1);
        if (RoundUp(quotient, remainder, unsigned(shift), negative, mode)) {
            ++quotient;
        }
    } else if ((mode == 2 && !negative) || (mode == 1 && negative)) {
        quotient = 1;
    }
    // quotient == 1024 is the smallest normal: exponent 1, mantissa 0.
    return std::uint16_t(sign | (quotient & 0x7ffu));
}

bool EmulatePh2ps(const ZydisDecodedInstruction& instruction,
                  const ZydisDecodedOperand* operands, std::uintptr_t rip,
                  F16cRegisters* registers) {
    if (instruction.operand_count_visible != 2 ||
        operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER || !IsVector(operands[0].reg.value)) {
        return false;
    }
    const bool wide = IsYmm(operands[0].reg.value);
    const unsigned count = wide ? 8 : 4;
    std::uint16_t halfs[8] = {};
    if (operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
        if (!IsXmm(operands[1].reg.value)) {
            return false;
        }
        std::memcpy(halfs, registers->ymm[VectorIndex(operands[1].reg.value)], count * 2);
    } else if (operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
        std::uintptr_t address = 0;
        if (!EffectiveAddress(*registers, operands[1], rip + instruction.length, &address)) {
            return false;
        }
        std::memcpy(halfs, reinterpret_cast<const void*>(address), count * 2);
    } else {
        return false;
    }
    std::uint8_t output[32] = {};
    for (unsigned i = 0; i < count; ++i) {
        const std::uint32_t value = HalfToFloat(halfs[i]);
        std::memcpy(output + i * 4, &value, sizeof(value));
    }
    std::uint8_t* destination = registers->ymm[VectorIndex(operands[0].reg.value)];
    std::memset(destination, 0, 32);
    std::memcpy(destination, output, wide ? 32 : 16);
    return true;
}

bool EmulatePs2ph(const ZydisDecodedInstruction& instruction,
                  const ZydisDecodedOperand* operands, std::uintptr_t rip,
                  F16cRegisters* registers) {
    if (instruction.operand_count_visible != 3 ||
        operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER || !IsVector(operands[1].reg.value) ||
        operands[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
        (operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER &&
         operands[0].type != ZYDIS_OPERAND_TYPE_MEMORY)) {
        return false;
    }
    const bool wide = IsYmm(operands[1].reg.value);
    const unsigned count = wide ? 8 : 4;
    const unsigned immediate = unsigned(operands[2].imm.value.u & 0xffu);
    unsigned mode = immediate & 7u;
    if (mode == 4) {
        mode = (registers->mxcsr >> 13) & 3u;
    } else if (mode > 4) {
        mode = 0;
    }
    std::uint32_t floats[8] = {};
    std::memcpy(floats, registers->ymm[VectorIndex(operands[1].reg.value)], count * 4);
    std::uint16_t halfs[8] = {};
    for (unsigned i = 0; i < count; ++i) {
        halfs[i] = FloatToHalf(floats[i], mode);
    }
    if (operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
        if (!IsXmm(operands[0].reg.value)) {
            return false;
        }
        // VEX.128/256 both clear the destination's upper bits; the XMM form also clears the
        // upper 64 bits of the low 128 bits.
        std::uint8_t output[32] = {};
        std::memcpy(output, halfs, count * 2);
        std::memcpy(registers->ymm[VectorIndex(operands[0].reg.value)], output, 32);
    } else {
        std::uintptr_t address = 0;
        if (!EffectiveAddress(*registers, operands[0], rip + instruction.length, &address)) {
            return false;
        }
        std::memcpy(reinterpret_cast<void*>(address), halfs, count * 2);
    }
    return true;
}

#ifndef BB_F16C_TEST
bool CanEmulate(const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands) {
    if (instruction.mnemonic == ZYDIS_MNEMONIC_VCVTPH2PS) {
        if (instruction.operand_count_visible != 2 ||
            operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            !IsVector(operands[0].reg.value)) {
            return false;
        }
        if (operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            return IsXmm(operands[1].reg.value);
        }
        return operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY &&
               operands[1].mem.segment != ZYDIS_REGISTER_FS &&
               operands[1].mem.segment != ZYDIS_REGISTER_GS;
    }
    if (instruction.mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH) {
        if (instruction.operand_count_visible != 3 ||
            operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            !IsVector(operands[1].reg.value) ||
            operands[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            return false;
        }
        if (operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            return IsXmm(operands[0].reg.value);
        }
        return operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY &&
               operands[0].mem.segment != ZYDIS_REGISTER_FS &&
               operands[0].mem.segment != ZYDIS_REGISTER_GS;
    }
    return false;
}

bool IsF16c(ZydisMnemonic mnemonic) {
    return mnemonic == ZYDIS_MNEMONIC_VCVTPH2PS || mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH;
}

bool Absolute(const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands) {
    for (std::uint8_t i = 0; i < instruction.operand_count; ++i) {
        if (operands[i].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && operands[i].imm.is_relative) {
            return false;
        }
        if (operands[i].type == ZYDIS_OPERAND_TYPE_MEMORY &&
            (operands[i].mem.base == ZYDIS_REGISTER_RIP ||
             operands[i].mem.base == ZYDIS_REGISTER_EIP)) {
            return false;
        }
    }
    return true;
}

struct TrampolineSite {
    std::uintptr_t address = 0;
    std::uint8_t bytes[15] = {};
    std::uint8_t length = 0;
    std::atomic<std::uint64_t> count{0};
};

TrampolineSite g_sites[MaxSites];
std::atomic<std::size_t> g_site_count{0};
std::atomic<std::uint64_t> g_total{0};
std::atomic<unsigned> g_failures{0};

void CopyToRegisters(const Core::GuestRegisterSnapshot* snapshot, F16cRegisters* registers) {
    registers->gpr[0] = snapshot->rax;
    registers->gpr[1] = snapshot->rcx;
    registers->gpr[2] = snapshot->rdx;
    registers->gpr[3] = snapshot->rbx;
    registers->gpr[4] = snapshot->rsp;
    registers->gpr[5] = snapshot->rbp;
    registers->gpr[6] = snapshot->rsi;
    registers->gpr[7] = snapshot->rdi;
    registers->gpr[8] = snapshot->r8;
    registers->gpr[9] = snapshot->r9;
    registers->gpr[10] = snapshot->r10;
    registers->gpr[11] = snapshot->r11;
    registers->gpr[12] = snapshot->r12;
    registers->gpr[13] = snapshot->r13;
    registers->gpr[14] = snapshot->r14;
    registers->gpr[15] = snapshot->r15;
    std::memcpy(registers->ymm, snapshot->ymm.data(), sizeof(registers->ymm));
    registers->mxcsr = snapshot->mxcsr;
}

void __attribute__((sysv_abi)) F16cHook(std::uint64_t tag, const Core::GuestRegisterSnapshot* snapshot) {
    if (tag >= MaxSites) {
        return;
    }
    F16cRegisters registers{};
    CopyToRegisters(snapshot, &registers);
    TrampolineSite& site = g_sites[tag];
    if (!EmulateF16cInstruction(site.bytes, site.length, site.address, &registers)) {
        if (g_failures.fetch_add(1, std::memory_order_relaxed) < 4) {
            std::fprintf(stderr, "F16C: cannot emulate site %#llx (%u bytes)\n",
                         static_cast<unsigned long long>(site.address), site.length);
        }
        return;
    }
    auto* writable = const_cast<Core::GuestRegisterSnapshot*>(snapshot);
    std::memcpy(writable->ymm.data(), registers.ymm, sizeof(registers.ymm));
    writable->mxcsr = registers.mxcsr;
    site.count.fetch_add(1, std::memory_order_relaxed);
    g_total.fetch_add(1, std::memory_order_relaxed);
}
#endif

} // namespace

bool F16cSupported() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) {
        return false;
    }
    return (c & bit_F16C) != 0;
}

bool EmulateF16cInstruction(const std::uint8_t* code, std::size_t size, std::uintptr_t rip,
                            F16cRegisters* registers) {
    if (!code || !registers || size == 0) {
        return false;
    }
    ZydisDecodedInstruction instruction{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    const ZyanStatus status = ZydisDecoderDecodeFull(&g_decoder, code, size, &instruction, operands);
    if (!ZYAN_SUCCESS(status) || instruction.length == 0 || instruction.length > size) {
        return false;
    }
    switch (instruction.mnemonic) {
    case ZYDIS_MNEMONIC_VCVTPH2PS: return EmulatePh2ps(instruction, operands, rip, registers);
    case ZYDIS_MNEMONIC_VCVTPS2PH: return EmulatePs2ph(instruction, operands, rip, registers);
    default: return false;
    }
}

#ifndef BB_F16C_TEST
F16cPatchResult PatchF16cSites(std::uint8_t* code, std::uint64_t size) {
    F16cPatchResult result;
    const bool install = !F16cSupported() || ForceEnabled();
    std::uint64_t offset = 0;
    while (offset < size) {
        ZydisDecodedInstruction instruction{};
        ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
        const ZyanStatus status =
            ZydisDecoderDecodeFull(&g_decoder, code + offset, size - offset, &instruction, operands);
        if (!ZYAN_SUCCESS(status) || instruction.length == 0) {
            ++offset;
            continue;
        }
        if (!IsF16c(instruction.mnemonic)) {
            offset += instruction.length;
            continue;
        }
        ++result.sites;
        if (!install) {
            offset += instruction.length;
            continue;
        }
        if (!CanEmulate(instruction, operands)) {
            ++result.unhookable;
            offset += instruction.length;
            continue;
        }

        std::size_t span = instruction.length;
        bool absolute = true;
        if (span < 5) {
            std::uint64_t next_offset = offset + instruction.length;
            while (span < 5 && next_offset < size) {
                ZydisDecodedInstruction next{};
                ZydisDecodedOperand next_operands[ZYDIS_MAX_OPERAND_COUNT]{};
                const ZyanStatus next_status = ZydisDecoderDecodeFull(
                    &g_decoder, code + next_offset, size - next_offset, &next, next_operands);
                if (!ZYAN_SUCCESS(next_status) || next.length == 0 ||
                    next.length > MaxSpan - span || IsF16c(next.mnemonic) ||
                    next.mnemonic == ZYDIS_MNEMONIC_EXTRQ ||
                    next.mnemonic == ZYDIS_MNEMONIC_INSERTQ ||
                    next.mnemonic == ZYDIS_MNEMONIC_MOVNTSD ||
                    next.mnemonic == ZYDIS_MNEMONIC_MOVNTSS ||
                    !Absolute(next, next_operands)) {
                    absolute = false;
                    break;
                }
                span += next.length;
                next_offset += next.length;
            }
        }
        const std::size_t slot = g_site_count.load(std::memory_order_relaxed);
        if (!absolute || span < 5 || span > MaxSpan || slot >= MaxSites) {
            ++result.unhookable;
            offset += instruction.length;
            continue;
        }
        std::uint8_t expected[MaxSpan] = {};
        std::memcpy(expected, code + offset, span);
        TrampolineSite& site = g_sites[slot];
        site.address = std::uintptr_t(code + offset);
        site.length = instruction.length;
        std::memcpy(site.bytes, code + offset, instruction.length);
        site.count.store(0, std::memory_order_relaxed);
        if (Core::InstallGuestCodeHook(
                code + offset, std::span<const std::uint8_t>(expected, span), slot, F16cHook,
                nullptr, instruction.length)) {
            g_site_count.store(slot + 1, std::memory_order_release);
            ++result.installed;
            offset += span;
            continue;
        }
        ++result.unhookable;
        offset += instruction.length;
    }
    if (install && result.installed) {
        std::fprintf(stderr, "F16C: %llu sites, %llu use the fast trampoline, %llu stay native\n",
                     static_cast<unsigned long long>(result.sites),
                     static_cast<unsigned long long>(result.installed),
                     static_cast<unsigned long long>(result.unhookable));
    }
    return result;
}

void ReportF16cStats() {
    const std::uint64_t total = g_total.load(std::memory_order_relaxed);
    const std::size_t count = g_site_count.load(std::memory_order_acquire);
    const unsigned failures = g_failures.load(std::memory_order_relaxed);
    std::fprintf(stderr, "F16C: %llu trampoline executions, %zu sites, %u failures\n",
                 static_cast<unsigned long long>(total), count, failures);
    std::fflush(stderr);
}
#endif

} // namespace Platform
