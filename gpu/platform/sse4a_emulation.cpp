// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: SSE4a emulation for CPUs without it (Intel) and the forced path for testing on AMD.
// At load a site becomes a jump to a trampoline (the hook outside this file) that calls the
// callback below with the saved registers; sites that cannot be hooked fall back to the SIGILL
// handler. The operation follows AMD's instruction descriptions: EXTRQ's register control is in
// the source's low quadword (length bits 5:0, index bits 13:8); INSERTQ's is in the source's high
// quadword (length byte 8 bits 5:0, index byte 9 bits 5:0), the low quadword carrying the bits to
// insert. A length of 0 means 64. Bits that do not fit are dropped, and the destination's upper
// quadword is cleared, as AMD's implementations do (measured on Zen 3; see the test).

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "platform/sse4a_emulation.h"

#include "platform/ps4_core_api.h"
#ifndef BB_SSE4A_TEST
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

#include <sys/ucontext.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace Platform {
namespace {

constexpr std::size_t MaxSites = 1024;

struct Site {
    std::uintptr_t address = 0;
    std::uint8_t bytes[15] = {};
    std::uint8_t length = 0;
    std::atomic<std::uint64_t> count{0};
};

Site g_sites[MaxSites];
std::atomic<std::size_t> g_site_count{0};
std::atomic<std::uint64_t> g_total{0};
std::atomic<std::size_t> g_hook_count{0};
std::atomic<std::uint64_t> g_hook_total{0};
std::atomic<unsigned> g_patch_failures{0};

ZydisDecoder g_decoder;
struct DecoderInit {
    DecoderInit() {
        ZydisDecoderInit(&g_decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    }
} g_decoder_init;

bool ForceEnabled() {
    static const bool forced = bb_env_on("BB_FORCE_SSE4A_EMU");
    return forced;
}

bool IsXmm(ZydisRegister reg) {
    return reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15;
}

bool ReadGpr(ucontext_t* uc, ZydisRegister reg, std::uint64_t* value) {
    const greg_t* g = uc->uc_mcontext.gregs;
    switch (reg) {
    case ZYDIS_REGISTER_RAX: *value = std::uint64_t(g[REG_RAX]); return true;
    case ZYDIS_REGISTER_RBX: *value = std::uint64_t(g[REG_RBX]); return true;
    case ZYDIS_REGISTER_RCX: *value = std::uint64_t(g[REG_RCX]); return true;
    case ZYDIS_REGISTER_RDX: *value = std::uint64_t(g[REG_RDX]); return true;
    case ZYDIS_REGISTER_RSI: *value = std::uint64_t(g[REG_RSI]); return true;
    case ZYDIS_REGISTER_RDI: *value = std::uint64_t(g[REG_RDI]); return true;
    case ZYDIS_REGISTER_RBP: *value = std::uint64_t(g[REG_RBP]); return true;
    case ZYDIS_REGISTER_RSP: *value = std::uint64_t(g[REG_RSP]); return true;
    case ZYDIS_REGISTER_R8: *value = std::uint64_t(g[REG_R8]); return true;
    case ZYDIS_REGISTER_R9: *value = std::uint64_t(g[REG_R9]); return true;
    case ZYDIS_REGISTER_R10: *value = std::uint64_t(g[REG_R10]); return true;
    case ZYDIS_REGISTER_R11: *value = std::uint64_t(g[REG_R11]); return true;
    case ZYDIS_REGISTER_R12: *value = std::uint64_t(g[REG_R12]); return true;
    case ZYDIS_REGISTER_R13: *value = std::uint64_t(g[REG_R13]); return true;
    case ZYDIS_REGISTER_R14: *value = std::uint64_t(g[REG_R14]); return true;
    case ZYDIS_REGISTER_R15: *value = std::uint64_t(g[REG_R15]); return true;
    default: return false;
    }
}

#ifndef _WIN32
bool ReadXmm(ucontext_t* uc, ZydisRegister reg, std::uint64_t* value) {
    if (!IsXmm(reg) || !uc->uc_mcontext.fpregs) {
        return false;
    }
    const unsigned index = unsigned(reg - ZYDIS_REGISTER_XMM0);
    std::memcpy(value, uc->uc_mcontext.fpregs->_xmm[index].element, 16);
    return true;
}

bool WriteXmm(ucontext_t* uc, ZydisRegister reg, const std::uint64_t* value) {
    if (!IsXmm(reg) || !uc->uc_mcontext.fpregs) {
        return false;
    }
    const unsigned index = unsigned(reg - ZYDIS_REGISTER_XMM0);
    std::memcpy(uc->uc_mcontext.fpregs->_xmm[index].element, value, 16);
    return true;
}

bool EffectiveAddress(ucontext_t* uc, const ZydisDecodedOperand& operand,
                      std::uintptr_t next_rip, std::uintptr_t* address) {
    /* In 64-bit mode DS/ES/SS have a zero base; an FS/GS override does not, and its base is not
     * in this context: leave those instructions to the fatal fault path. */
    if (operand.type != ZYDIS_OPERAND_TYPE_MEMORY ||
        operand.mem.segment == ZYDIS_REGISTER_FS || operand.mem.segment == ZYDIS_REGISTER_GS) {
        return false;
    }
    std::uint64_t value = 0;
    if (operand.mem.base != ZYDIS_REGISTER_NONE) {
        if (operand.mem.base == ZYDIS_REGISTER_RIP) {
            value = next_rip;
        } else if (!ReadGpr(uc, operand.mem.base, &value)) {
            return false;
        }
    }
    if (operand.mem.index != ZYDIS_REGISTER_NONE) {
        std::uint64_t index = 0;
        if (!ReadGpr(uc, operand.mem.index, &index)) {
            return false;
        }
        value += index * operand.mem.scale;
    }
    if (operand.mem.disp.has_displacement) {
        value += std::uint64_t(operand.mem.disp.value);
    }
    *address = std::uintptr_t(value);
    return true;
}
#endif

bool Field(std::uint64_t length_bits, std::uint64_t index_bits, std::uint64_t* length,
           std::uint64_t* index) {
    *length = length_bits & 63;
    *index = index_bits & 63;
    return true;
}

void ExtractField(std::uint64_t* low, std::uint64_t* high, std::uint64_t length,
                  std::uint64_t index) {
    const std::uint64_t bits = length ? length : 64;
    const std::uint64_t mask = bits == 64 ? ~std::uint64_t(0) : ((std::uint64_t(1) << bits) - 1);
    *low = (*low >> index) & mask;
    *high = 0;
}

void InsertField(std::uint64_t* low, std::uint64_t* high, const std::uint64_t* source,
                 std::uint64_t length, std::uint64_t index) {
    const std::uint64_t bits = length ? length : 64;
    const std::uint64_t mask = bits == 64 ? ~std::uint64_t(0) : ((std::uint64_t(1) << bits) - 1);
    const std::uint64_t insert = source[0] & mask;
    const std::uint64_t clear = mask << index;
    *low = (*low & ~clear) | (insert << index);
    *high = 0;
}

#ifndef _WIN32
bool EmulateExtrq(ucontext_t* uc, const ZydisDecodedInstruction& instruction,
                  const ZydisDecodedOperand* operands) {
    if (instruction.operand_count_visible != 2 && instruction.operand_count_visible != 3) {
        return false;
    }
    if (operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !IsXmm(operands[0].reg.value)) {
        return false;
    }
    std::uint64_t destination[2];
    if (!ReadXmm(uc, operands[0].reg.value, destination)) {
        return false;
    }
    std::uint64_t length = 0, index = 0;
    if (instruction.operand_count_visible == 3) {
        if (operands[1].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            operands[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            return false;
        }
        Field(operands[1].imm.value.u, operands[2].imm.value.u, &length, &index);
    } else {
        if (operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            !IsXmm(operands[1].reg.value)) {
            return false;
        }
        std::uint64_t control[2];
        if (!ReadXmm(uc, operands[1].reg.value, control)) {
            return false;
        }
        Field(control[0], control[0] >> 8, &length, &index);
    }
    ExtractField(&destination[0], &destination[1], length, index);
    return WriteXmm(uc, operands[0].reg.value, destination);
}

bool EmulateInsertq(ucontext_t* uc, const ZydisDecodedInstruction& instruction,
                    const ZydisDecodedOperand* operands) {
    if (instruction.operand_count_visible != 2 && instruction.operand_count_visible != 4) {
        return false;
    }
    if (operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !IsXmm(operands[0].reg.value) || !IsXmm(operands[1].reg.value)) {
        return false;
    }
    std::uint64_t destination[2], source[2];
    if (!ReadXmm(uc, operands[0].reg.value, destination) ||
        !ReadXmm(uc, operands[1].reg.value, source)) {
        return false;
    }
    std::uint64_t length = 0, index = 0;
    if (instruction.operand_count_visible == 4) {
        if (operands[2].type != ZYDIS_OPERAND_TYPE_IMMEDIATE ||
            operands[3].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            return false;
        }
        Field(operands[2].imm.value.u, operands[3].imm.value.u, &length, &index);
    } else {
        Field(source[1], source[1] >> 8, &length, &index);
    }
    InsertField(&destination[0], &destination[1], source, length, index);
    return WriteXmm(uc, operands[0].reg.value, destination);
}

bool EmulateMovnt(ucontext_t* uc, const ZydisDecodedInstruction& instruction,
                  const ZydisDecodedOperand* operands) {
    if (operands[0].type != ZYDIS_OPERAND_TYPE_MEMORY ||
        operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !IsXmm(operands[1].reg.value)) {
        return false;
    }
    const std::uintptr_t next_rip =
        std::uintptr_t(uc->uc_mcontext.gregs[REG_RIP]) + instruction.length;
    std::uintptr_t address = 0;
    if (!EffectiveAddress(uc, operands[0], next_rip, &address)) {
        return false;
    }
    std::uint64_t source[2];
    if (!ReadXmm(uc, operands[1].reg.value, source)) {
        return false;
    }
    if (instruction.mnemonic == ZYDIS_MNEMONIC_MOVNTSD) {
        std::memcpy(reinterpret_cast<void*>(address), &source[0], sizeof(source[0]));
    } else {
        const std::uint32_t value = std::uint32_t(source[0]);
        std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
    }
    return true;
}
#endif

[[maybe_unused]] bool IsSse4a(ZydisMnemonic mnemonic) {
    return mnemonic == ZYDIS_MNEMONIC_EXTRQ || mnemonic == ZYDIS_MNEMONIC_INSERTQ ||
           mnemonic == ZYDIS_MNEMONIC_MOVNTSD || mnemonic == ZYDIS_MNEMONIC_MOVNTSS;
}

#ifndef BB_SSE4A_TEST
struct HookSite {
    std::uint8_t kind = 0; // 0 EXTRQ reg, 1 EXTRQ imm, 2 INSERTQ reg, 3 INSERTQ imm
    std::uint8_t destination = 0;
    std::uint8_t source = 0;
    std::uint8_t length = 0;
    std::uint8_t index = 0;
};

HookSite g_hook_sites[MaxSites];

void __attribute__((sysv_abi)) Sse4aHook(std::uint64_t tag, const Core::GuestRegisterSnapshot* registers) {
    if (tag >= MaxSites) {
        return;
    }
    auto* snapshot = const_cast<Core::GuestRegisterSnapshot*>(registers);
    const HookSite& site = g_hook_sites[tag];
    std::uint64_t destination[2] = {};
    std::memcpy(destination, snapshot->ymm[site.destination].data(), 16);
    std::uint64_t source[2] = {};
    // EXTRQ imm (kind 1) takes its length and index from the immediates; every other form reads
    // them (EXTRQ reg) or the bits to insert (INSERTQ reg/imm) from the source register.
    if (site.kind != 1) {
        std::memcpy(source, snapshot->ymm[site.source].data(), 16);
    }
    std::uint64_t length = site.length, index = site.index;
    switch (site.kind) {
    case 0:
        length = source[0] & 63;
        index = (source[0] >> 8) & 63;
        ExtractField(&destination[0], &destination[1], length, index);
        break;
    case 1:
        ExtractField(&destination[0], &destination[1], length, index);
        break;
    case 2:
        length = source[1] & 63;
        index = (source[1] >> 8) & 63;
        InsertField(&destination[0], &destination[1], source, length, index);
        break;
    case 3:
        InsertField(&destination[0], &destination[1], source, length, index);
        break;
    default:
        return;
    }
    // The low 16 bytes are XMM; the YMM upper half stays as the legacy instruction leaves it.
    std::memcpy(snapshot->ymm[site.destination].data(), destination, 16);
    g_hook_total.fetch_add(1, std::memory_order_relaxed);
}

bool Absolute(ZydisDecodedInstruction& instruction, ZydisDecodedOperand* operands) {
    for (std::uint8_t i = 0; i < instruction.operand_count; ++i) {
        if (operands[i].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
            operands[i].imm.is_relative) {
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

bool HookDescriptor(ZydisMnemonic mnemonic, const ZydisDecodedOperand* operands,
                    HookSite* site) {
    if (operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        !IsXmm(operands[0].reg.value)) {
        return false;
    }
    site->destination = std::uint8_t(operands[0].reg.value - ZYDIS_REGISTER_XMM0);
    if (mnemonic == ZYDIS_MNEMONIC_EXTRQ) {
        if (operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
            operands[2].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            site->kind = 1;
            site->length = std::uint8_t(operands[1].imm.value.u & 63);
            site->index = std::uint8_t(operands[2].imm.value.u & 63);
            return true;
        }
        if (operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER &&
            IsXmm(operands[1].reg.value)) {
            site->kind = 0;
            site->source = std::uint8_t(operands[1].reg.value - ZYDIS_REGISTER_XMM0);
            return true;
        }
        return false;
    }
    if (mnemonic != ZYDIS_MNEMONIC_INSERTQ ||
        operands[1].type != ZYDIS_OPERAND_TYPE_REGISTER || !IsXmm(operands[1].reg.value)) {
        return false;
    }
    site->source = std::uint8_t(operands[1].reg.value - ZYDIS_REGISTER_XMM0);
    if (operands[2].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
        operands[3].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        site->kind = 3;
        site->length = std::uint8_t(operands[2].imm.value.u & 63);
        site->index = std::uint8_t(operands[3].imm.value.u & 63);
    } else {
        site->kind = 2;
    }
    return true;
}
#endif

bool PatchSite(std::uint8_t* code, std::size_t length) {
#ifndef _WIN32
    const long page = sysconf(_SC_PAGESIZE);
    const std::uintptr_t first =
        std::uintptr_t(code) & ~std::uintptr_t(page - 1);
    const std::size_t span = std::uintptr_t(code + length) - first;
    if (mprotect(reinterpret_cast<void*>(first), span, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        return false;
    }
    code[0] = 0x0f;
    code[1] = 0x0b; // ud2
    std::memset(code + 2, 0x90, length - 2);
    return true;
#else
    (void)code;
    (void)length;
    return false;
#endif
}

} // namespace

#ifndef BB_SSE4A_TEST
void InstallSse4aSites(std::uint8_t* code, std::uint64_t size) {
    if (Sse4aSupported() && !ForceEnabled()) {
        return;
    }
    std::uint64_t offset = 0;
    std::size_t installed = 0;
    while (offset < size) {
        ZydisDecodedInstruction instruction{};
        ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
        const ZyanStatus status = ZydisDecoderDecodeFull(
            &g_decoder, code + offset, size - offset, &instruction, operands);
        if (!ZYAN_SUCCESS(status) || instruction.length == 0) {
            ++offset;
            continue;
        }
        if ((instruction.mnemonic != ZYDIS_MNEMONIC_EXTRQ &&
             instruction.mnemonic != ZYDIS_MNEMONIC_INSERTQ)) {
            offset += instruction.length;
            continue;
        }
        HookSite site;
        if (!HookDescriptor(instruction.mnemonic, operands, &site)) {
            offset += instruction.length;
            continue;
        }
        std::size_t span = instruction.length;
        bool absolute = Absolute(instruction, operands);
        if (absolute && span < 5) {
            std::uint64_t next_offset = offset + instruction.length;
            while (span < 5 && next_offset < size) {
                ZydisDecodedInstruction next{};
                ZydisDecodedOperand next_operands[ZYDIS_MAX_OPERAND_COUNT]{};
                const ZyanStatus next_status = ZydisDecoderDecodeFull(
                    &g_decoder, code + next_offset, size - next_offset, &next, next_operands);
                if (!ZYAN_SUCCESS(next_status) || next.length == 0 || IsSse4a(next.mnemonic) ||
                    next.mnemonic == ZYDIS_MNEMONIC_VCVTPH2PS ||
                    next.mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH ||
                    !Absolute(next, next_operands)) {
                    absolute = false;
                    break;
                }
                span += next.length;
                next_offset += next.length;
            }
        }
        if (absolute && span >= 5 && span <= 32) {
            std::uint8_t expected[32];
            std::memcpy(expected, code + offset, span);
            const std::size_t slot = g_hook_count.load(std::memory_order_relaxed);
            if (slot < MaxSites) {
                g_hook_sites[slot] = site;
                if (Core::InstallGuestCodeHook(
                        code + offset, std::span<const std::uint8_t>(expected, span), slot,
                        Sse4aHook, nullptr, instruction.length)) {
                    g_hook_count.store(slot + 1, std::memory_order_release);
                    ++installed;
                    offset += span;
                    continue;
                }
            }
        }
        offset += instruction.length;
    }
    if (installed) {
        std::fprintf(stderr, "SSE4A: %zu sites use the fast trampoline\n", installed);
    }
}
#endif

bool Sse4aSupported() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0x80000001u, &a, &b, &c, &d)) {
        return false;
    }
    return (c & bit_SSE4a) != 0;
}

void PatchSse4aSites(std::uint8_t* code, std::uint64_t size) {
    if (!ForceEnabled()) {
        return;
    }
#ifndef _WIN32
    std::uint64_t offset = 0;
    std::size_t added = 0;
    while (offset < size) {
        ZydisDecodedInstruction instruction{};
        ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
        const ZyanStatus status = ZydisDecoderDecodeFull(
            &g_decoder, code + offset, size - offset, &instruction, operands);
        if (!ZYAN_SUCCESS(status) || instruction.length == 0) {
            ++offset;
            continue;
        }
        if (IsSse4a(instruction.mnemonic)) {
            const std::size_t count = g_site_count.load(std::memory_order_relaxed);
            if (count < MaxSites) {
                Site& site = g_sites[count];
                site.address = std::uintptr_t(code + offset);
                site.length = instruction.length;
                std::memcpy(site.bytes, code + offset, instruction.length);
                site.count.store(0, std::memory_order_relaxed);
                if (PatchSite(code + offset, instruction.length)) {
                    g_site_count.store(count + 1, std::memory_order_release);
                    ++added;
                } else {
                    g_patch_failures.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr, "SSE4A: cannot make site %p writable; left native\n",
                                 static_cast<void*>(code + offset));
                }
            } else {
                g_patch_failures.fetch_add(1, std::memory_order_relaxed);
                std::fprintf(stderr, "SSE4A: site table full at %p\n",
                             static_cast<void*>(code + offset));
            }
        }
        offset += instruction.length;
    }
    if (added) {
        std::fprintf(stderr, "SSE4A: forced emulation: %zu sites patched to UD2\n", added);
    }
    if (const unsigned failures = g_patch_failures.load(std::memory_order_relaxed)) {
        std::fprintf(stderr, "SSE4A: %u sites could not be patched (force A/B is partial)\n",
                     failures);
    }
#endif
}

bool HandleSse4aIllegalInstruction(void* context) {
#ifndef _WIN32
    auto* uc = static_cast<ucontext_t*>(context);
    const std::uintptr_t rip = std::uintptr_t(uc->uc_mcontext.gregs[REG_RIP]);
    const std::uint8_t* code = reinterpret_cast<const std::uint8_t*>(rip);
    std::size_t available = 15;
    std::size_t instruction_length = 0;
    Site* site = nullptr;

    const std::size_t count = g_site_count.load(std::memory_order_acquire);
    for (std::size_t i = 0; i < count; ++i) {
        if (g_sites[i].address == rip) {
            site = &g_sites[i];
            code = site->bytes;
            available = site->length;
            instruction_length = site->length;
            break;
        }
    }

    ZydisDecodedInstruction instruction{};
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT]{};
    const ZyanStatus status =
        ZydisDecoderDecodeFull(&g_decoder, code, available, &instruction, operands);
    if (!ZYAN_SUCCESS(status) || instruction.length == 0) {
        return false;
    }
    if (!site) {
        instruction_length = instruction.length;
    }

    bool handled = false;
    switch (instruction.mnemonic) {
    case ZYDIS_MNEMONIC_EXTRQ: handled = EmulateExtrq(uc, instruction, operands); break;
    case ZYDIS_MNEMONIC_INSERTQ: handled = EmulateInsertq(uc, instruction, operands); break;
    case ZYDIS_MNEMONIC_MOVNTSD:
    case ZYDIS_MNEMONIC_MOVNTSS: handled = EmulateMovnt(uc, instruction, operands); break;
    default: break;
    }
    if (!handled) {
        return false;
    }
    uc->uc_mcontext.gregs[REG_RIP] = greg_t(rip + instruction_length);
    g_total.fetch_add(1, std::memory_order_relaxed);
    if (site) {
        site->count.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
#else
    (void)context;
    return false;
#endif
}

void ReportSse4aStats() {
    const std::size_t count = g_site_count.load(std::memory_order_acquire);
    const std::size_t hooks = g_hook_count.load(std::memory_order_acquire);
    const std::uint64_t total = g_total.load(std::memory_order_relaxed);
    const std::uint64_t hooked = g_hook_total.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "SSE4A: %llu hooked + %llu signal-emulated, %zu hook sites, %zu UD2 sites, "
                 "%u patch failures\n",
                 static_cast<unsigned long long>(hooked),
                 static_cast<unsigned long long>(total), hooks, count,
                 g_patch_failures.load(std::memory_order_relaxed));
    struct Top {
        std::uint64_t count = 0;
        std::uintptr_t address = 0;
    } top[8];
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t value = g_sites[i].count.load(std::memory_order_relaxed);
        if (!value) {
            continue;
        }
        for (Top& entry : top) {
            if (value > entry.count) {
                for (Top* move = &top[7]; move > &entry; --move) {
                    *move = *(move - 1);
                }
                entry.count = value;
                entry.address = g_sites[i].address;
                break;
            }
        }
    }
    for (const Top& entry : top) {
        if (!entry.count) {
            break;
        }
        std::fprintf(stderr, "  %#llx: %llu\n", static_cast<unsigned long long>(entry.address),
                     static_cast<unsigned long long>(entry.count));
    }
    std::fflush(stderr);
}

} // namespace Platform
