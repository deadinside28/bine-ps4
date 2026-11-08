// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the F16C emulation against the real instructions of an AMD CPU. Every half-precision
// value for VCVTPH2PS, and random float32 values for VCVTPS2PH with all rounding modes (including
// MXCSR.RC), NaN payloads, overflow and subnormals. The emulator is called directly with a
// register file; the hardware runs the same bytes generated in a small JIT page.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "platform/f16c_emulation.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" void RunF16c(void* code, const void* in0, const void* in1, void* out0, void* out1,
                        void* memory);

__asm__(".text\n"
        ".globl RunF16c\n"
        ".type RunF16c,@function\n"
        "RunF16c:\n"
        " mov %rdi, %rax\n"
        " vmovdqu (%rsi), %ymm0\n"
        " vmovdqu (%rdx), %ymm1\n"
        " mov %r9, %rdi\n"
        " call *%rax\n"
        " vmovdqu %ymm0, (%rcx)\n"
        " vmovdqu %ymm1, (%r8)\n"
        " ret\n"
        ".size RunF16c, .-RunF16c\n");

namespace {

int failures = 0;
int checks = 0;

void Check(const char* what, const void* expected, const void* actual, std::size_t size,
           std::uint64_t a = 0, std::uint64_t b = 0) {
    ++checks;
    if (std::memcmp(expected, actual, size) == 0) {
        return;
    }
    if (++failures <= 20) {
        std::fprintf(stderr, "FAIL %s (%llu/%llu): expected", what,
                     static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
        const auto* e = static_cast<const std::uint8_t*>(expected);
        const auto* g = static_cast<const std::uint8_t*>(actual);
        for (std::size_t i = 0; i < size; ++i) {
            std::fprintf(stderr, " %02x", e[i]);
        }
        std::fprintf(stderr, ", emulated");
        for (std::size_t i = 0; i < size; ++i) {
            std::fprintf(stderr, " %02x", g[i]);
        }
        std::fprintf(stderr, "\n");
    }
}

void CheckEqual(const char* what, const void* expected, const void* actual, std::size_t size,
                std::uint64_t a = 0, std::uint64_t b = 0) {
    Check(what, expected, actual, size, a, b);
}

std::uint32_t GetMxcsr() {
    std::uint32_t value = 0;
    __asm__ volatile("stmxcsr %0" : "=m"(value));
    return value;
}

void SetMxcsr(std::uint32_t value) {
    __asm__ volatile("ldmxcsr %0" : : "m"(value));
}

std::uint8_t* JitPage() {
    void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) {
        std::perror("mmap");
        std::exit(1);
    }
    return static_cast<std::uint8_t*>(page);
}

std::uint8_t* CodePage() {
    static std::uint8_t* const page = JitPage();
    return page;
}

struct Run {
    std::uint8_t* code = CodePage();
    std::size_t length = 0;
    alignas(32) std::uint8_t in0[32] = {};
    alignas(32) std::uint8_t in1[32] = {};
    alignas(32) std::uint8_t out0[32] = {};
    alignas(32) std::uint8_t out1[32] = {};
    alignas(32) std::uint8_t memory[64] = {};
};

void Emulate(Run& run, Platform::F16cRegisters& registers) {
    std::memcpy(registers.ymm[0], run.in0, 32);
    std::memcpy(registers.ymm[1], run.in1, 32);
    registers.gpr[7] = reinterpret_cast<std::uint64_t>(run.memory);
    if (!Platform::EmulateF16cInstruction(run.code, run.length,
                                          reinterpret_cast<std::uintptr_t>(run.code), &registers)) {
        std::fprintf(stderr, "FAIL: the emulator did not handle the instruction\n");
        ++failures;
    }
}

void Compare(const Run& run, const Platform::F16cRegisters& registers, const char* what,
             std::uint64_t a = 0, std::uint64_t b = 0) {
    CheckEqual(what, run.out0, registers.ymm[0], 32, a, b);
    CheckEqual(what, run.out1, registers.ymm[1], 32, a, b);
}

void Execute(Run& run, std::uint32_t mxcsr) {
    const std::uint32_t saved = GetMxcsr();
    SetMxcsr(mxcsr);
    std::memcpy(run.code + run.length, "\xc3", 1);
    __builtin___clear_cache(reinterpret_cast<char*>(run.code),
                            reinterpret_cast<char*>(run.code + run.length + 1));
    RunF16c(run.code, run.in0, run.in1, run.out0, run.out1, run.memory);
    SetMxcsr(saved);
}

void TestPh2psRegisters() {
    static const std::uint8_t xmm[] = {0xc4, 0xe2, 0x79, 0x13, 0xc1};
    static const std::uint8_t ymm[] = {0xc4, 0xe2, 0x7d, 0x13, 0xc1};
    const std::uint32_t mxcsr = 0x1f80;
    for (unsigned base = 0; base < 65536; base += 8) {
        Run run;
        std::memset(run.in0, 0xaa, sizeof(run.in0));
        std::memcpy(run.code, xmm, sizeof(xmm));
        run.length = sizeof(xmm);
        for (unsigned i = 0; i < 8; ++i) {
            const std::uint16_t half = std::uint16_t(base + i);
            std::memcpy(run.in1 + i * 2, &half, sizeof(half));
        }
        std::memset(run.out0, 0xaa, sizeof(run.out0));
        Execute(run, mxcsr);
        Platform::F16cRegisters registers{};
        registers.mxcsr = mxcsr;
        Emulate(run, registers);
        Compare(run, registers, "vcvtph2ps xmm", base, 4);

        std::memcpy(run.code, ymm, sizeof(ymm));
        run.length = sizeof(ymm);
        std::memset(run.out0, 0xaa, sizeof(run.out0));
        Execute(run, mxcsr);
        Emulate(run, registers);
        Compare(run, registers, "vcvtph2ps ymm", base, 8);
    }
}

void TestPh2psMemory() {
    static const std::uint8_t xmm[] = {0xc4, 0xe2, 0x79, 0x13, 0x07};
    static const std::uint8_t ymm[] = {0xc4, 0xe2, 0x7d, 0x13, 0x07};
    const std::uint32_t mxcsr = 0x1f80;
    for (unsigned base = 0; base < 65536; base += 8) {
        Run run;
        std::memset(run.in0, 0xaa, sizeof(run.in0));
        std::memcpy(run.code, xmm, sizeof(xmm));
        run.length = sizeof(xmm);
        for (unsigned i = 0; i < 8; ++i) {
            const std::uint16_t half = std::uint16_t(base + i);
            std::memcpy(run.memory + i * 2, &half, sizeof(half));
        }
        std::memset(run.out0, 0xaa, sizeof(run.out0));
        Execute(run, mxcsr);
        Platform::F16cRegisters registers{};
        registers.mxcsr = mxcsr;
        Emulate(run, registers);
        Compare(run, registers, "vcvtph2ps [rdi]", base, 4);

        std::memcpy(run.code, ymm, sizeof(ymm));
        run.length = sizeof(ymm);
        std::memset(run.out0, 0xaa, sizeof(run.out0));
        Execute(run, mxcsr);
        Emulate(run, registers);
        Compare(run, registers, "vcvtph2ps ymm [rdi]", base, 8);
    }
}

void TestPh2psRipRelative() {
    Run run;
    static const std::uint8_t instruction[] = {0xc4, 0xe2, 0x79, 0x13, 0x05,
                                               0x0d, 0x00, 0x00, 0x00};
    std::memcpy(run.code, instruction, sizeof(instruction));
    run.length = sizeof(instruction);
    const std::uint16_t halfs[4] = {0x3c00, 0x4000, 0xbc00, 0x7c00};
    std::memcpy(run.code + 22, halfs, sizeof(halfs));
    std::memset(run.in0, 0xaa, sizeof(run.in0));
    std::memset(run.out0, 0xaa, sizeof(run.out0));
    Execute(run, 0x1f80);
    Platform::F16cRegisters registers{};
    registers.mxcsr = 0x1f80;
    std::memcpy(registers.ymm[0], run.in0, 32);
    std::memcpy(registers.ymm[1], run.in1, 32);
    if (!Platform::EmulateF16cInstruction(
            run.code, run.length, reinterpret_cast<std::uintptr_t>(run.code), &registers)) {
        std::fprintf(stderr, "FAIL: RIP-relative vcvtph2ps not handled\n");
        ++failures;
    }
    CheckEqual("vcvtph2ps [rip]", run.out0, registers.ymm[0], 32);
}

void TestPs2phRegisters() {
    static const std::uint8_t xmm[] = {0xc4, 0xe3, 0x79, 0x1d, 0xc1, 0x00};
    static const std::uint8_t ymm[] = {0xc4, 0xe3, 0x7d, 0x1d, 0xc1, 0x00};
    const std::uint32_t floats[] = {
        0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
        0x7fc00000, 0xffc00000, 0x7f800001, 0x7fbfffff, 0x00000001, 0x80000001,
        0x477fe000, 0x477fefff, 0x477ff000, 0x477fffff, 0x47800000, 0xc77fe000,
        0x38800000, 0x387fc000, 0x387fd000, 0x387fe000, 0x387ff000, 0x33000000,
        0x00800000, 0x80800000, 0x007fffff, 0x807fffff,
    };
    const std::uint32_t mxcsr_values[] = {0x1f80, 0x3f80, 0x5f80, 0x7f80};
    for (unsigned mode = 0; mode <= 8; ++mode) {
        for (unsigned variant = 0; variant < 2; ++variant) {
            Run run;
            std::memset(run.in0, 0xaa, sizeof(run.in0));
            std::memcpy(run.code, variant ? ymm : xmm, variant ? sizeof(ymm) : sizeof(xmm));
            run.length = variant ? sizeof(ymm) : sizeof(xmm);
            run.code[5] = std::uint8_t(mode);
            for (unsigned i = 0; i < 8; ++i) {
                std::memcpy(run.in1 + i * 4, &floats[i], sizeof(floats[i]));
            }
            std::memset(run.out0, 0xaa, sizeof(run.out0));
            Execute(run, mxcsr_values[0]);
            Platform::F16cRegisters registers{};
            registers.mxcsr = mxcsr_values[0];
            Emulate(run, registers);
            Compare(run, registers, "vcvtps2ph reg", mode, variant);
        }
    }
    // The same values with MXCSR.RC for the imm8=4 form, and a larger random sample.
    std::uint32_t state = 0x12345678u;
    for (unsigned rc = 0; rc < 4; ++rc) {
        const std::uint32_t mxcsr = 0x1f80u | (rc << 13);
        Run run;
        std::memset(run.in0, 0xaa, sizeof(run.in0));
        std::memcpy(run.code, ymm, sizeof(ymm));
        run.length = sizeof(ymm);
        run.code[5] = 4;
        for (unsigned iteration = 0; iteration < 20000; ++iteration) {
            for (unsigned i = 0; i < 8; ++i) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                std::uint32_t value = state;
                if ((iteration & 7) == 0) {
                    value = floats[(iteration + i) % (sizeof(floats) / sizeof(floats[0]))];
                }
                std::memcpy(run.in1 + i * 4, &value, sizeof(value));
            }
            std::memset(run.out0, 0xaa, sizeof(run.out0));
            Execute(run, mxcsr);
            Platform::F16cRegisters registers{};
            registers.mxcsr = mxcsr;
            Emulate(run, registers);
            Compare(run, registers, "vcvtps2ph mxcsr", rc, iteration);
        }
    }
    // All immediate rounding modes on a random sample.
    for (unsigned mode = 0; mode <= 3; ++mode) {
        Run run;
        std::memset(run.in0, 0xaa, sizeof(run.in0));
        std::memcpy(run.code, xmm, sizeof(xmm));
        run.length = sizeof(xmm);
        run.code[5] = std::uint8_t(mode);
        for (unsigned iteration = 0; iteration < 20000; ++iteration) {
            for (unsigned i = 0; i < 4; ++i) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                std::memcpy(run.in1 + i * 4, &state, sizeof(state));
            }
            std::memset(run.out0, 0xaa, sizeof(run.out0));
            Execute(run, 0x1f80);
            Platform::F16cRegisters registers{};
            registers.mxcsr = 0x1f80;
            Emulate(run, registers);
            Compare(run, registers, "vcvtps2ph imm", mode, iteration);
        }
    }
}

void TestPs2phMemory() {
    static const std::uint8_t xmm[] = {0xc4, 0xe3, 0x79, 0x1d, 0x0f, 0x00};
    static const std::uint8_t ymm[] = {0xc4, 0xe3, 0x7d, 0x1d, 0x0f, 0x00};
    for (unsigned mode = 0; mode <= 3; ++mode) {
        for (unsigned variant = 0; variant < 2; ++variant) {
            Run run;
            std::memset(run.in0, 0xaa, sizeof(run.in0));
            std::memcpy(run.code, variant ? ymm : xmm, variant ? sizeof(ymm) : sizeof(xmm));
            run.length = variant ? sizeof(ymm) : sizeof(xmm);
            run.code[5] = std::uint8_t(mode);
            for (unsigned i = 0; i < 8; ++i) {
                const std::uint32_t value = 0x3f800000u + i * 0x00100000u;
                std::memcpy(run.in1 + i * 4, &value, sizeof(value));
            }
            std::memset(run.memory, 0xaa, sizeof(run.memory));
            Execute(run, 0x1f80);
            std::uint8_t hardware[64];
            std::memcpy(hardware, run.memory, sizeof(hardware));
            Platform::F16cRegisters registers{};
            registers.mxcsr = 0x1f80;
            std::memset(run.memory, 0xaa, sizeof(run.memory));
            Emulate(run, registers);
            CheckEqual("vcvtps2ph [rdi] source", run.out0, registers.ymm[0], 32);
            CheckEqual("vcvtps2ph [rdi] source1", run.out1, registers.ymm[1], 32);
            const std::size_t bytes = variant ? 16 : 8;
            CheckEqual("vcvtps2ph [rdi]", hardware, run.memory, bytes);
            CheckEqual("vcvtps2ph [rdi] rest", hardware, run.memory, sizeof(hardware));
        }
    }
}

void TestAliasing() {
    static const std::uint8_t ph2ps[] = {0xc4, 0xe2, 0x79, 0x13, 0xc0};
    static const std::uint8_t ps2ph[] = {0xc4, 0xe3, 0x79, 0x1d, 0xc0, 0x00};
    Run run;
    std::memset(run.in0, 0xaa, sizeof(run.in0));
    std::memcpy(run.code, ph2ps, sizeof(ph2ps));
    run.length = sizeof(ph2ps);
    const std::uint16_t halfs[4] = {0x3c00, 0x4000, 0xbc00, 0x7c00};
    std::memcpy(run.in0, halfs, sizeof(halfs));
    Execute(run, 0x1f80);
    Platform::F16cRegisters registers{};
    registers.mxcsr = 0x1f80;
    Emulate(run, registers);
    Compare(run, registers, "vcvtph2ps aliased");

    std::memset(run.in0, 0xaa, sizeof(run.in0));
    std::memcpy(run.code, ps2ph, sizeof(ps2ph));
    run.length = sizeof(ps2ph);
    for (unsigned i = 0; i < 4; ++i) {
        const std::uint32_t value = 0x3f800000u + i * 0x00100000u;
        std::memcpy(run.in0 + i * 4, &value, sizeof(value));
    }
    Execute(run, 0x1f80);
    registers = {};
    registers.mxcsr = 0x1f80;
    Emulate(run, registers);
    Compare(run, registers, "vcvtps2ph aliased");
}

void TestUpperBits() {
    static const std::uint8_t ps2ph[] = {0xc4, 0xe3, 0x79, 0x1d, 0xc1, 0x00};
    Run run;
    std::memset(run.in0, 0xaa, sizeof(run.in0));
    std::memcpy(run.code, ps2ph, sizeof(ps2ph));
    run.length = sizeof(ps2ph);
    for (unsigned i = 0; i < 4; ++i) {
        const std::uint32_t value = 0x3f800000u;
        std::memcpy(run.in1 + i * 4, &value, sizeof(value));
    }
    std::memset(run.out0, 0xaa, sizeof(run.out0));
    Execute(run, 0x1f80);
    Platform::F16cRegisters registers{};
    registers.mxcsr = 0x1f80;
    Emulate(run, registers);
    Compare(run, registers, "vcvtps2ph upper bits");
}

} // namespace

int main() {
    if (!Platform::F16cSupported()) {
        std::printf("f16c-emulation-test: no F16C on this CPU, hardware comparison skipped\n");
        return 0;
    }
    TestPh2psRegisters();
    TestPh2psMemory();
    TestPh2psRipRelative();
    TestPs2phRegisters();
    TestPs2phMemory();
    TestAliasing();
    TestUpperBits();
    if (failures) {
        std::fprintf(stderr, "f16c-emulation-test: %d failures in %d checks\n", failures, checks);
        return 1;
    }
    std::printf("f16c-emulation-test: PASS (%d checks)\n", checks);
    return 0;
}
