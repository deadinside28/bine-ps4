// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the SSE4a emulation against the real instructions of an AMD CPU. Every length/index of
// EXTRQ's and INSERTQ's immediate and register forms (length 0 means 64, as on the hardware), and
// the two non-temporal stores. The emulator's handler is called through a ucontext, exactly as the
// SIGILL path calls it; the hardware runs the same bytes generated in a small JIT page.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "platform/sse4a_emulation.h"

#include <signal.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

extern "C" void RunCode(void* code, const std::uint64_t* in1, const std::uint64_t* in2,
                        std::uint64_t* out);
extern "C" void RunStore(void* address, void* code, const std::uint64_t* in1);
extern "C" void RunCodeHigh(void* code, const std::uint64_t* in1, const std::uint64_t* in2,
                            std::uint64_t* out);

__asm__(".text\n"
        ".globl RunCode\n"
        ".type RunCode,@function\n"
        "RunCode:\n"
        " movdqu (%rsi), %xmm1\n"
        " movdqu (%rdx), %xmm2\n"
        " call *%rdi\n"
        " movdqu %xmm1, (%rcx)\n"
        " ret\n"
        ".size RunCode, .-RunCode\n"
        ".globl RunStore\n"
        ".type RunStore,@function\n"
        "RunStore:\n"
        " movdqu (%rdx), %xmm1\n"
        " call *%rsi\n"
        " ret\n"
        ".size RunStore, .-RunStore\n"
        ".globl RunCodeHigh\n"
        ".type RunCodeHigh,@function\n"
        "RunCodeHigh:\n"
        " movdqu (%rsi), %xmm8\n"
        " movdqu (%rdx), %xmm9\n"
        " call *%rdi\n"
        " movdqu %xmm8, (%rcx)\n"
        " ret\n"
        ".size RunCodeHigh, .-RunCodeHigh\n");

namespace {

int failures = 0;
int sigill_seen = 0;

void SigillHandler(int, siginfo_t*, void* context) {
    ++sigill_seen;
    if (!Platform::HandleSse4aIllegalInstruction(context)) {
        _exit(91);
    }
}

void Check(const char* what, unsigned length, unsigned index, std::uint64_t expected_lo,
           std::uint64_t expected_hi, std::uint64_t actual_lo, std::uint64_t actual_hi) {
    if (expected_lo == actual_lo && expected_hi == actual_hi) {
        return;
    }
    if (++failures <= 20) {
        std::fprintf(stderr,
                     "FAIL %s len=%u index=%u: hardware %016llx:%016llx, emulation "
                     "%016llx:%016llx\n",
                     what, length, index, static_cast<unsigned long long>(expected_hi),
                     static_cast<unsigned long long>(expected_lo),
                     static_cast<unsigned long long>(actual_hi),
                     static_cast<unsigned long long>(actual_lo));
    }
}

void Xmm(ucontext_t& context, unsigned index, std::uint64_t lo, std::uint64_t hi) {
    const std::uint64_t value[2] = {lo, hi};
    std::memcpy(context.uc_mcontext.fpregs->_xmm[index].element, value, sizeof(value));
}

void GetXmm(ucontext_t& context, unsigned index, std::uint64_t* lo, std::uint64_t* hi) {
    std::uint64_t value[2];
    std::memcpy(value, context.uc_mcontext.fpregs->_xmm[index].element, sizeof(value));
    *lo = value[0];
    *hi = value[1];
}

void ResetContext(ucontext_t& context, std::uint8_t* code, std::uint64_t rip_offset = 0) {
    std::memset(&context, 0, sizeof(context));
    context.uc_mcontext.fpregs = &context.__fpregs_mem;
    context.uc_mcontext.gregs[REG_RIP] = reinterpret_cast<greg_t>(code + rip_offset);
}

void Emulate(ucontext_t& context) {
    if (!Platform::HandleSse4aIllegalInstruction(&context)) {
        std::fprintf(stderr, "FAIL: the handler did not handle the instruction\n");
        ++failures;
    }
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

void Put(std::uint8_t* code, std::uint8_t* at, const std::uint8_t* bytes, std::size_t size) {
    std::memcpy(at, bytes, size);
    __builtin___clear_cache(reinterpret_cast<char*>(at), reinterpret_cast<char*>(at) + size);
    (void)code;
}

void TestExtrqImmediate(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t imm_length = std::uint8_t(length & 63);
            const std::uint8_t bytes[] = {0x66, 0x0f, 0x78, 0xc1, imm_length,
                                          std::uint8_t(index), 0xc3};
            Put(page, page, bytes, sizeof(bytes));

            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {0, 0};
            RunCode(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 1, x_lo, x_hi);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 1, &emulated[0], &emulated[1]);
            Check("extrq imm", length, index, hardware[0], hardware[1], emulated[0], emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 6)) {
                std::fprintf(stderr, "FAIL: extrq imm RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestExtrqRegister(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t bytes[] = {0x66, 0x0f, 0x79, 0xca, 0xc3};
            Put(page, page, bytes, sizeof(bytes));
            const std::uint64_t control = (std::uint64_t(index) << 8) |
                                          std::uint64_t(length & 63);

            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {control, 0};
            RunCode(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 1, x_lo, x_hi);
            Xmm(context, 2, control, 0);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 1, &emulated[0], &emulated[1]);
            Check("extrq reg", length, index, hardware[0], hardware[1], emulated[0], emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 4)) {
                std::fprintf(stderr, "FAIL: extrq reg RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestInsertqImmediate(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    const std::uint64_t y_lo = 0x0123456789abcdefULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t bytes[] = {0xf2, 0x0f, 0x78, 0xca, std::uint8_t(length & 63),
                                          std::uint8_t(index), 0xc3};
            Put(page, page, bytes, sizeof(bytes));

            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {y_lo, 0};
            RunCode(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 1, x_lo, x_hi);
            Xmm(context, 2, y_lo, 0);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 1, &emulated[0], &emulated[1]);
            Check("insertq imm", length, index, hardware[0], hardware[1], emulated[0],
                  emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 6)) {
                std::fprintf(stderr, "FAIL: insertq imm RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestInsertqRegister(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    const std::uint64_t y_lo = 0x0123456789abcdefULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t bytes[] = {0xf2, 0x0f, 0x79, 0xca, 0xc3};
            Put(page, page, bytes, sizeof(bytes));
            const std::uint64_t control = std::uint64_t(length & 63) |
                                          (std::uint64_t(index) << 8);

            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {y_lo, control};
            RunCode(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 1, x_lo, x_hi);
            Xmm(context, 2, y_lo, control);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 1, &emulated[0], &emulated[1]);
            Check("insertq reg", length, index, hardware[0], hardware[1], emulated[0],
                  emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 4)) {
                std::fprintf(stderr, "FAIL: insertq reg RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestExtrqRegisterHigh(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t bytes[] = {0x66, 0x45, 0x0f, 0x79, 0xc1, 0xc3};
            Put(page, page, bytes, sizeof(bytes));
            const std::uint64_t control = std::uint64_t(length & 63) |
                                          (std::uint64_t(index) << 8);
            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {control, 0};
            RunCodeHigh(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 8, x_lo, x_hi);
            Xmm(context, 9, control, 0);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 8, &emulated[0], &emulated[1]);
            Check("extrq reg high", length, index, hardware[0], hardware[1], emulated[0],
                  emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 5)) {
                std::fprintf(stderr, "FAIL: extrq reg high RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestInsertqRegisterHigh(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    const std::uint64_t y_lo = 0x0123456789abcdefULL;
    for (unsigned length = 0; length <= 64; ++length) {
        for (unsigned index = 0; index < 64; ++index) {
            const std::uint8_t bytes[] = {0xf2, 0x45, 0x0f, 0x79, 0xc1, 0xc3};
            Put(page, page, bytes, sizeof(bytes));
            const std::uint64_t control = std::uint64_t(length & 63) |
                                          (std::uint64_t(index) << 8);
            std::uint64_t hardware[2];
            const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {y_lo, control};
            RunCodeHigh(page, in1, in2, hardware);

            ucontext_t context;
            ResetContext(context, page);
            Xmm(context, 8, x_lo, x_hi);
            Xmm(context, 9, y_lo, control);
            Emulate(context);
            std::uint64_t emulated[2];
            GetXmm(context, 8, &emulated[0], &emulated[1]);
            Check("insertq reg high", length, index, hardware[0], hardware[1], emulated[0],
                  emulated[1]);
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 5)) {
                std::fprintf(stderr, "FAIL: insertq reg high RIP not past the instruction\n");
                ++failures;
            }
        }
    }
}

void TestNonTemporalStores(std::uint8_t* page) {
    alignas(64) std::uint8_t buffer[64];
    const std::uint64_t value = 0x0123456789abcdefULL;
    const std::uint64_t in[2] = {value, 0x1122334455667788ULL};
    for (int single : {0, 1}) {
        for (int offset : {0, 8, 16, 24}) {
            std::memset(buffer, 0xaa, sizeof(buffer));
            const std::uint8_t bytes[] = {std::uint8_t(single ? 0xf3 : 0xf2), 0x0f, 0x2b, 0x0f,
                                          0xc3};
            Put(page, page, bytes, sizeof(bytes));
            RunStore(buffer + offset, page, in);
            std::uint8_t hardware[64];
            std::memcpy(hardware, buffer, sizeof(hardware));

            std::memset(buffer, 0xaa, sizeof(buffer));
            ucontext_t context;
            ResetContext(context, page);
            context.uc_mcontext.gregs[REG_RDI] = reinterpret_cast<greg_t>(buffer + offset);
            Xmm(context, 1, in[0], in[1]);
            Emulate(context);
            if (std::memcmp(hardware, buffer, sizeof(buffer)) != 0) {
                std::fprintf(stderr, "FAIL: movnt%c store offset %d differs\n",
                             single ? 's' : 'd', offset);
                ++failures;
            }
            if (context.uc_mcontext.gregs[REG_RIP] != reinterpret_cast<greg_t>(page + 4)) {
                std::fprintf(stderr, "FAIL: movnt%c RIP not past the instruction\n",
                             single ? 's' : 'd');
                ++failures;
            }
        }
    }
}

void TestPlainUd2() {
    alignas(16) std::uint8_t bytes[16] = {0x0f, 0x0b};
    ucontext_t context;
    ResetContext(context, bytes);
    if (Platform::HandleSse4aIllegalInstruction(&context)) {
        std::fprintf(stderr, "FAIL: a plain UD2 was taken for an SSE4a instruction\n");
        ++failures;
    }
    (void)bytes;
}

void TestForcedSite(std::uint8_t* page) {
    const std::uint64_t x_lo = 0x99aabbccddeeff00ULL;
    const std::uint64_t x_hi = 0x1122334455667788ULL;
    const unsigned length = 16, index = 5;
    const std::uint64_t control = std::uint64_t(length) | (std::uint64_t(index) << 8);
    std::memset(page, 0x90, 16);
    const std::uint8_t bytes[] = {0x66, 0x0f, 0x79, 0xca, 0xc3};
    Put(page, page, bytes, sizeof(bytes));

    std::uint64_t hardware[2];
    const std::uint64_t in1[2] = {x_lo, x_hi}, in2[2] = {control, 0};
    RunCode(page, in1, in2, hardware);

    setenv("BB_FORCE_SSE4A_EMU", "1", 1);
    Platform::PatchSse4aSites(page, 16);
    if (page[0] != 0x0f || page[1] != 0x0b) {
        std::fprintf(stderr, "FAIL: the forced site was not replaced by UD2\n");
        ++failures;
        return;
    }

    struct sigaction action = {}, old = {};
    action.sa_sigaction = SigillHandler;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    sigaction(SIGILL, &action, &old);
    sigill_seen = 0;
    std::uint64_t emulated[2] = {};
    RunCode(page, in1, in2, emulated);
    sigaction(SIGILL, &old, nullptr);
    Check("forced site", length, index, hardware[0], hardware[1], emulated[0], emulated[1]);
    if (sigill_seen != 1) {
        std::fprintf(stderr, "FAIL: the forced site did not raise one SIGILL (%d)\n", sigill_seen);
        ++failures;
    }
}

} // namespace

int main() {
    if (!Platform::Sse4aSupported()) {
        std::printf("sse4a-emulation-test: no SSE4a on this CPU, hardware comparison skipped\n");
        return 0;
    }
    std::uint8_t* page = JitPage();
    TestExtrqImmediate(page);
    TestExtrqRegister(page);
    TestExtrqRegisterHigh(page);
    TestInsertqImmediate(page);
    TestInsertqRegister(page);
    TestInsertqRegisterHigh(page);
    TestNonTemporalStores(page);
    TestPlainUd2();
    TestForcedSite(page);
    if (failures) {
        std::fprintf(stderr, "sse4a-emulation-test: %d failures\n", failures);
        return 1;
    }
    std::printf("sse4a-emulation-test: PASS\n");
    return 0;
}
