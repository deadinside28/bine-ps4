// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the fast entry trampoline (shim/fast_entry_hook.h) on generated functions: argument
// registers, rax and xmm0-7 reach the function untouched although the observer clobbers every
// volatile register, the observer is called with a 16-aligned stack, a prologue that reads the
// flags or r10/r11 is refused, and the full hook's per-call skip answer (skip_in_snapshot).
#include "shim/bbport_guest_code_hooks.h"
#include "shim/fast_entry_hook.h"
#include "shim/bine_host_bridge.h"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <xbyak/xbyak.h>

namespace {
void* NullLowMap(size_t, int) {
    return nullptr; // the hooks find room under the generated code
}
const bool g_register_test_low_map = [] {
    static BineRuntimeServices svc{};
    bine_runtime_services_init(&svc);
    svc.low_map = NullLowMap;
    BineHost::RegisterRuntimeServices(&svc);
    return true;
}();
} // namespace

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

using namespace Xbyak::util;
using u64 = std::uint64_t;

// What the generated function saw at its entry: six arguments, rax, xmm0-7 (16 bytes each).
struct Seen {
    u64 gpr[7];
    std::uint8_t xmm[8][16];
};
Seen g_seen;

struct Call {
    u64 gpr[7];
    std::uint8_t xmm[8][16];
};

u64 g_tag = ~0ull;
Core::FastEntryArgs g_args;
bool g_aligned = false;
int g_observed = 0;

__attribute__((noinline, sysv_abi)) void Observer(u64 tag, const Core::FastEntryArgs* args) {
    // The frame pointer of a function that asks for it is the entry rsp minus 8: 16-aligned when
    // the trampoline kept the call aligned.
    g_aligned = (reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)) & 15) == 0;
    g_tag = tag;
    g_args = *args;
    ++g_observed;
    // Everything the System V ABI lets a callee change.
    asm volatile("xorps %%xmm0, %%xmm0\n xorps %%xmm1, %%xmm1\n xorps %%xmm2, %%xmm2\n"
                 "xorps %%xmm3, %%xmm3\n xorps %%xmm4, %%xmm4\n xorps %%xmm5, %%xmm5\n"
                 "xorps %%xmm6, %%xmm6\n xorps %%xmm7, %%xmm7\n xorps %%xmm8, %%xmm8\n"
                 "xor %%eax, %%eax\n xor %%ecx, %%ecx\n xor %%edx, %%edx\n xor %%esi, %%esi\n"
                 "xor %%edi, %%edi\n xor %%r8d, %%r8d\n xor %%r9d, %%r9d\n xor %%r10d, %%r10d\n"
                 "xor %%r11d, %%r11d\n"
                 :
                 :
                 : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "xmm0", "xmm1",
                   "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory");
}

struct Code : Xbyak::CodeGenerator {
    explicit Code(void* where) : Xbyak::CodeGenerator(4096, where) {}
};

void* MapCode() {
    void* page = mmap(nullptr, 1 << 16, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(page != MAP_FAILED);
    return page;
}

// A function with a frame prologue that records its entry registers, then returns rax = 0x5a5a.
// Its first instructions (push rbp; mov rbp, rsp; mov r11, imm64) write r11 before using it.
using Fn = u64 (*)();
struct Target {
    std::uint8_t* start;
    std::size_t span;
    std::vector<std::uint8_t> bytes;
};
Target MakeTarget(std::uint8_t* where) {
    Code c(where);
    c.push(rbp);
    c.mov(rbp, rsp);
    c.mov(r11, reinterpret_cast<u64>(&g_seen));
    const std::size_t span = c.getSize();
    c.mov(qword[r11 + 0], rdi);
    c.mov(qword[r11 + 8], rsi);
    c.mov(qword[r11 + 16], rdx);
    c.mov(qword[r11 + 24], rcx);
    c.mov(qword[r11 + 32], r8);
    c.mov(qword[r11 + 40], r9);
    c.mov(qword[r11 + 48], rax);
    for (int i = 0; i < 8; ++i) {
        c.movups(xword[r11 + 56 + i * 16], Xbyak::Xmm(i));
    }
    c.mov(eax, 0x5a5a);
    c.pop(rbp);
    c.ret();
    return {where, span, std::vector<std::uint8_t>(where, where + span)};
}

// The caller: loads the registers from a Call block (rdi), calls `target`, returns its result.
void* MakeCaller(std::uint8_t* where, const void* target) {
    Code c(where);
    c.push(rbx);
    c.mov(rbx, rdi);
    for (int i = 0; i < 8; ++i) {
        c.movups(Xbyak::Xmm(i), xword[rbx + 56 + i * 16]);
    }
    c.mov(rdi, qword[rbx + 0]);
    c.mov(rsi, qword[rbx + 8]);
    c.mov(rdx, qword[rbx + 16]);
    c.mov(rcx, qword[rbx + 24]);
    c.mov(r8, qword[rbx + 32]);
    c.mov(r9, qword[rbx + 40]);
    c.mov(rax, qword[rbx + 48]);
    c.mov(r10, 0x1010101010101010ull); // not live at an entry; the hook may clobber it
    c.call(target);
    c.pop(rbx);
    c.ret();
    return where;
}

Call MakeInput(unsigned seed) {
    Call call{};
    for (int i = 0; i < 7; ++i) {
        call.gpr[i] = 0x1111111111111111ull * (i + 1) + seed;
    }
    for (int r = 0; r < 8; ++r) {
        for (int b = 0; b < 16; ++b) {
            call.xmm[r][b] = std::uint8_t(0x10 * r + b + seed);
        }
    }
    return call;
}

void CheckSeen(const Call& in) {
    CHECK(std::memcmp(g_seen.gpr, in.gpr, sizeof(in.gpr)) == 0);
    CHECK(std::memcmp(g_seen.xmm, in.xmm, sizeof(in.xmm)) == 0);
}

void TestRegistersAndAlignment() {
    auto* page = static_cast<std::uint8_t*>(MapCode());
    const Target target = MakeTarget(page);
    auto caller = reinterpret_cast<u64 (*)(const Call*)>(MakeCaller(page + 1024, page));

    const Call in = MakeInput(3);
    std::memset(&g_seen, 0, sizeof(g_seen));
    CHECK(caller(&in) == 0x5a5a);
    CheckSeen(in); // the plain function, as the reference

    CHECK(Core::InstallFastGuestEntryHook(target.start, target.bytes, 77, &Observer));
    std::memset(&g_seen, 0, sizeof(g_seen));
    g_observed = 0;
    CHECK(caller(&in) == 0x5a5a);
    CHECK(g_observed == 1 && g_tag == 77 && g_aligned);
    CHECK(g_args.rdi == in.gpr[0] && g_args.rsi == in.gpr[1] && g_args.rdx == in.gpr[2]);
    CHECK(g_args.rcx == in.gpr[3] && g_args.r8 == in.gpr[4] && g_args.r9 == in.gpr[5]);
    CheckSeen(in); // rdi..r9, rax and xmm0-7 survived an observer that clobbered them
    const Call other = MakeInput(9);
    CHECK(caller(&other) == 0x5a5a);
    CheckSeen(other);
    std::puts("registers and alignment ok");
}

void TestUnsafePrologues() {
    const std::uint8_t pad[32] = {};
    auto safe = [&](std::initializer_list<std::uint8_t> bytes) {
        std::uint8_t code[64] = {};
        std::copy(bytes.begin(), bytes.end(), code);
        return Core::FastEntryPrologueSafe(code, bytes.size());
    };
    (void)pad;
    CHECK(safe({0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x10, 0xc3}));            // push; mov; sub; ret
    CHECK(safe({0x48, 0x39, 0xf7, 0x74, 0x02, 0x90, 0x90, 0xc3}));                  // cmp rdi,rsi; jz
    CHECK(safe({0x49, 0xbb, 1, 0, 0, 0, 0, 0, 0, 0, 0x4c, 0x89, 0xd8, 0xc3}));      // mov r11,imm; mov rax,r11
    CHECK(safe({0xb8, 1, 0, 0, 0, 0xc3}));                                          // mov eax,1; ret (leaf)
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x74, 0x02, 0x90, 0x90}));                 // jz on live flags
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x48, 0x0f, 0x44, 0xc7}));                 // cmovz rax,rdi
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xd0, 0x00}));                 // adc rax,0
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x4c, 0x89, 0xd0, 0xc3}));                 // mov rax,r10
    // The whole span is inspected, not just the first eight instructions...
    CHECK(!safe({0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
                 0x4c, 0x89, 0xd0, 0xc3}));                                          // 9 nops; mov rax,r10
    CHECK(safe({0x49, 0xbb, 1, 0, 0, 0, 0, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
                0x90, 0x90, 0x4c, 0x89, 0xd8, 0xc3}));                            // writes r11, reads it later
    // pushfq reads the live flags.
    CHECK(!safe({0x9c, 0xc3}));
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x4d, 0x89, 0xd9, 0xc3}));                 // mov r9,r11
    CHECK(!safe({0x55, 0x48, 0x89, 0xe5, 0x49, 0x8b, 0x42, 0x08}));                 // mov rax,[r10+8]

    // The install itself refuses it and leaves the function alone.
    auto* page = static_cast<std::uint8_t*>(MapCode());
    const std::uint8_t unsafe[] = {0x55, 0x48, 0x89, 0xe5, 0x74, 0x00, 0xc3, 0x90};
    std::memcpy(page, unsafe, sizeof(unsafe));
    CHECK(!Core::InstallFastGuestEntryHook(page, std::span<const std::uint8_t>(unsafe, 6), 1,
                                           &Observer));
    CHECK(std::memcmp(page, unsafe, sizeof(unsafe)) == 0);
    std::puts("unsafe prologues refused");
}

// The full hook, replace style: a per-call answer in the snapshot.
__attribute__((sysv_abi)) void Skipper(u64, const Core::GuestRegisterSnapshot* r) {
    auto* regs = const_cast<Core::GuestRegisterSnapshot*>(r);
    if (regs->rdi == 1) {
        regs->rax = 0xab;
        regs->skip_original = 1;
    }
}

void TestSkipInSnapshot() {
    auto* page = static_cast<std::uint8_t*>(MapCode());
    const Target target = MakeTarget(page);
    auto caller = reinterpret_cast<u64 (*)(const Call*)>(MakeCaller(page + 1024, page));
    CHECK(Core::InstallGuestCodeHook(target.start, target.bytes, 0, &Skipper, nullptr, 0, true));
    Call in = MakeInput(1);
    in.gpr[0] = 1;
    std::memset(&g_seen, 0, sizeof(g_seen));
    CHECK(caller(&in) == 0xab); // the function did not run
    CHECK(g_seen.gpr[0] == 0);
    in.gpr[0] = 2;
    CHECK(caller(&in) == 0x5a5a); // the flag does not stay set for the next call
    CheckSeen(in);
    in.gpr[0] = 1;
    CHECK(caller(&in) == 0xab);
    std::puts("skip in snapshot ok");
}

__attribute__((sysv_abi)) void Nothing(u64, const Core::FastEntryArgs*) {}
__attribute__((sysv_abi)) void NothingFull(u64, const Core::GuestRegisterSnapshot*) {}

double NanosecondsPerCall(u64 (*caller)(const Call*), const Call& in) {
    constexpr int Calls = 2000000;
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < Calls; ++i) {
        caller(&in);
    }
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin)
               .count() / Calls;
}

// Printed, not asserted: a timing is not a test.
void MeasureEntryCost() {
    auto* page = static_cast<std::uint8_t*>(MapCode());
    const Target plain = MakeTarget(page);
    const Target full = MakeTarget(page + 2048);
    const Target fast = MakeTarget(page + 4096);
    using Caller = u64 (*)(const Call*);
    auto call_plain = reinterpret_cast<Caller>(MakeCaller(page + 8192, plain.start));
    auto call_full = reinterpret_cast<Caller>(MakeCaller(page + 8192 + 512, full.start));
    auto call_fast = reinterpret_cast<Caller>(MakeCaller(page + 8192 + 1024, fast.start));
    CHECK(Core::InstallGuestCodeHook(full.start, full.bytes, 0, &NothingFull));
    CHECK(Core::InstallFastGuestEntryHook(fast.start, fast.bytes, 0, &Nothing));
    const Call in = MakeInput(5);
    const double base = NanosecondsPerCall(call_plain, in);
    const double slow = NanosecondsPerCall(call_full, in) - base;
    const double quick = NanosecondsPerCall(call_fast, in) - base;
    std::printf("entry hook cost: full %.1f ns, fast %.1f ns per empty call\n", slow, quick);
}

} // namespace

int main() {
    TestRegistersAndAlignment();
    TestUnsafePrologues();
    TestSkipInSnapshot();
    MeasureEntryCost();
    std::puts("fast entry hook ok");
    return 0;
}
