// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// The guest's registers at a trap or fault under their x86-64 names, on every host.
//
// GuestContext is what a trap or fault handler works on: the signal's ucontext_t where the guest's
// code runs on the host CPU (x86-64 Linux; x86-64 macOS), bbcpu's BbGuestRegs where it runs in
// bbcpu (native arm64). The GUEST_* accessors are assignable; on Linux they expand to the
// ucontext expressions the handlers used before (uc_mcontext.gregs[REG_*]).
//
//   GUEST_SINGLE_STEP     1 where the trap flag (rflags bit 8) single-steps the guest: x86 hosts.
//   host_fault_pc(uc)     the faulting instruction's host address (the guest's on x86 hosts).
//   guest_gpr(c, i)       general register i in x86 encoding order (rax rcx rdx rbx rsp rbp rsi rdi
//                         r8-r15).
//   guest_context_of_signal(uc, &storage)
//                         a fault handler's GuestContext from its signal context; NULL where the
//                         host signal holds no guest state (arm64: outside translated code). On
//                         arm64 the registers are a copy, for reports: writes are not applied.
//
// Trap handlers (int3 in guest code) take a GuestContext directly: from SIGTRAP on x86 hosts, from
// bbcpu_set_trap_handler on arm64. Both leave rip past the int3, as the hardware does.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__)
#include <signal.h>
#include <sys/ucontext.h>
#include "bbcpu.h"

typedef BbGuestRegs GuestContext;
#define GUEST_SINGLE_STEP 0
#define GUEST_RAX(c) ((c)->r[0])
#define GUEST_RCX(c) ((c)->r[1])
#define GUEST_RDX(c) ((c)->r[2])
#define GUEST_RBX(c) ((c)->r[3])
#define GUEST_RSP(c) ((c)->r[4])
#define GUEST_RBP(c) ((c)->r[5])
#define GUEST_RSI(c) ((c)->r[6])
#define GUEST_RDI(c) ((c)->r[7])
#define GUEST_R8(c) ((c)->r[8])
#define GUEST_R9(c) ((c)->r[9])
#define GUEST_R10(c) ((c)->r[10])
#define GUEST_R11(c) ((c)->r[11])
#define GUEST_R12(c) ((c)->r[12])
#define GUEST_R13(c) ((c)->r[13])
#define GUEST_R14(c) ((c)->r[14])
#define GUEST_R15(c) ((c)->r[15])
#define GUEST_RIP(c) ((c)->rip)
/* rflags: in a trap handler, bbcpu's (bbcpu_trap_state); elsewhere a scratch word. */
static inline uint64_t *guest_rflags(GuestContext *c) {
    (void)c;
    static __thread uint64_t scratch;
    BbTrapState state;
    return bbcpu_trap_state(&state) && state.flags ? state.flags : &scratch;
}
#define GUEST_RFLAGS(c) (*guest_rflags(c))
static inline GuestContext *guest_context_of_signal(void *uc, GuestContext *storage) {
    return bbcpu_fault_guest_regs(uc, storage) ? storage : NULL;
}
/* The faulting instruction's host address (host code here: the guest's runs in bbcpu). */
static inline uintptr_t host_fault_pc(void *uc) {
    return (uintptr_t)((ucontext_t *)uc)->uc_mcontext->__ss.__pc;
}
static inline uint64_t guest_gpr(const GuestContext *c, int index) { return c->r[index]; }

#elif defined(__APPLE__) && defined(__x86_64__)
#include <signal.h>
#include <sys/ucontext.h>

typedef ucontext_t GuestContext;
#define GUEST_SINGLE_STEP 1
#define GUEST_RAX(c) ((c)->uc_mcontext->__ss.__rax)
#define GUEST_RCX(c) ((c)->uc_mcontext->__ss.__rcx)
#define GUEST_RDX(c) ((c)->uc_mcontext->__ss.__rdx)
#define GUEST_RBX(c) ((c)->uc_mcontext->__ss.__rbx)
#define GUEST_RSP(c) ((c)->uc_mcontext->__ss.__rsp)
#define GUEST_RBP(c) ((c)->uc_mcontext->__ss.__rbp)
#define GUEST_RSI(c) ((c)->uc_mcontext->__ss.__rsi)
#define GUEST_RDI(c) ((c)->uc_mcontext->__ss.__rdi)
#define GUEST_R8(c) ((c)->uc_mcontext->__ss.__r8)
#define GUEST_R9(c) ((c)->uc_mcontext->__ss.__r9)
#define GUEST_R10(c) ((c)->uc_mcontext->__ss.__r10)
#define GUEST_R11(c) ((c)->uc_mcontext->__ss.__r11)
#define GUEST_R12(c) ((c)->uc_mcontext->__ss.__r12)
#define GUEST_R13(c) ((c)->uc_mcontext->__ss.__r13)
#define GUEST_R14(c) ((c)->uc_mcontext->__ss.__r14)
#define GUEST_R15(c) ((c)->uc_mcontext->__ss.__r15)
#define GUEST_RIP(c) ((c)->uc_mcontext->__ss.__rip)
#define GUEST_RFLAGS(c) ((c)->uc_mcontext->__ss.__rflags)
static inline GuestContext *guest_context_of_signal(void *uc, GuestContext *storage) {
    (void)storage;
    return (GuestContext *)uc;
}
static inline uintptr_t host_fault_pc(void *uc) { return (uintptr_t)GUEST_RIP((GuestContext *)uc); }
static inline uint64_t guest_gpr(const GuestContext *c, int index) {
    const uint64_t r[16] = {GUEST_RAX(c), GUEST_RCX(c), GUEST_RDX(c), GUEST_RBX(c), GUEST_RSP(c), GUEST_RBP(c),
                            GUEST_RSI(c), GUEST_RDI(c), GUEST_R8(c), GUEST_R9(c), GUEST_R10(c), GUEST_R11(c),
                            GUEST_R12(c), GUEST_R13(c), GUEST_R14(c), GUEST_R15(c)};
    return r[index];
}

#else /* x86-64 Linux */
#include <ucontext.h>

typedef ucontext_t GuestContext;
#define GUEST_SINGLE_STEP 1
#define GUEST_RAX(c) ((c)->uc_mcontext.gregs[REG_RAX])
#define GUEST_RCX(c) ((c)->uc_mcontext.gregs[REG_RCX])
#define GUEST_RDX(c) ((c)->uc_mcontext.gregs[REG_RDX])
#define GUEST_RBX(c) ((c)->uc_mcontext.gregs[REG_RBX])
#define GUEST_RSP(c) ((c)->uc_mcontext.gregs[REG_RSP])
#define GUEST_RBP(c) ((c)->uc_mcontext.gregs[REG_RBP])
#define GUEST_RSI(c) ((c)->uc_mcontext.gregs[REG_RSI])
#define GUEST_RDI(c) ((c)->uc_mcontext.gregs[REG_RDI])
#define GUEST_R8(c) ((c)->uc_mcontext.gregs[REG_R8])
#define GUEST_R9(c) ((c)->uc_mcontext.gregs[REG_R9])
#define GUEST_R10(c) ((c)->uc_mcontext.gregs[REG_R10])
#define GUEST_R11(c) ((c)->uc_mcontext.gregs[REG_R11])
#define GUEST_R12(c) ((c)->uc_mcontext.gregs[REG_R12])
#define GUEST_R13(c) ((c)->uc_mcontext.gregs[REG_R13])
#define GUEST_R14(c) ((c)->uc_mcontext.gregs[REG_R14])
#define GUEST_R15(c) ((c)->uc_mcontext.gregs[REG_R15])
#define GUEST_RIP(c) ((c)->uc_mcontext.gregs[REG_RIP])
#define GUEST_RFLAGS(c) ((c)->uc_mcontext.gregs[REG_EFL])
static inline GuestContext *guest_context_of_signal(void *uc, GuestContext *storage) {
    (void)storage;
    return (GuestContext *)uc;
}
static inline uintptr_t host_fault_pc(void *uc) { return (uintptr_t)GUEST_RIP((GuestContext *)uc); }
static inline uint64_t guest_gpr(const GuestContext *c, int index) {
    static const int reg[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    return (uint64_t)c->uc_mcontext.gregs[reg[index]];
}
#endif
