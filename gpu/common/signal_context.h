// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: what a SIGSEGV handler needs from its ucontext (x86-64 Linux, macOS).
#pragma once

#include <sys/ucontext.h>

#include "common/types.h"

namespace Common {

/// The faulting instruction. On arm64 macOS that is the host's: the guest runs through bbcpu, so
/// a fault in its code stops in bbcpu's translation (callers that need the guest instruction
/// read it from bbcpu).
inline void* GetRip(void* context) {
#if defined(__APPLE__) && defined(__aarch64__)
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__pc);
#elif defined(__APPLE__)
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__rip);
#else
    return reinterpret_cast<void*>(static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_RIP]);
#endif
}

/// The stack pointer and the frame pointer at the fault (rsp/rbp; on arm64 the host's sp and x29,
/// which describe bbcpu's frames, not the guest's).
inline u64 GetRsp(void* context) {
#if defined(__APPLE__) && defined(__aarch64__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__sp;
#elif defined(__APPLE__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__rsp;
#else
    return u64(static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_RSP]);
#endif
}
inline u64 GetRbp(void* context) {
#if defined(__APPLE__) && defined(__aarch64__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__fp;
#elif defined(__APPLE__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__ss.__rbp;
#else
    return u64(static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_RBP]);
#endif
}

/// The fault was a write: page fault error code bit 1 on x86-64; on arm64 the data abort's
/// syndrome (ESR), whose WnR bit (6) is set for writes.
inline bool IsWriteError(void* context) {
#if defined(__APPLE__) && defined(__aarch64__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__es.__esr & (1u << 6);
#elif defined(__APPLE__)
    return static_cast<ucontext_t*>(context)->uc_mcontext->__es.__err & 0x2;
#else
    return static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_ERR] & 0x2;
#endif
}

} // namespace Common
