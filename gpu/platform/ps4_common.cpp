// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
#include "platform/ps4_common.h"

#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <ucontext.h>
#endif

namespace BinePs4 {

const void* GetRip(const void* ctx) noexcept {
#ifdef _WIN32
    const auto* c = static_cast<const CONTEXT*>(ctx);
    return reinterpret_cast<const void*>(c->Rip);
#elif defined(__x86_64__)
    const auto* uc = static_cast<const ucontext_t*>(ctx);
    return reinterpret_cast<const void*>(uc->uc_mcontext.gregs[REG_RIP]);
#else
    (void)ctx;
    return nullptr;
#endif
}

void SetCurrentThreadName(const char* name) noexcept {
    if (!name) return;
#ifdef _WIN32
    wchar_t wide[64]{};
    for (int i = 0; i < 63 && name[i]; ++i) {
        wide[i] = static_cast<unsigned char>(name[i]);
    }
    SetThreadDescription(GetCurrentThread(), wide);
#else
    char trimmed[16]{};
    for (std::size_t i = 0; i < 15 && name[i]; ++i) {
        trimmed[i] = name[i];
    }
    pthread_setname_np(pthread_self(), trimmed);
#endif
}

void SleepUntil(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto spin_threshold = std::chrono::microseconds(200);
    const auto now = std::chrono::steady_clock::now();
    if (deadline <= now) return;
    if (deadline - now > spin_threshold) {
        std::this_thread::sleep_until(deadline - spin_threshold);
    }
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
}

void AccurateSleep(std::chrono::nanoseconds duration, std::chrono::steady_clock::time_point* base,
                   bool precise) noexcept {
    const auto start = base ? *base : std::chrono::steady_clock::now();
    const auto target = start + duration;
    if (base) {
        *base = target;
    }
    if (precise) {
        SleepUntil(target);
    } else {
        std::this_thread::sleep_until(target);
    }
}

} // namespace BinePs4
