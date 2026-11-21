// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the owner of Scheduler::submit_mutex, for the GPU watchdog.

#include "render/submit_mutex.h"

#include <chrono>
#include <cstdio>

#include <fmt/format.h>

#include "common/types.h"
#include "shim/bb_env.h"

#if defined(_WIN32)
#include "bbport_win32.h"
#else
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Vulkan {

namespace {

u64 NowNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

std::string ThreadName(u32 tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/comm", tid);
    std::string name = "?";
    if (FILE* file = std::fopen(path, "r")) {
        char buffer[32]{};
        if (std::fgets(buffer, sizeof(buffer), file)) {
            name = buffer;
            if (!name.empty() && name.back() == '\n') {
                name.pop_back();
            }
        }
        std::fclose(file);
    }
    return name;
}

} // namespace

bool WatchdogDiagEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GPU_WATCHDOG_STACKS");
    return enabled;
}

SubmitMutex& QueueMutex() {
    static SubmitMutex mutex;
    return mutex;
}

void SubmitMutex::SetOwner(const char* where) noexcept {
    owner_where.store(where, std::memory_order_relaxed);
    owner_since_ns.store(NowNs(), std::memory_order_relaxed);
    owner_tid.store(std::uint32_t(gettid()), std::memory_order_release);
}

void SubmitMutex::lock(const char* where) noexcept {
    if (!WatchdogDiagEnabled()) {
        mutex.lock();
        return;
    }
    waiters.fetch_add(1, std::memory_order_relaxed);
    mutex.lock();
    waiters.fetch_sub(1, std::memory_order_relaxed);
    SetOwner(where);
}

void SubmitMutex::unlock() noexcept {
    if (WatchdogDiagEnabled()) {
        owner_tid.store(0, std::memory_order_release);
        owner_where.store(nullptr, std::memory_order_relaxed);
        owner_since_ns.store(0, std::memory_order_relaxed);
    }
    mutex.unlock();
}

bool SubmitMutex::try_lock() noexcept {
    if (!mutex.try_lock()) {
        return false;
    }
    if (WatchdogDiagEnabled()) {
        SetOwner("(try_lock)");
    }
    return true;
}

std::string SubmitMutex::Describe() const {
    // A sequence of two tid reads with the fields between them: a hand-over during the read
    // would otherwise print the old owner with the new owner's call site and duration.
    for (int attempt = 0; attempt < 3; ++attempt) {
        const u32 tid = u32(owner_tid.load(std::memory_order_acquire));
        const char* where = owner_where.load(std::memory_order_relaxed);
        const u64 since = u64(owner_since_ns.load(std::memory_order_relaxed));
        if (u32(owner_tid.load(std::memory_order_acquire)) != tid) {
            continue;
        }
        if (tid == 0) {
            const u32 waiting = waiters.load(std::memory_order_relaxed);
            return waiting == 0 ? std::string{"free"}
                                : fmt::format("free, {} thread(s) waiting", waiting);
        }
        const u64 held_ns = since == 0 ? 0 : NowNs() - since;
        char buffer[256];
        std::snprintf(buffer, sizeof(buffer),
                      "held by thread %u (%s) from %s for %.1f ms, %u waiting", tid,
                      ThreadName(tid).c_str(), where != nullptr ? where : "?",
                      double(held_ns) / 1'000'000.0,
                      unsigned(waiters.load(std::memory_order_relaxed)));
        return buffer;
    }
    return "changing owner";
}

} // namespace Vulkan
