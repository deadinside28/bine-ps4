// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for `SubmitMutex`
// (`Scheduler::submit_mutex` and global `QueueMutex()`).
#pragma once

#include <string>

#include <bine/gpu_render_abi.h>

namespace Vulkan {

/// BB_GPU_WATCHDOG_STACKS=1: the GPU watchdog report carries the ordered submission's stage, the
/// mutex owners and every thread's stack.
bool WatchdogDiagEnabled() noexcept;

/// Owner-tracking mutex backed by `BineCore::Render::SubmitMutex` over `BineGpuRenderApi`.
class SubmitMutex {
public:
    struct BorrowTag {};

    SubmitMutex() noexcept;
    SubmitMutex(BineGpuSubmitMutexHandle borrowed, BorrowTag) noexcept;
    ~SubmitMutex();

    SubmitMutex(const SubmitMutex&) = delete;
    SubmitMutex& operator=(const SubmitMutex&) = delete;

    void lock(const char* bine_where) noexcept;
    void unlock() noexcept;
    [[nodiscard]] bool try_lock() noexcept;

    /// For generic lockable users (`std::scoped_lock`): no call site recorded.
    void lock() noexcept { lock("(std::scoped_lock)"); }

    /// "free" or "held by thread <tid> (<comm>) from <where> for <ms>, <n> waiting".
    [[nodiscard]] std::string Describe() const;

    [[nodiscard]] BineGpuSubmitMutexHandle AbiHandle() const noexcept { return handle_; }

private:
    BineGpuSubmitMutexHandle handle_{nullptr};
    bool owns_{false};
};

/// Scoped lock naming the call site for SubmitMutex::Describe.
class SubmitLock {
public:
    SubmitLock(SubmitMutex& bine_mutex, const char* bine_where) : mutex(bine_mutex) {
        mutex.lock(bine_where);
    }
    ~SubmitLock() { mutex.unlock(); }
    SubmitLock(const SubmitLock&) = delete;
    SubmitLock& operator=(const SubmitLock&) = delete;

private:
    SubmitMutex& mutex;
};

/// External synchronization of VkQueue calls (submit2, presentKHR, bindSparse) and of the
/// device-wide vkDeviceWaitIdle: shared with `BineCore` via `queue_mutex_get()`.
SubmitMutex& QueueMutex();

/// Shared `Scheduler::submit_mutex` singleton backed by `BineCore` (`scheduler_submit_mutex_get`).
BineGpuSubmitMutexHandle BorrowSchedulerSubmitMutexHandle() noexcept;

} // namespace Vulkan
