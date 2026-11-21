// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Scheduler::submit_mutex with its owner recorded, and the mutex that externally
// synchronizes every call on a VkQueue.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace Vulkan {

/// BB_GPU_WATCHDOG_STACKS=1: the GPU watchdog report carries the ordered submission's stage, the
/// mutex owners and every thread's stack. Off: none of it is recorded, so the hot paths only pay
/// this one branch.
bool WatchdogDiagEnabled() noexcept;

/// A mutex that records who holds it, from which call site and for how long: when the GPU
/// watchdog sees a recorded submission not handed to the queue, this names the thread and the
/// call that keeps the submitting task out. Those threads are not signal handlers, so a clock
/// read and a few atomic stores per lock are affordable next to a driver call.
class SubmitMutex {
public:
    void lock(const char* bine_where) noexcept;
    void unlock() noexcept;
    [[nodiscard]] bool try_lock() noexcept;

    /// For generic lockable users (`std::scoped_lock`): no call site recorded.
    void lock() noexcept { lock("(std::scoped_lock)"); }

    /// "free" or "held by thread <tid> (<comm>) from <where> for <ms>, <n> waiting".
    [[nodiscard]] std::string Describe() const;

private:
    void SetOwner(const char* bine_where) noexcept;

    std::mutex mutex;
    // Per object: submit_mutex and QueueMutex are held nested, so shared owner state would
    // report the inner lock's owner as the outer one (or clear it on the inner unlock).
    std::atomic<std::uint32_t> owner_tid{0};
    std::atomic<std::uint64_t> owner_since_ns{0};
    std::atomic<const char*> owner_where{nullptr};
    std::atomic<std::uint32_t> waiters{0};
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
/// device-wide vkDeviceWaitIdle: Vulkan requires it, and two threads must never enter the driver
/// on the same queue at once. Kept apart from submit_mutex: the present queue is the graphics
/// queue, and the recorded owner lets the GPU watchdog name a present or a submission that keeps
/// the other one out.
SubmitMutex& QueueMutex();

} // namespace Vulkan
