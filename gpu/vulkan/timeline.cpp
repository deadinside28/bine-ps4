// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/timeline.h"
#include "shim/bb_env.h"

#include <chrono>
#include <cstdlib>
#include <thread>

#include <limits>
#include <x86intrin.h>

#include "common/assert.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_submit_sync.h"
#include "vulkan/instance.h"

extern "C" uint64_t runtime_tsc_frequency(void);

namespace Vulkan {

Semaphore::Semaphore(const Instance& instance_) : instance{instance_} {
    const vk::StructureChain create_info = {
        vk::SemaphoreCreateInfo{},
        vk::SemaphoreTypeCreateInfo{
            .semaphoreType = vk::SemaphoreType::eTimeline,
            .initialValue = 0,
        },
    };
    auto [result, created] = instance.GetDevice().createSemaphoreUnique(create_info.get());
    ASSERT_MSG(result == vk::Result::eSuccess, "timeline semaphore: {}", vk::to_string(result));
    semaphore = std::move(created);
    SubmitSync::NoteTimeline(*semaphore);
}

Semaphore::~Semaphore() = default;

void Semaphore::Refresh() {
    static const s64 poll_ns = [] {
        const char* env = bb_env("BB_TIMELINE_POLL_US");
#ifdef _WIN32
        const s64 fallback = 50;
#else
        const s64 fallback = 50; // RADV: an ioctl a read (8.6 % of the Deck's recording thread)
#endif
        return (env && *env ? s64(std::strtoll(env, nullptr, 10)) : fallback) * 1000;
    }();
    // In time stamp counter ticks: a clock read through libc was ~1.6 % of the Deck's recording
    // thread (callers check the GPU's progress thousands of times a frame).
    static const s64 poll_ticks = s64(double(poll_ns) * double(runtime_tsc_frequency()) / 1e9);
    if (poll_ticks > 0) {
        const s64 now = s64(__rdtsc());
        s64 last = last_read_tsc.load(std::memory_order_relaxed);
        if (now - last < poll_ticks ||
            !last_read_tsc.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
            return; // read a moment ago (or by another thread now)
        }
    }
    const auto [result, value] = instance.GetDevice().getSemaphoreCounterValue(*semaphore);
    if (result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("reading the GPU progress");
    }
    ASSERT_MSG(result == vk::Result::eSuccess, "timeline value: {}", vk::to_string(result));
    // Raise the known tick, never lower it (several threads refresh).
    u64 known = gpu_tick.load(std::memory_order_acquire);
    while (known < value &&
           !gpu_tick.compare_exchange_weak(known, value, std::memory_order_release,
                                           std::memory_order_acquire)) {
    }
}

void Semaphore::Wait(u64 tick) {
    if (IsFree(tick)) {
        return;
    }
    Refresh();
    if (IsFree(tick)) {
        return;
    }
    const vk::Semaphore handle = *semaphore;
    const vk::SemaphoreWaitInfo wait{
        .semaphoreCount = 1,
        .pSemaphores = &handle,
        .pValues = &tick,
    };
    // BB_TICK_WAIT_WATCHDOG: an eternal wait (an inverted or lost submission, a wait for a signal
    // behind it in the same queue) prints what the ticks are instead of hanging silently.
    static const bool watchdog = bb_env_on("BB_TICK_WAIT_WATCHDOG") != 0;
    const u64 timeout = watchdog ? 1'000'000'000ull : std::numeric_limits<u64>::max();
    const auto start = std::chrono::steady_clock::now();
    auto next_report = start + std::chrono::seconds(5);
    for (;;) {
        const vk::Result result = instance.GetDevice().waitSemaphores(&wait, timeout);
        if (result == vk::Result::eSuccess) {
            break;
        }
        if (result == vk::Result::eErrorDeviceLost) {
            Breadcrumbs::ReportDeviceLost("waiting for a submission");
            ASSERT_MSG(false, "Device lost while waiting for a submission");
        }
        if (!watchdog) {
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_report) {
            next_report = now + std::chrono::seconds(5);
            std::printf("GPU timeline wait: tick %llu not reached after %lld s (recording %llu, GPU "
                        "finished %llu, semaphore 0x%llx, wait result %s)\n",
                        (unsigned long long)tick,
                        (long long)std::chrono::duration_cast<std::chrono::seconds>(now - start)
                            .count(),
                        (unsigned long long)CurrentTick(),
                        (unsigned long long)KnownGpuTick(),
                        (unsigned long long)u64(static_cast<VkSemaphore>(handle)),
                        vk::to_string(result).c_str());
            std::fflush(stdout);
        }
        if (result != vk::Result::eTimeout) {
            // Not a timeout and not a loss: the driver returned something else and a tight loop
            // would spin on it.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    // waitSemaphores proved the GPU passed `tick`, but Refresh may return without an ioctl (the
    // poll throttle) and leave the known tick low: the caller's IsFree(tick) right after the wait
    // must not see that. Raise to the waited value here; other threads may have read past it.
    u64 known = gpu_tick.load(std::memory_order_acquire);
    while (known < tick &&
           !gpu_tick.compare_exchange_weak(known, tick, std::memory_order_release,
                                           std::memory_order_acquire)) {
    }
    Refresh();
}

} // namespace Vulkan
