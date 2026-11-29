// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/timeline.h"

#include "vulkan/instance.h"
#include "shim/bine_host_bridge.h"
#include "shim/bb_env.h"
#include "render/vk_submit_sync.h"
#include "render/vk_breadcrumbs.h"
#include "common/assert.h"

#include <chrono>
#include <thread>
#include <cstdio>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#include <limits>
#include <cstdlib>

namespace Vulkan {

namespace {

void AdvanceAtomicMax(std::atomic<u64>& target, u64 candidate) noexcept {
    u64 prev = target.load(std::memory_order_acquire);
    while (prev < candidate &&
           !target.compare_exchange_weak(prev, candidate, std::memory_order_release,
                                         std::memory_order_acquire)) {
    }
}

[[nodiscard]] s64 ComputePollTscInterval() {
    static const s64 poll_ticks = [] {
        const char* env = bb_env("BB_TIMELINE_POLL_US");
        const s64 us = (env && *env) ? static_cast<s64>(std::strtoll(env, nullptr, 10)) : 50ll;
        const double ns = static_cast<double>(us) * 1000.0;
        return static_cast<s64>(ns * static_cast<double>(BineHost::TscFrequency()) / 1e9);
    }();
    return poll_ticks;
}

void LogTimelineStall(u64 tick, std::chrono::steady_clock::time_point started, u64 rec, u64 done,
                      vk::Semaphore handle, vk::Result status) {
    const auto elapsed_s =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started)
            .count();
    const auto raw_handle = static_cast<unsigned long long>(
        reinterpret_cast<std::uintptr_t>(static_cast<VkSemaphore>(handle)));
    std::printf("GPU timeline wait: tick %llu not reached after %lld s (recording %llu, GPU "
                "finished %llu, semaphore 0x%llx, wait result %s)\n",
                static_cast<unsigned long long>(tick), static_cast<long long>(elapsed_s),
                static_cast<unsigned long long>(rec), static_cast<unsigned long long>(done),
                raw_handle, vk::to_string(status).c_str());
    std::fflush(stdout);
}

u64 ReadCounterChecked(const Instance& vk_instance, vk::Semaphore handle) {
    const auto [result, counter] = vk_instance.GetDevice().getSemaphoreCounterValue(handle);
    if (result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("reading the GPU progress");
    }
    ASSERT_MSG(result == vk::Result::eSuccess, "timeline value: {}", vk::to_string(result));
    return counter;
}

} // namespace

Semaphore::Semaphore(const Instance& vk_instance) : instance{vk_instance} {
    vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> chain{
        vk::SemaphoreCreateInfo{},
        vk::SemaphoreTypeCreateInfo{.semaphoreType = vk::SemaphoreType::eTimeline,
                                    .initialValue = 0ull},
    };
    auto [status, handle] =
        instance.GetDevice().createSemaphoreUnique(chain.get<vk::SemaphoreCreateInfo>());
    ASSERT_MSG(status == vk::Result::eSuccess, "timeline semaphore: {}", vk::to_string(status));
    semaphore = std::move(handle);
    SubmitSync::NoteTimeline(*semaphore);
}

Semaphore::~Semaphore() = default;

void Semaphore::Refresh() {
    const s64 min_interval = ComputePollTscInterval();
    if (min_interval > 0) {
        const s64 current_tsc = static_cast<s64>(__rdtsc());
        s64 cached_tsc = last_read_tsc.load(std::memory_order_relaxed);
        if ((current_tsc - cached_tsc) < min_interval) {
            return;
        }
        if (!last_read_tsc.compare_exchange_strong(cached_tsc, current_tsc,
                                                   std::memory_order_relaxed)) {
            return;
        }
    }
    AdvanceAtomicMax(gpu_tick, ReadCounterChecked(instance, *semaphore));
}

void Semaphore::Wait(u64 tick) {
    if (IsFree(tick)) {
        return;
    }
    Refresh();
    if (IsFree(tick)) {
        return;
    }

    const bool use_watchdog = bb_env_on("BB_TICK_WAIT_WATCHDOG") != 0;
    const u64 timeout_ns = use_watchdog ? 1'000'000'000ull : std::numeric_limits<u64>::max();
    const auto begin_tp = std::chrono::steady_clock::now();
    auto next_report = begin_tp + std::chrono::seconds{5};

    const vk::Semaphore raw_sem = *semaphore;
    vk::SemaphoreWaitInfo wait_info{};
    wait_info.pValues = &tick;
    wait_info.pSemaphores = &raw_sem;
    wait_info.semaphoreCount = 1u;

    while (true) {
        const vk::Result st = instance.GetDevice().waitSemaphores(&wait_info, timeout_ns);
        if (st == vk::Result::eSuccess) {
            break;
        }
        if (st == vk::Result::eErrorDeviceLost) {
            Breadcrumbs::ReportDeviceLost("waiting for a submission");
            ASSERT_MSG(false, "Device lost while waiting for a submission");
        }
        if (st != vk::Result::eTimeout) {
            ASSERT_MSG(false, "timeline wait: {}", vk::to_string(st));
        }
        if (!use_watchdog) {
            continue;
        }
        if (const auto now_tp = std::chrono::steady_clock::now(); now_tp >= next_report) {
            next_report = now_tp + std::chrono::seconds{5};
            LogTimelineStall(tick, begin_tp, CurrentTick(), KnownGpuTick(), raw_sem, st);
        }
    }

    AdvanceAtomicMax(gpu_tick, tick);
    Refresh();
}

} // namespace Vulkan
