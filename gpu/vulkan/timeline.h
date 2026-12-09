// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for timeline
// semaphore tracking. Hot-path tick queries (`KnownGpuTick`, `IsFree`, `NextTick`, `CurrentTick`,
// `Handle`, and throttled `Refresh`) operate inline on `BineVkTimelineSharedState` with 0 ns ABI
// overhead.
#pragma once

#include <atomic>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <x86intrin.h>
#endif

#include <bine/gpu_vulkan_abi.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

class Semaphore {
public:
    explicit Semaphore(const Instance& vk_instance);
    ~Semaphore();

    Semaphore(const Semaphore&) = delete;
    Semaphore& operator=(const Semaphore&) = delete;

    void Refresh() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        const s64 min_interval = state_->poll_tsc_interval;
        if (min_interval > 0) [[likely]] {
            const s64 now_tsc = static_cast<s64>(__rdtsc());
            const s64 last_tsc =
                std::atomic_ref<const s64>(state_->last_read_tsc).load(std::memory_order_relaxed);
            if ((now_tsc - last_tsc) < min_interval) [[likely]] {
                return;
            }
        }
#endif
        api_->timeline_refresh(handle_);
    }

    void Wait(u64 tick) {
        if (IsFree(tick)) [[likely]] {
            return;
        }
        api_->timeline_wait(handle_, tick);
    }

    [[nodiscard]] u64 KnownGpuTick() const noexcept {
        return std::atomic_ref<const u64>(state_->gpu_tick).load(std::memory_order_acquire);
    }

    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return KnownGpuTick() >= tick;
    }

    [[nodiscard]] u64 NextTick() noexcept {
        return std::atomic_ref<u64>(state_->current_tick).fetch_add(1u, std::memory_order_release);
    }

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return std::atomic_ref<const u64>(state_->current_tick).load(std::memory_order_acquire);
    }

    [[nodiscard]] vk::Semaphore Handle() const noexcept {
        return vk::Semaphore{static_cast<VkSemaphore>(state_->semaphore)};
    }

    [[nodiscard]] BineVkTimelineHandle AbiHandle() const noexcept {
        return handle_;
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkTimelineHandle handle_{nullptr};
    BineVkTimelineSharedState* state_{nullptr};
};

} // namespace Vulkan
