// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine vulkan: timeline semaphore tracking GPU submission ticks.
#pragma once

#include <atomic>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

class Semaphore {
public:
    explicit Semaphore(const Instance& vk_instance);
    ~Semaphore();

    void Refresh();
    void Wait(u64 tick);

    [[nodiscard]] u64 KnownGpuTick() const noexcept {
        return gpu_tick.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return gpu_tick.load(std::memory_order_acquire) >= tick;
    }

    [[nodiscard]] u64 NextTick() noexcept {
        return current_tick.fetch_add(1u, std::memory_order_release);
    }

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return current_tick.load(std::memory_order_acquire);
    }

    [[nodiscard]] vk::Semaphore Handle() const noexcept {
        return *semaphore;
    }

private:
    const Instance& instance;
    vk::UniqueSemaphore semaphore{};
    std::atomic<u64> current_tick{1u};
    std::atomic<u64> gpu_tick{0u};
    std::atomic<s64> last_read_tsc{0};
};

} // namespace Vulkan
