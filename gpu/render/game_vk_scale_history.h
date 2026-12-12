// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace Vulkan::GameVkDirect {

// A worker recording a slice can be a frame ahead of the live pass. Remember
// which scale class the executor actually saw for this pipeline. A collision,
// a recycled pointer or a multi-use pipeline can only cause a prediction miss:
// ExecuteGameVkSpan still checks the exact scale before accepting the span.
struct ScaleHistory {
    enum class Mode : std::uintptr_t { Unknown, Native, Scene };

    static Mode Predict(const void* pipeline) noexcept {
        const auto key = reinterpret_cast<std::uintptr_t>(pipeline);
        const auto entry = Slot(key).load(std::memory_order_relaxed);
        return (entry & ~std::uintptr_t{3}) == key ? Mode(entry & 3) : Mode::Unknown;
    }

    static void Observe(const void* pipeline, Mode mode) noexcept {
        const auto key = reinterpret_cast<std::uintptr_t>(pipeline);
        auto& slot = Slot(key);
        const auto value = key | std::uintptr_t(mode);
        if (slot.load(std::memory_order_relaxed) != value) {
            slot.store(value, std::memory_order_relaxed);
        }
    }

private:
    static std::atomic<std::uintptr_t>& Slot(std::uintptr_t key) noexcept {
        static std::array<std::atomic<std::uintptr_t>, 4096> history{};
        return history[((key >> 5) ^ (key >> 16)) % history.size()];
    }
};

} // namespace Vulkan::GameVkDirect
