// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `SubmitMutex` & `QueueMutex` over `BineGpuRenderApi`.

#include "render/submit_mutex.h"

#include <array>

#include "render/render_abi_loader.h"
#include "shim/bb_env.h"

namespace Vulkan {

bool WatchdogDiagEnabled() noexcept {
    static const bool enabled = [] {
        const bool on = bb_env_on("BB_GPU_WATCHDOG_STACKS") != 0;
        RenderAbi::RequireRenderApi()->submit_mutex_set_watchdog_diag(on ? 1 : 0);
        return on;
    }();
    return enabled;
}

BineGpuSubmitMutexHandle BorrowSchedulerSubmitMutexHandle() noexcept {
    (void)WatchdogDiagEnabled();
    return RenderAbi::RequireRenderApi()->scheduler_submit_mutex_get();
}

SubmitMutex& QueueMutex() {
    (void)WatchdogDiagEnabled();
    static SubmitMutex mutex{RenderAbi::RequireRenderApi()->queue_mutex_get(),
                             SubmitMutex::BorrowTag{}};
    return mutex;
}

SubmitMutex::SubmitMutex() noexcept {
    (void)WatchdogDiagEnabled();
    handle_ = RenderAbi::RequireRenderApi()->submit_mutex_create();
    owns_ = true;
}

SubmitMutex::SubmitMutex(BineGpuSubmitMutexHandle borrowed, BorrowTag) noexcept
    : handle_{borrowed}, owns_{false} {
    (void)WatchdogDiagEnabled();
}

SubmitMutex::~SubmitMutex() {
    if (owns_ && handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->submit_mutex_destroy(handle_);
        handle_ = nullptr;
    }
}

void SubmitMutex::lock(const char* where) noexcept {
    (void)WatchdogDiagEnabled();
    RenderAbi::RequireRenderApi()->submit_mutex_lock(handle_, where);
}

void SubmitMutex::unlock() noexcept {
    RenderAbi::RequireRenderApi()->submit_mutex_unlock(handle_);
}

bool SubmitMutex::try_lock() noexcept {
    (void)WatchdogDiagEnabled();
    return RenderAbi::RequireRenderApi()->submit_mutex_try_lock(handle_) != 0;
}

std::string SubmitMutex::Describe() const {
    std::array<char, 256> buf{};
    const uint32_t len = RenderAbi::RequireRenderApi()->submit_mutex_describe(
        handle_, buf.data(), static_cast<uint32_t>(buf.size()));
    return std::string(buf.data(), len);
}

} // namespace Vulkan
