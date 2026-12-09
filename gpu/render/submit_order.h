// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_SUBMIT_ORDER: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for
// `SubmitOrderGate`, keeping timeline tick acquisition and ordered submission enqueue atomic.
#pragma once

#include <mutex>

#include <bine/gpu_render_abi.h>

#include "common/types.h"
#include "render/render_abi_loader.h"

namespace Vulkan {

class SubmitOrderGate {
public:
    explicit SubmitOrderGate(bool bine_enabled) noexcept
        : enabled_{bine_enabled},
          handle_{RenderAbi::RequireRenderApi()->submit_order_create(bine_enabled ? 1 : 0)} {}

    ~SubmitOrderGate() {
        if (handle_ != nullptr) {
            RenderAbi::RequireRenderApi()->submit_order_destroy(handle_);
            handle_ = nullptr;
        }
    }

    SubmitOrderGate(const SubmitOrderGate&) = delete;
    SubmitOrderGate& operator=(const SubmitOrderGate&) = delete;

    /// BB_SUBMIT_ORDER.
    [[nodiscard]] bool Enabled() const noexcept {
        return enabled_;
    }

    void lock() noexcept {
        if (handle_ != nullptr) {
            RenderAbi::RequireRenderApi()->submit_order_lock(handle_);
        }
    }

    void unlock() noexcept {
        if (handle_ != nullptr) {
            RenderAbi::RequireRenderApi()->submit_order_unlock(handle_);
        }
    }

    /// Scoped lock held from taking the timeline tick to enqueueing the ordered submission task.
    [[nodiscard]] std::unique_lock<SubmitOrderGate> Lock() {
        return enabled_ ? std::unique_lock<SubmitOrderGate>{*this}
                        : std::unique_lock<SubmitOrderGate>{};
    }

private:
    bool enabled_{false};
    BineGpuSubmitOrderHandle handle_{nullptr};
};

} // namespace Vulkan
