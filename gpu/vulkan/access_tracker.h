// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for disjoint
// buffer/memory range hazard tracking (`AccessTracker`), with inline empty/bounding-box fast paths
// so empty barriers and out-of-bounds checks incur 0 ns cross-DSO overhead.
#pragma once

#include <algorithm>
#include <array>

#include <bine/gpu_vulkan_abi.h>

#include "common/types.h"

namespace Vulkan {

class AccessTracker {
public:
    enum class Kind : u32 {
        Read = BINE_VK_ACCESS_READ,
        Write = BINE_VK_ACCESS_WRITE,
    };

    AccessTracker() noexcept : api_{bine_gpu_vulkan_get_api()} {}

    ~AccessTracker() {
        if (handle_ != nullptr && api_ != nullptr) {
            api_->access_tracker_destroy(handle_);
        }
    }

    AccessTracker(const AccessTracker&) = delete;
    AccessTracker& operator=(const AccessTracker&) = delete;

    AccessTracker(AccessTracker&& other) noexcept
        : api_{other.api_},
          handle_{other.handle_},
          min_pos_{other.min_pos_},
          max_pos_{other.max_pos_},
          has_kind_{other.has_kind_},
          empty_{other.empty_} {
        other.handle_ = nullptr;
        other.empty_ = true;
        other.has_kind_ = {false, false};
    }

    AccessTracker& operator=(AccessTracker&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr && api_ != nullptr) {
                api_->access_tracker_destroy(handle_);
            }
            api_ = other.api_;
            handle_ = other.handle_;
            min_pos_ = other.min_pos_;
            max_pos_ = other.max_pos_;
            has_kind_ = other.has_kind_;
            empty_ = other.empty_;
            other.handle_ = nullptr;
            other.empty_ = true;
            other.has_kind_ = {false, false};
        }
        return *this;
    }

    [[nodiscard]] bool Overlaps(u64 resource, u64 first, u64 last, Kind kind) const {
        if (empty_ || handle_ == nullptr) [[likely]] {
            return false;
        }
        const u32 k = static_cast<u32>(kind);
        if (!has_kind_[k] || last < min_pos_[k] || first > max_pos_[k]) {
            return false;
        }
        return api_->access_tracker_overlaps(handle_, resource, first, last, k) != 0;
    }

    void Insert(u64 resource, u64 first, u64 last, Kind kind) {
        if (handle_ == nullptr) [[unlikely]] {
            (void)api_->access_tracker_create(&handle_);
        }
        const u32 k = static_cast<u32>(kind);
        if (!has_kind_[k]) {
            has_kind_[k] = true;
            min_pos_[k] = first;
            max_pos_[k] = last;
        } else {
            min_pos_[k] = std::min(min_pos_[k], first);
            max_pos_[k] = std::max(max_pos_[k], last);
        }
        empty_ = false;
        api_->access_tracker_insert(handle_, resource, first, last, k);
    }

    void Clear() {
        if (empty_) {
            return;
        }
        if (handle_ != nullptr) {
            api_->access_tracker_clear(handle_);
        }
        has_kind_ = {false, false};
        min_pos_ = {~0ull, ~0ull};
        max_pos_ = {0ull, 0ull};
        empty_ = true;
    }

    [[nodiscard]] bool Empty() const noexcept {
        return empty_;
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkAccessTrackerHandle handle_{nullptr};
    std::array<u64, 2> min_pos_{~0ull, ~0ull};
    std::array<u64, 2> max_pos_{0ull, 0ull};
    std::array<bool, 2> has_kind_{false, false};
    bool empty_{true};
};

} // namespace Vulkan
