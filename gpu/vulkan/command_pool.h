// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapters over `bine-sdk/include/bine/gpu_vulkan_abi.h` for primary and
// secondary transient command buffer pools.
#pragma once

#include <bine/gpu_vulkan_abi.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;
class Semaphore;

class CommandPool {
public:
    CommandPool(const Instance& instance, Semaphore* timeline);
    ~CommandPool() {
        if (handle_ != nullptr && api_ != nullptr) {
            api_->command_pool_destroy(handle_);
        }
    }

    CommandPool(const CommandPool&) = delete;
    CommandPool& operator=(const CommandPool&) = delete;

    [[nodiscard]] vk::CommandBuffer Commit() {
        return vk::CommandBuffer{
            static_cast<VkCommandBuffer>(api_->command_pool_commit(handle_))};
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkCommandPoolHandle handle_{nullptr};
};

class SecondaryCommandPool {
public:
    SecondaryCommandPool(const Instance& instance, Semaphore* timeline);
    ~SecondaryCommandPool() {
        if (handle_ != nullptr && api_ != nullptr) {
            api_->secondary_command_pool_destroy(handle_);
        }
    }

    SecondaryCommandPool(const SecondaryCommandPool&) = delete;
    SecondaryCommandPool& operator=(const SecondaryCommandPool&) = delete;

    [[nodiscard]] vk::CommandBuffer Commit() {
        return vk::CommandBuffer{
            static_cast<VkCommandBuffer>(api_->secondary_command_pool_commit(handle_))};
    }

    void Release(vk::CommandBuffer buffer) {
        api_->secondary_command_pool_release(
            handle_, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(buffer)));
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkSecondaryCommandPoolHandle handle_{nullptr};
};

} // namespace Vulkan
