// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for batched
// update-after-bind descriptor set allocation and timeline-gated pool recycling.
#pragma once

#include <span>

#include <bine/gpu_vulkan_abi.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;
class Semaphore;

class DescriptorHeap {
public:
    DescriptorHeap(const Instance& vk_instance, Semaphore* timeline_sem,
                   std::span<const vk::DescriptorPoolSize> sizes, u32 max_sets_per_pool = 1024);
    ~DescriptorHeap() {
        if (handle_ != nullptr && api_ != nullptr) {
            api_->descriptor_heap_destroy(handle_);
        }
    }

    DescriptorHeap(const DescriptorHeap&) = delete;
    DescriptorHeap& operator=(const DescriptorHeap&) = delete;

    [[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout) {
        const BineGpuVkDescriptorSet set = api_->descriptor_heap_commit(
            handle_,
            static_cast<BineGpuVkDescriptorSetLayout>(static_cast<VkDescriptorSetLayout>(layout)));
        return vk::DescriptorSet{static_cast<VkDescriptorSet>(set)};
    }

private:
    const BineGpuVulkanApi* api_{nullptr};
    BineVkDescriptorHeapHandle handle_{nullptr};
};

} // namespace Vulkan
