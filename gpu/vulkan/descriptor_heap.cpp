// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/descriptor_heap.h"

#include <array>
#include <bit>

#include "common/assert.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace Vulkan {

DescriptorHeap::DescriptorHeap(const Instance& vk_instance, Semaphore* timeline_sem,
                               std::span<const vk::DescriptorPoolSize> sizes,
                               u32 max_sets_per_pool)
    : pool_sizes_{sizes},
      sets_per_pool_{max_sets_per_pool},
      timeline_{timeline_sem},
      device_{vk_instance.GetDevice()} {
    AllocateNewPool();
}

DescriptorHeap::~DescriptorHeap() {
    device_.destroyDescriptorPool(active_pool_);
    for (const auto& [pool, retire_tick] : retired_pools_) {
        timeline_->Wait(retire_tick);
        device_.destroyDescriptorPool(pool);
    }
}

void DescriptorHeap::AllocateNewPool() {
    vk::DescriptorPoolCreateInfo pool_ci{};
    pool_ci.flags = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
    pool_ci.maxSets = sets_per_pool_;
    pool_ci.poolSizeCount = static_cast<u32>(pool_sizes_.size());
    pool_ci.pPoolSizes = pool_sizes_.data();

    const auto [res, created] = device_.createDescriptorPool(pool_ci);
    ASSERT_MSG(res == vk::Result::eSuccess, "descriptor pool: {}", vk::to_string(res));
    active_pool_ = created;
}

bool DescriptorHeap::TryAllocBatch(vk::DescriptorSetLayout layout, SetBatch& out_sets) {
    std::array<vk::DescriptorSetLayout, kBatchSize> layouts;
    layouts.fill(layout);
    out_sets.resize(kBatchSize);

    vk::DescriptorSetAllocateInfo alloc_ci{};
    alloc_ci.descriptorPool = active_pool_;
    alloc_ci.descriptorSetCount = kBatchSize;
    alloc_ci.pSetLayouts = layouts.data();

    const vk::Result res = device_.allocateDescriptorSets(&alloc_ci, out_sets.data());
    if (res == vk::Result::eSuccess) {
        return true;
    }
    ASSERT_MSG(res == vk::Result::eErrorOutOfPoolMemory ||
                   res == vk::Result::eErrorFragmentedPool,
               "descriptor set allocation: {}", vk::to_string(res));
    out_sets.clear();
    return false;
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout layout) {
    std::scoped_lock lk{lock_};
    const u64 layout_key = std::bit_cast<u64>(layout);
    auto it = free_by_layout_.try_emplace(layout_key).first;
    if (!it->second.empty()) {
        const vk::DescriptorSet recycled = it->second.back();
        it.value().pop_back();
        return recycled;
    }

    SetBatch batch;
    if (!TryAllocBatch(layout, batch)) {
        retired_pools_.emplace_back(active_pool_, timeline_->CurrentTick());
        const auto [oldest_pool, oldest_tick] = retired_pools_.front();
        if (timeline_->IsFree(oldest_tick)) {
            active_pool_ = oldest_pool;
            retired_pools_.pop_front();
            const vk::Result reset_res = device_.resetDescriptorPool(active_pool_);
            ASSERT_MSG(reset_res == vk::Result::eSuccess, "descriptor pool reset: {}",
                       vk::to_string(reset_res));
        } else {
            AllocateNewPool();
        }
        free_by_layout_.clear();
        ASSERT_MSG(TryAllocBatch(layout, batch), "descriptor sets from a fresh pool");
        it = free_by_layout_.try_emplace(layout_key).first;
    }

    const vk::DescriptorSet fresh = batch.back();
    batch.pop_back();
    it.value() = std::move(batch);
    return fresh;
}

} // namespace Vulkan
