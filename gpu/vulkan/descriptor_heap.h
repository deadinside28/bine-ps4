// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine vulkan: batched descriptor set allocator with timeline-gated pool recycling.
#pragma once

#include <deque>
#include <mutex>
#include <span>
#include <utility>

#include <boost/container/static_vector.hpp>
#include <tsl/robin_map.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;
class Semaphore;

class DescriptorHeap {
public:
    DescriptorHeap(const Instance& vk_instance, Semaphore* timeline_sem,
                   std::span<const vk::DescriptorPoolSize> sizes, u32 max_sets_per_pool = 1024);
    ~DescriptorHeap();

    [[nodiscard]] vk::DescriptorSet Commit(vk::DescriptorSetLayout layout);

private:
    static constexpr u32 kBatchSize = 32;
    using SetBatch = boost::container::static_vector<vk::DescriptorSet, kBatchSize>;

    void AllocateNewPool();
    [[nodiscard]] bool TryAllocBatch(vk::DescriptorSetLayout layout, SetBatch& out_sets);

    std::mutex lock_;
    tsl::robin_map<u64, SetBatch> free_by_layout_;
    std::deque<std::pair<vk::DescriptorPool, u64>> retired_pools_;
    vk::DescriptorPool active_pool_{};
    std::span<const vk::DescriptorPoolSize> pool_sizes_;
    u32 sets_per_pool_;
    Semaphore* timeline_;
    vk::Device device_;
};

} // namespace Vulkan
