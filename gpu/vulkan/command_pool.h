// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: command buffers for submissions, reused once the GPU is done with the
// submission that last used them (grown four at a time).
#pragma once

#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;
class Semaphore;

class CommandPool {
public:
    CommandPool(const Instance& instance, Semaphore* timeline);
    ~CommandPool();

    /// A command buffer free for the current submission.
    vk::CommandBuffer Commit();

private:
    struct Entry {
        vk::CommandBuffer buffer;
        u64 tick; ///< the submission that used it last
    };
    void Grow();

    const Instance& instance;
    Semaphore* timeline;
    vk::UniqueCommandPool pool;
    std::vector<Entry> entries;
    size_t next = 0; ///< where the search starts: buffers are reused in turn
};

/// BB_VK_GAME_SECONDARIES: one thread's secondary command buffers, reused once the submission
/// that executed them has finished (work_semaphore tick). A buffer recorded but never executed
/// is returned by Release and reused at once; a pool must be used by one thread at a time.
class SecondaryCommandPool {
public:
    SecondaryCommandPool(const Instance& instance, Semaphore* timeline);
    ~SecondaryCommandPool();

    /// A secondary command buffer free for the current submission (in the initial state).
    vk::CommandBuffer Commit();
    /// A buffer that was committed but its recording was dropped: no GPU work names it.
    void Release(vk::CommandBuffer buffer);

private:
    struct Entry {
        vk::CommandBuffer buffer;
        u64 tick; ///< the submission that executed it last (0: never handed to the GPU)
        bool free = true;
    };
    void Grow();

    const Instance& instance;
    Semaphore* timeline;
    vk::UniqueCommandPool pool;
    std::vector<Entry> entries;
    size_t next = 0;
};

} // namespace Vulkan
