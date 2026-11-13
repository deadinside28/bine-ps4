// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_PUSH_REPEAT (push_repeat_census.h).

#include "render/push_repeat_census.h"

#include <array>
#include <chrono>
#include <cstdio>

#include "common/types.h"
#include "shim/bb_env.h"

namespace PushRepeatCensus {

bool Enabled() {
    static const bool on = bb_env_on("BB_EXP_PUSH_REPEAT") != 0;
    return on;
}

void Note(vk::PipelineLayout layout, std::span<const vk::WriteDescriptorSet> writes) {
    struct Last {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        std::array<vk::DescriptorBufferInfo, 64> buffers{};
        std::array<vk::DescriptorImageInfo, 64> images{};
    };
    thread_local Last last;
    thread_local u64 draws = 0, total = 0, same = 0, same_buffers = 0, buffers = 0;
    thread_local auto stamp = std::chrono::steady_clock::now();
    const bool same_layout = last.layout == VkPipelineLayout(layout);
    last.layout = VkPipelineLayout(layout);
    ++draws;
    for (const auto& write : writes) {
        for (u32 i = 0; i < write.descriptorCount; ++i) {
            const u32 binding = write.dstBinding + write.dstArrayElement + i;
            if (binding >= 64) {
                continue;
            }
            ++total;
            bool equal = false;
            if (write.pBufferInfo != nullptr) {
                ++buffers;
                const auto& info = write.pBufferInfo[i];
                equal = same_layout && last.buffers[binding] == info;
                last.buffers[binding] = info;
                same_buffers += equal ? 1 : 0;
            } else if (write.pImageInfo != nullptr) {
                const auto& info = write.pImageInfo[i];
                equal = same_layout && last.images[binding] == info;
                last.images[binding] = info;
            }
            same += equal ? 1 : 0;
        }
    }
    if (std::chrono::steady_clock::now() - stamp > std::chrono::seconds(5)) {
        stamp = std::chrono::steady_clock::now();
        std::printf("Push repeat (5 s): %llu draws, %.1f descriptors a draw, %.1f%% as at the "
                    "previous push of the layout (buffers %.1f a draw, %.1f%% same)\n",
                    (unsigned long long)draws, draws ? double(total) / double(draws) : 0.0,
                    total ? 100.0 * double(same) / double(total) : 0.0,
                    draws ? double(buffers) / double(draws) : 0.0,
                    buffers ? 100.0 * double(same_buffers) / double(buffers) : 0.0);
        draws = total = same = same_buffers = buffers = 0;
    }
}

} // namespace PushRepeatCensus
