// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready.h"
#include <algorithm>
#include <cstring>
#include "render/multi_draw.h"
#include "render/pipeline.h"
#include "render/scheduler.h"
#include "shader/abi_v2/ready.h"

namespace Vulkan::V2Ready {
void RecordPushes(Scheduler& scheduler, const Shader::AbiV2::ReadyPushData& push) {
    auto& state = scheduler.GetMultiDrawState();
    const auto layout = PipelineLayout();
    if (state.v2_push_cb_epoch != scheduler.CommandBufferEpoch() ||
        state.v2_push_pass_epoch != scheduler.PassEpoch() || state.v2_push_layout != VkPipelineLayout(layout)) {
        state.v2_push_cb_epoch = scheduler.CommandBufferEpoch();
        state.v2_push_pass_epoch = scheduler.PassEpoch();
        state.v2_push_layout = VkPipelineLayout(layout);
        state.v2_push_mask = 0;
        state.v2_bound_set2 = VK_NULL_HANDLE;
        state.v2_bound_set1 = VK_NULL_HANDLE;
        state.v2_set0_count = 0;
    }
    state.push_pass_epoch = state.set0_pass_epoch = 0;
    struct Batch {
        std::array<u32, 40> words;
        u32 changed = 0;
        bool bind = false;
    } batch;
    std::memcpy(batch.words.data(), &push, sizeof(push));
    static constexpr std::array<u32, 4> ends{0, 16, 32, 40};
    for (u32 block = 0; block < 3; ++block) {
        const u32 first = ends[block], count = ends[block + 1] - first;
        const u64 mask = ((u64{1} << count) - 1) << first;
        if ((state.v2_push_mask & mask) != mask ||
            std::memcmp(state.v2_push_words.data() + first, batch.words.data() + first, count * 4) != 0) {
            batch.changed |= 1u << block;
            std::copy_n(batch.words.data() + first, count, state.v2_push_words.data() + first);
            state.v2_push_mask |= mask;
        }
    }
    const auto set = Set();
    batch.bind = state.v2_bound_set2 != VkDescriptorSet(set);
    state.v2_bound_set2 = VkDescriptorSet(set);
    if (batch.changed || batch.bind) scheduler.Record([batch, layout, set](vk::CommandBuffer cmd) {
        if (batch.bind) cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 2, set, {});
        for (u32 block = 0; block < 3; ++block) if (batch.changed & (1u << block)) {
            cmd.pushConstants(layout, AllGraphicsStageBits, ends[block] * 4,
                              (ends[block + 1] - ends[block]) * 4, batch.words.data() + ends[block]);
        }
    });
}
}
