// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_prep_arena.h"

#include <cstdio>
#include <cstring>

#include "buffers/buffer.h"
#include "render/scheduler.h"
#include "render/v2_ready_gpu_prep.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace Vulkan::GameVkDirect {
namespace {

using Shader::AbiV2::ReadyGpuDrawRow;
using Shader::AbiV2::ReadyGpuPrepDispatchPush;
using Shader::AbiV2::ReadyGpuPrepInput;

constexpr u32 kCapacity = kPrepCapacity;

struct Me {
    std::unique_ptr<VideoCore::Buffer> inputs;
    std::unique_ptr<VideoCore::Buffer> rows;
    PrepChunkPool pool;
    bool available = false;
};

std::unique_ptr<Me> me;

} // namespace

bool PrepArenaInitialize(const Instance& instance) {
    if (me) {
        return me->available;
    }
    auto created = std::make_unique<Me>();
    created->inputs = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(kCapacity) * sizeof(ReadyGpuPrepInput), VideoCore::MemoryType::HostCached,
        "game vk direct inputs");
    created->rows = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(kCapacity) * sizeof(ReadyGpuDrawRow), VideoCore::MemoryType::DeviceLocal,
        "game vk direct rows");
    created->pool.Initialize();
    created->available = created->inputs->Valid() && created->rows->Valid() &&
                         created->inputs->mapped_data.size() >=
                             u64(kCapacity) * sizeof(ReadyGpuPrepInput);
    if (!created->available) {
        std::printf("Game VK direct: prep arena allocation failed: %llu x %zu B inputs\n",
                    (unsigned long long)kCapacity, sizeof(ReadyGpuPrepInput));
        return false;
    }
    std::memset(created->inputs->mapped_data.data(), 0,
                u64(kCapacity) * sizeof(ReadyGpuPrepInput));
    created->inputs->Flush(0, u64(kCapacity) * sizeof(ReadyGpuPrepInput));
    me = std::move(created);
    std::printf("Game VK direct: prep arena %u slots (%zu B input, %zu B row), inputs at %p\n",
                kCapacity, sizeof(ReadyGpuPrepInput), sizeof(ReadyGpuDrawRow),
                static_cast<void*>(me->inputs->mapped_data.data()));
    return true;
}

void PrepArenaShutdown() noexcept {
    me.reset();
}

bool PrepArenaAvailable() noexcept {
    return me != nullptr && me->available;
}

bool ReserveChunk(u32 count, u32& out_first_slot) noexcept {
    if (!PrepArenaAvailable() || count == 0 || count > kPrepChunkSlots) {
        return false;
    }
    return me->pool.Reserve(count, out_first_slot);
}

Shader::AbiV2::ReadyGpuPrepInput* InputPtr(u32 slot) noexcept {
    return reinterpret_cast<ReadyGpuPrepInput*>(me->inputs->mapped_data.data() +
                                                u64(slot) * sizeof(ReadyGpuPrepInput));
}

void FlushInputs(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable() || count == 0) {
        return;
    }
    me->inputs->Flush(u64(first_slot) * sizeof(ReadyGpuPrepInput),
                      u64(count) * sizeof(ReadyGpuPrepInput));
}

u64 RowsBaseBda() noexcept {
    return PrepArenaAvailable() ? me->rows->BufferDeviceAddress() : 0;
}

void DiscardChunk(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    me->pool.Discard(first_slot, count);
}

void TrackSubmittedRange(u32 first_slot, u32 count, u64 tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    me->pool.TrackSubmitted(first_slot, count, tick);
}

void RetireUpTo(u64 completed_tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    me->pool.RetireUpTo(completed_tick);
}

void RetireCompleted(Scheduler& scheduler, bool refresh) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    // The known GPU tick moves only when someone refreshes it; the per-draw call must not ask
    // the driver (an ioctl per draw), so it returns in O(1) while the frontier is unchanged.
    Semaphore* const sem = scheduler.GetWorkSemaphore();
    if (refresh && sem != nullptr) {
        sem->Refresh();
    }
    const u64 completed = sem != nullptr ? sem->KnownGpuTick() : 0;
    if (completed == 0 ||
        completed <= me->pool.completed_tick.load(std::memory_order_acquire)) {
        return;
    }
    me->pool.RetireUpTo(completed);
}

void DispatchChunks(vk::CommandBuffer cmd, vk::DescriptorSet ready_set,
                    std::span<const SlotChunk> chunks) noexcept {
    if (!PrepArenaAvailable() || chunks.empty() || !V2Ready::GpuPrepAvailable()) {
        return;
    }
    const vk::Pipeline pipeline = V2Ready::GpuPrepComputePipeline();
    const vk::PipelineLayout layout = V2Ready::GpuPrepComputeLayout();
    if (!pipeline || !layout) {
        return;
    }
    const u64 input_base = me->inputs->BufferDeviceAddress();
    const u64 plan_bda = V2Ready::GpuPrepPlanBufferBda();
    const u64 rows_bda = me->rows->BufferDeviceAddress();
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
    if (ready_set) {
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout,
                               Shader::AbiV2::ReadySet, ready_set, {});
    }
    for (const SlotChunk& chunk : chunks) {
        if (chunk.count == 0) {
            continue;
        }
        // The recording thread flushed each chunk when it sealed it (ReserveSlot for a full
        // chunk, PublishBuild for the tail), so the compute dispatch reads published data.
        const ReadyGpuPrepDispatchPush push{
            .input_bda_lo = u32(input_base),
            .input_bda_hi = u32(input_base >> 32),
            .plan_bda_lo = u32(plan_bda),
            .plan_bda_hi = u32(plan_bda >> 32),
            .rows_bda_lo = u32(rows_bda),
            .rows_bda_hi = u32(rows_bda >> 32),
            .num_draws = chunk.count,
            .first_input = chunk.first_slot,
        };
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmd.dispatch((chunk.count + 63) / 64, 1, 1);
    }
    const vk::MemoryBarrier2 after{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eVertexShader |
                        vk::PipelineStageFlagBits2::eFragmentShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
    };
    cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
}

} // namespace Vulkan::GameVkDirect
