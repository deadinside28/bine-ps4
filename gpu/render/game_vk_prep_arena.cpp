// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_prep_arena.h"

#include <cstdio>
#include <cstring>

#include "buffers/buffer.h"
#include "render/scheduler.h"
#include "render/v2_ready_gpu_prep.h"
#include "vulkan/instance.h"

namespace Vulkan::GameVkDirect {
namespace {

using Shader::AbiV2::ReadyGpuDrawRow;
using Shader::AbiV2::ReadyGpuPrepDispatchPush;
using Shader::AbiV2::ReadyGpuPrepInput;

constexpr u32 kCapacity = kPrepCapacity;

struct Me {
    std::unique_ptr<VideoCore::Buffer> inputs;
    std::unique_ptr<VideoCore::Buffer> rows;
    std::atomic<u64> head{0};          ///< total slots reserved (monotonic)
    std::atomic<u64> retired{0};       ///< slots the GPU is certainly done with (monotonic)
    std::unique_ptr<std::atomic<u64>[]> ticks;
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
    created->ticks = std::make_unique<std::atomic<u64>[]>(kCapacity);
    for (u32 i = 0; i < kCapacity; ++i) {
        created->ticks[i].store(0, std::memory_order_relaxed);
    }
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
    if (!PrepArenaAvailable() || count == 0 || count > kCapacity) {
        return false;
    }
    u64 head = me->head.load(std::memory_order_acquire);
    for (;;) {
        const u32 cursor = u32(head % kCapacity);
        const u32 pad = cursor + count > kCapacity ? kCapacity - cursor : 0u;
        const u64 need = u64(pad) + count;
        const u64 retired = me->retired.load(std::memory_order_acquire);
        if (head + need > retired + kCapacity) {
            return false;
        }
        if (me->head.compare_exchange_weak(head, head + need, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
            out_first_slot = (cursor + pad) % kCapacity;
            for (u32 i = 0; i < count; ++i) {
                me->ticks[(out_first_slot + i) % kCapacity].store(kRecordingTick,
                                                                  std::memory_order_relaxed);
            }
            return true;
        }
    }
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
    for (u32 i = 0; i < count; ++i) {
        std::atomic<u64>& tick = me->ticks[(first_slot + i) % kCapacity];
        u64 expected = kRecordingTick;
        tick.compare_exchange_strong(expected, 0, std::memory_order_relaxed);
    }
}

void TrackSubmittedRange(u32 first_slot, u32 count, u64 tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    for (u32 i = 0; i < count; ++i) {
        me->ticks[(first_slot + i) % kCapacity].store(tick, std::memory_order_release);
    }
}

void RetireUpTo(u64 completed_tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    u64 retired = me->retired.load(std::memory_order_relaxed);
    const u64 head = me->head.load(std::memory_order_acquire);
    while (retired < head) {
        const u64 tick = me->ticks[retired % kCapacity].load(std::memory_order_acquire);
        if (tick == kRecordingTick) {
            break;
        }
        if (tick != 0 && tick > completed_tick) {
            break;
        }
        ++retired;
    }
    me->retired.store(retired, std::memory_order_release);
}

void RetireCompleted(Scheduler& scheduler) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    u64 retired = me->retired.load(std::memory_order_relaxed);
    const u64 head = me->head.load(std::memory_order_acquire);
    while (retired < head) {
        const u64 tick = me->ticks[retired % kCapacity].load(std::memory_order_acquire);
        if (tick == kRecordingTick) {
            break;
        }
        if (tick != 0 && !scheduler.IsFree(tick)) {
            break;
        }
        ++retired;
    }
    me->retired.store(retired, std::memory_order_release);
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
        FlushInputs(chunk.first_slot, chunk.count);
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
