// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_timestamps.h"

#include <array>
#include <cmath>
#include <cstdio>

#include "cp/cp_packets.h"
#include "shim/bine_host_bridge.h"
#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "bbgpu/shaders/gpu_timestamp_comp.h"
#include "vulkan/instance.h"
#include "render/scheduler.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

namespace {
struct Push {
    u32 address[2];
    u32 base_ticks[2];
    u32 base_clock[2];
    u32 mask[2];
    u32 ratio;
    u32 slot;
};

void Split(u64 value, u32 (&out)[2]) {
    out[0] = static_cast<u32>(value);
    out[1] = static_cast<u32>(value >> 32);
}

/// Everything before it before everything after it (a few timestamps a frame).
void FullBarrier(vk::CommandBuffer cmdbuf) {
    vk::MemoryBarrier2 mem_barrier{};
    mem_barrier.srcStageMask = vk::PipelineStageFlagBits2::eAllCommands;
    mem_barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead;
    mem_barrier.dstStageMask = vk::PipelineStageFlagBits2::eAllCommands;
    mem_barrier.dstAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead;
    vk::DependencyInfo dep_info{};
    dep_info.memoryBarrierCount = 1;
    dep_info.pMemoryBarriers = &mem_barrier;
    cmdbuf.pipelineBarrier2(dep_info);
}
} // namespace

GpuTimestamps::GpuTimestamps(const Instance& instance_, Scheduler& scheduler_,
                             VideoCore::BufferCache& buffer_cache_)
    : instance{instance_}, scheduler{scheduler_}, buffer_cache{buffer_cache_} {
    const auto physical = instance.GetPhysicalDevice();
    const auto families = physical.getQueueFamilyProperties();
    const u32 family = instance.GetGraphicsQueueFamilyIndex();
    valid_bits = family < families.size() ? families[family].timestampValidBits : 0;
    period_ns = physical.getProperties().limits.timestampPeriod;
    if (valid_bits == 0 || period_ns <= 0.0) {
        valid_bits = 0;
        std::printf("GPU: no timestamps on the graphics queue: the GPU clock is written by the "
                    "CPU after the GPU\n");
        return;
    }
    const auto device = instance.GetDevice();
    vk::QueryPoolCreateInfo qp_info{};
    qp_info.queryType = vk::QueryType::eTimestamp;
    qp_info.queryCount = NumSlots;
    pool = Check(device.createQueryPoolUnique(qp_info));

    results = std::make_unique<VideoCore::Buffer>(instance, 0, NumSlots * sizeof(u64),
                                                  VideoCore::MemoryType::DeviceLocal,
                                                  "GPU timestamps");
    vk::DescriptorSetLayoutBinding dsl_binding{};
    dsl_binding.binding = 0;
    dsl_binding.descriptorType = vk::DescriptorType::eStorageBuffer;
    dsl_binding.descriptorCount = 1;
    dsl_binding.stageFlags = vk::ShaderStageFlagBits::eCompute;
    vk::DescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_info.bindingCount = 1;
    dsl_info.pBindings = &dsl_binding;
    set_layout = Check(device.createDescriptorSetLayoutUnique(dsl_info));

    vk::PushConstantRange pc_range{};
    pc_range.stageFlags = vk::ShaderStageFlagBits::eCompute;
    pc_range.offset = 0;
    pc_range.size = sizeof(Push);
    const vk::DescriptorSetLayout raw_dsl = *set_layout;
    vk::PipelineLayoutCreateInfo pl_info{};
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &raw_dsl;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pc_range;
    pipeline_layout = Check(device.createPipelineLayoutUnique(pl_info));

    const auto cs_mod = CompileSPV(GPU_TIMESTAMP_COMP, device);
    vk::ComputePipelineCreateInfo cp_info{};
    cp_info.stage.stage = vk::ShaderStageFlagBits::eCompute;
    cp_info.stage.module = cs_mod;
    cp_info.stage.pName = "main";
    cp_info.layout = *pipeline_layout;
    pipeline = Check(device.createComputePipelineUnique({}, cp_info));
    device.destroyShaderModule(cs_mod);
}

GpuTimestamps::~GpuTimestamps() = default;

void GpuTimestamps::Calibrate() {
    calibrated = true;
    // A timestamp taken while the GPU has nothing else to do, between two host clock readings.
    scheduler.EndRendering();
    scheduler.Finish();
    scheduler.Record([pool = *pool](vk::CommandBuffer cmdbuf) {
        cmdbuf.resetQueryPool(pool, 0, 1);
        cmdbuf.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, pool, 0);
    });
    const u64 before = BbCp::GpuClock64();
    scheduler.Finish();
    const u64 after = BbCp::GpuClock64();
    u64 ticks = 0;
    const auto result =
        instance.GetDevice().getQueryPoolResults(*pool, 0, 1, sizeof(ticks), &ticks, sizeof(ticks),
                                                 vk::QueryResultFlagBits::e64);
    if (result != vk::Result::eSuccess) {
        valid_bits = 0;
        std::printf("GPU: the calibration timestamp was not available (%s): the GPU clock is "
                    "written by the CPU after the GPU\n",
                    vk::to_string(result).c_str());
        return;
    }
    base_ticks = ticks;
    base_clock = before + (after - before) / 2;
    ratio = static_cast<u32>(std::llround(period_ns / 10.0 * double(1u << 24)));
    std::printf("GPU: the GPU clock (100 MHz) from Vulkan timestamps: %.3f ns a tick, %u valid "
                "bits, tied to the host clock within %.0f us\n",
                period_ns, valid_bits, double(after - before) * 10.0 / 1000.0 / 2.0);
}

bool GpuTimestamps::Write(VAddr address, bool end_of_pipe) {
    if (scheduler.InSecondary()) {
        // A timestamp, its results' copy and the dispatch are not commands of a
        // RENDER_PASS_CONTINUE secondary; the inline replay writes it.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Ordered);
        return false;
    }
    std::scoped_lock lk{mutex};
    if (!calibrated && Supported()) {
        Calibrate();
    }
    if (!Supported()) {
        return false;
    }
    scheduler.EndRendering(); // the copy and the dispatch are outside render passes
    // The value is read by the CPU: in place (a VRAM copy would show it a stale one).
    buffer_cache.force_writes_in_place = true;
    const auto [buffer, offset] = buffer_cache.ObtainBuffer(address, sizeof(u64), true);
    buffer_cache.force_writes_in_place = false;
    BineHost::NoteGpuWrite(address, sizeof(u64), 0, 12u);
    const u32 slot = next_slot;
    next_slot = next_slot + 1 == NumSlots ? 1 : next_slot + 1;
    Push push{};
    Split(buffer->BufferDeviceAddress() + offset, push.address);
    Split(base_ticks, push.base_ticks);
    Split(base_clock, push.base_clock);
    Split(valid_bits >= 64 ? ~0ull : (1ull << valid_bits) - 1, push.mask);
    push.ratio = ratio;
    push.slot = slot;
    scheduler.Record([this, slot, end_of_pipe, push](vk::CommandBuffer cmdbuf) {
        cmdbuf.resetQueryPool(*pool, slot, 1);
        // The end of the pipe: after all the work before it; else when the GPU gets here.
        cmdbuf.writeTimestamp2(end_of_pipe ? vk::PipelineStageFlagBits2::eAllCommands
                                           : vk::PipelineStageFlagBits2::eNone,
                               *pool, slot);
        cmdbuf.copyQueryPoolResults(*pool, slot, 1, results->Handle(), slot * sizeof(u64),
                                    sizeof(u64),
                                    vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
        FullBarrier(cmdbuf);
        vk::DescriptorBufferInfo buf_info{results->Handle(), 0, NumSlots * sizeof(u64)};
        vk::WriteDescriptorSet desc_write{};
        desc_write.dstBinding = 0;
        desc_write.descriptorCount = 1;
        desc_write.descriptorType = vk::DescriptorType::eStorageBuffer;
        desc_write.pBufferInfo = &buf_info;
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0,
                                    desc_write);
        cmdbuf.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push),
                             &push);
        cmdbuf.dispatch(1, 1, 1);
        FullBarrier(cmdbuf);
    });
    ++written;
    return true;
}

} // namespace Vulkan
