// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_indirect_guard.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "buffers/buffer.h"
#include "bbgpu/shaders/indirect_draw_guard_comp.h"
#include "bbgpu/shaders/indirect_guard_comp.h"
#include "vulkan/instance.h"
#include "render/scheduler.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

namespace {
struct Push {
    u32 max_count[3];
    u32 first;
    u32 max_total;
    u32 slot;
};

struct DrawPush {
    u32 first;
    u32 stride;
    u32 num_draws;
    u32 words;
    u32 slot;
    u32 max_vertices;
};

struct Skipped {
    u32 count;
    u32 pad[3];
    u32 last[3];
};

s64 NowNs() {
    return std::chrono::steady_clock::now().time_since_epoch().count();
}
} // namespace

bool IndirectGuard::Enabled() {
    static const bool enabled = !bb_env_off("BB_INDIRECT_GUARD");
    return enabled;
}

bool IndirectGuard::DrawGuardEnabled(bool profile_default) {
    if (!Enabled()) {
        return false;
    }
    enum class Override : u8 { Default = 0, Off = 1, On = 2 };
    static const Override env_override = []() noexcept -> Override {
        const char* const value = bb_env("BB_INDIRECT_DRAW_GUARD");
        if (value == nullptr || value[0] == '\0') {
            return Override::Default;
        }
        return bb_env_off("BB_INDIRECT_DRAW_GUARD") ? Override::Off : Override::On;
    }();
    if (env_override != Override::Default) {
        return env_override == Override::On;
    }
    return profile_default;
}

IndirectGuard::IndirectGuard(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const auto device = instance.GetDevice();
    checked = std::make_unique<VideoCore::Buffer>(instance, 0, NumSlots * 16,
                                                  VideoCore::MemoryType::DeviceLocal,
                                                  "Indirect dispatch counts");
    skipped = std::make_unique<VideoCore::Buffer>(instance, 0, sizeof(Skipped),
                                                  VideoCore::MemoryType::HostCached,
                                                  "Indirect dispatches skipped");
    std::memset(skipped->mapped_data.data(), 0, sizeof(Skipped));
    skipped->Flush(0, sizeof(Skipped));

    const auto limits = instance.GetPhysicalDevice().getProperties().limits;
    for (u32 i = 0; i < 3; ++i) {
        max_count[i] = limits.maxComputeWorkGroupCount[i];
    }
    const char* max = bb_env("BB_INDIRECT_GUARD_MAX");
    max_total = max && *max ? static_cast<u32>(std::strtoul(max, nullptr, 0)) : 1u << 22;

    std::array<vk::DescriptorSetLayoutBinding, 3> dsl_bindings{};
    for (u32 idx = 0; idx < dsl_bindings.size(); ++idx) {
        dsl_bindings[idx].binding = idx;
        dsl_bindings[idx].descriptorType = vk::DescriptorType::eStorageBuffer;
        dsl_bindings[idx].descriptorCount = 1;
        dsl_bindings[idx].stageFlags = vk::ShaderStageFlagBits::eCompute;
    }
    vk::DescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_info.bindingCount = u32(dsl_bindings.size());
    dsl_info.pBindings = dsl_bindings.data();
    set_layout = Check(device.createDescriptorSetLayoutUnique(dsl_info));

    vk::PushConstantRange pc_range{};
    pc_range.stageFlags = vk::ShaderStageFlagBits::eCompute;
    pc_range.offset = 0;
    pc_range.size = static_cast<u32>(std::max(sizeof(Push), sizeof(DrawPush)));
    const vk::DescriptorSetLayout raw_dsl = *set_layout;
    vk::PipelineLayoutCreateInfo pl_info{};
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &raw_dsl;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pc_range;
    pipeline_layout = Check(device.createPipelineLayoutUnique(pl_info));

    auto make_compute_pipe = [&](std::span<const u32> spv) {
        const auto cs_mod = CompileSPV(spv, device);
        vk::ComputePipelineCreateInfo cp_info{};
        cp_info.stage.stage = vk::ShaderStageFlagBits::eCompute;
        cp_info.stage.module = cs_mod;
        cp_info.stage.pName = "main";
        cp_info.layout = *pipeline_layout;
        auto built = Check(device.createComputePipelineUnique({}, cp_info));
        device.destroyShaderModule(cs_mod);
        return built;
    };
    pipeline = make_compute_pipe(INDIRECT_GUARD_COMP);

    // The draws' check: the same bindings, a larger push block.
    checked_draws = std::make_unique<VideoCore::Buffer>(instance, 0, NumDrawSlots * 20,
                                                        VideoCore::MemoryType::DeviceLocal,
                                                        "Indirect draw arguments");
    const char* max_v = bb_env("BB_INDIRECT_GUARD_MAX_VERTICES");
    max_vertices = max_v && *max_v ? static_cast<u32>(std::strtoul(max_v, nullptr, 0)) : 1u << 26;
    draw_pipeline = make_compute_pipe(INDIRECT_DRAW_GUARD_COMP);
    last_report_ns = NowNs();
}

IndirectGuard::~IndirectGuard() = default;

std::pair<vk::Buffer, u64> IndirectGuard::CheckArgs(const VideoCore::Buffer& args, u64 offset) {
    if (scheduler.InSecondary()) {
        // The guard's barriers and dispatch cannot go into a RENDER_PASS_CONTINUE secondary;
        // the unchecked arguments go through, and the whole capture is replayed inline.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Ordered);
        return {args.Handle(), offset};
    }
    // A storage binding starts at a multiple of the device's alignment: the arguments are
    // `first` dwords into it.
    const u64 alignment = instance.StorageMinAlignment();
    const u64 bind_offset = offset / alignment * alignment;
    const u32 first = static_cast<u32>((offset - bind_offset) / sizeof(u32));
    const u64 bind_size = (offset - bind_offset) + 3 * sizeof(u32);
    const u32 slot = next_slot.fetch_add(1, std::memory_order_relaxed) % NumSlots;
    const Push push_data{{max_count[0], max_count[1], max_count[2]}, first, max_total, slot * 4};
    scheduler.RecordInternal(
        "internal dispatch: indirect guard", 0, 1,
        [this, src_buf = args.Handle(), bind_offset, bind_size, push_data](vk::CommandBuffer cmd) {
            vk::MemoryBarrier2 pre_dep{};
            pre_dep.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
            pre_dep.dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                    vk::AccessFlagBits2::eShaderStorageWrite;
            pre_dep.srcStageMask = vk::PipelineStageFlagBits2::eAllCommands;
            pre_dep.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
            vk::DependencyInfo dep{};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &pre_dep;
            cmd.pipelineBarrier2(dep);

            const std::array<vk::DescriptorBufferInfo, 3> buf_infos{{
                {src_buf, bind_offset, bind_size},
                {checked->Handle(), 0, NumSlots * 16},
                {skipped->Handle(), 0, sizeof(Skipped)},
            }};
            std::array<vk::WriteDescriptorSet, 3> desc_writes{};
            for (u32 idx = 0; idx < desc_writes.size(); ++idx) {
                desc_writes[idx].dstBinding = idx;
                desc_writes[idx].descriptorCount = 1;
                desc_writes[idx].descriptorType = vk::DescriptorType::eStorageBuffer;
                desc_writes[idx].pBufferInfo = &buf_infos[idx];
            }
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
            cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0,
                                     desc_writes);
            cmd.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(push_data), &push_data);
            cmd.dispatch(1, 1, 1);

            vk::MemoryBarrier2 post_dep{};
            post_dep.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader;
            post_dep.srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite;
            post_dep.dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                    vk::PipelineStageFlagBits2::eComputeShader;
            post_dep.dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                     vk::AccessFlagBits2::eShaderStorageRead;
            dep.pMemoryBarriers = &post_dep;
            cmd.pipelineBarrier2(dep);
        });
    Report();
    return {checked->Handle(), u64(slot) * 16};
}

std::pair<vk::Buffer, u64> IndirectGuard::CheckDrawArgs(const VideoCore::Buffer& args, u64 offset,
                                                        u32 stride, u32 num_draws, bool indexed) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Ordered);
        return {args.Handle(), offset};
    }
    const u32 words = indexed ? 5 : 4;
    num_draws = std::max(1u, std::min(num_draws, NumDrawSlots));
    const u64 alignment = instance.StorageMinAlignment();
    const u64 bind_offset = offset / alignment * alignment;
    const u32 first = static_cast<u32>((offset - bind_offset) / sizeof(u32));
    const u64 bind_size = (offset - bind_offset) + u64(num_draws - 1) * stride + words * 4;
    // Slots in a ring, a draw's run never split by its end.
    if (next_draw_slot + num_draws > NumDrawSlots) {
        next_draw_slot = 0;
    }
    const u32 slot = next_draw_slot;
    next_draw_slot += num_draws;
    draws_checked.fetch_add(num_draws, std::memory_order_relaxed);
    const DrawPush push_data{first, stride / 4, num_draws, words, slot * words, max_vertices};
    const u32 groups = (num_draws + 63) / 64;
    scheduler.RecordInternal(
        "internal dispatch: indirect draw guard", 0, groups,
        [this, src_buf = args.Handle(), bind_offset, bind_size, push_data,
         groups](vk::CommandBuffer cmd) {
            vk::MemoryBarrier2 pre_dep{};
            pre_dep.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
            pre_dep.dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                    vk::AccessFlagBits2::eShaderStorageWrite;
            pre_dep.srcStageMask = vk::PipelineStageFlagBits2::eAllCommands;
            pre_dep.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
            vk::DependencyInfo dep{};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &pre_dep;
            cmd.pipelineBarrier2(dep);

            const std::array<vk::DescriptorBufferInfo, 3> buf_infos{{
                {src_buf, bind_offset, bind_size},
                {checked_draws->Handle(), 0, NumDrawSlots * 20},
                {skipped->Handle(), 0, sizeof(Skipped)},
            }};
            std::array<vk::WriteDescriptorSet, 3> desc_writes{};
            for (u32 idx = 0; idx < desc_writes.size(); ++idx) {
                desc_writes[idx].dstBinding = idx;
                desc_writes[idx].descriptorCount = 1;
                desc_writes[idx].descriptorType = vk::DescriptorType::eStorageBuffer;
                desc_writes[idx].pBufferInfo = &buf_infos[idx];
            }
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *draw_pipeline);
            cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0,
                                     desc_writes);
            cmd.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                              sizeof(push_data), &push_data);
            cmd.dispatch(groups, 1, 1);

            vk::MemoryBarrier2 post_dep{};
            post_dep.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader;
            post_dep.srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite;
            post_dep.dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect;
            post_dep.dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead;
            dep.pMemoryBarriers = &post_dep;
            cmd.pipelineBarrier2(dep);
        });
    Report();
    return {checked_draws->Handle(), u64(slot) * words * 4};
}

void IndirectGuard::Report() {
    const s64 now = NowNs();
    s64 last = last_report_ns.load(std::memory_order_relaxed);
    if (now - last < 5'000'000'000 ||
        !last_report_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        return;
    }
    skipped->Invalidate(0, sizeof(Skipped));
    const auto* s = reinterpret_cast<const volatile Skipped*>(skipped->mapped_data.data());
    const u32 count = s->count;
    const u32 before = reported.exchange(count, std::memory_order_relaxed);
    if (count != before) {
        std::printf("Indirect dispatches and draws: %u skipped in all (garbage counts, the last "
                    "%ux%ux%u; BB_INDIRECT_GUARD)\n",
                    count, s->last[0], s->last[1], s->last[2]);
    }
    if (const u64 draws = draws_checked.exchange(0, std::memory_order_relaxed)) {
        std::printf("Indirect draws checked: %llu in 5 s\n", (unsigned long long)draws);
    }
}

} // namespace Vulkan
