// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_table.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

#include "buffers/buffer_cache.h"
#include "common/assert.h"
#include "shader/resource.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan::V2Table {

bool Requested() {
    static const bool on = bb_env_on("BB_V2_TABLE") != 0;
    return on;
}

namespace {

struct State {
    vk::Device device;
    // Unique handles: the set and its layout stay valid for the process lifetime, and the pool
    // must outlive the set it allocated (a raw copy of *pool died at the end of Initialize,
    // which made set 2 an invalid descriptor set: a GPU read faulted at a garbage address).
    vk::UniqueDescriptorSetLayout layout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet set;
    VideoCore::BufferCache* buffer_cache = nullptr;
    std::mutex mutex;
    u32 zero_row = 0; ///< the all-zero row WriteRow names when it cannot map a new one
    bool ready = false;
};

State* state = nullptr;
std::mutex init_mutex;

} // namespace

bool Initialize(const Instance& instance, VideoCore::BufferCache& buffer_cache) {
    std::scoped_lock lock{init_mutex};
    if (!Requested()) {
        return false;
    }
    if (!instance.SupportsBufferDeviceAddress()) {
        std::printf("V2 table: BB_V2_TABLE=1 needs VK_KHR_buffer_device_address, off\n");
        return false;
    }
    if (state != nullptr) {
        return state->ready;
    }
    auto created = std::make_unique<State>();
    created->device = instance.GetDevice();
    created->buffer_cache = &buffer_cache;
    // The table is read by the vertex and fragment stages of a v2 pipeline; a compute module
    // never declares it.
    auto [layout_result, layout] = created->device.createDescriptorSetLayoutUnique({
        .bindingCount = 1,
        .pBindings =
            std::array<vk::DescriptorSetLayoutBinding, 1>{
                vk::DescriptorSetLayoutBinding{
                    .binding = ::Shader::AbiV2::TableBinding,
                    .descriptorType = vk::DescriptorType::eStorageBuffer,
                    .descriptorCount = 1,
                    .stageFlags = vk::ShaderStageFlagBits::eVertex |
                                  vk::ShaderStageFlagBits::eFragment,
                },
            }
                .data(),
    });
    ASSERT_MSG(layout_result == vk::Result::eSuccess,
               "V2 table: descriptor set layout: {}", vk::to_string(layout_result));
    created->layout = std::move(layout);
    auto [pool_result, pool] = created->device.createDescriptorPoolUnique({
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes =
            std::array<vk::DescriptorPoolSize, 1>{
                vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBuffer,
                                       .descriptorCount = 1},
            }
                .data(),
    });
    ASSERT_MSG(pool_result == vk::Result::eSuccess, "V2 table: descriptor pool: {}",
               vk::to_string(pool_result));
    created->pool = std::move(pool);
    const vk::DescriptorSetLayout layout_handle = *created->layout;
    const vk::DescriptorSetAllocateInfo set_info{
        .descriptorPool = *created->pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout_handle,
    };
    auto [set_result, sets] = created->device.allocateDescriptorSets(set_info);
    ASSERT_MSG(set_result == vk::Result::eSuccess, "V2 table: descriptor set: {}",
               vk::to_string(set_result));
    created->set = sets.front();
    // One descriptor for the whole stream ring: the row index the shader adds picks the row, so
    // the set never changes from draw to draw.
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    const vk::DescriptorBufferInfo info{stream.Handle(), 0, VK_WHOLE_SIZE};
    const vk::WriteDescriptorSet write{
        .dstSet = created->set,
        .dstBinding = ::Shader::AbiV2::TableBinding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .pBufferInfo = &info,
    };
    created->device.updateDescriptorSets(write, {});
    // Row 0 is the all-zero row: a stage that has no table row (or a failed Map) still names a
    // valid row, and its loads are answered zero by the size check.
    const auto [mapped, offset] = stream.Map(::Shader::AbiV2::TableRowBytes,
                                             ::Shader::AbiV2::TableRowBytes);
    ASSERT_MSG(mapped != nullptr, "V2 table: no room for the zero row");
    std::memset(mapped, 0, ::Shader::AbiV2::TableRowBytes);
    stream.Commit();
    created->zero_row = u32(offset / ::Shader::AbiV2::TableRowBytes);
    created->ready = true;
    state = created.release();
    return true;
}

bool Available() {
    std::scoped_lock lock{init_mutex};
    return state != nullptr && state->ready;
}

vk::DescriptorSetLayout Layout() {
    std::scoped_lock lock{init_mutex};
    return state != nullptr && state->ready ? *state->layout : vk::DescriptorSetLayout{};
}

vk::DescriptorSet Set() {
    std::scoped_lock lock{init_mutex};
    return state != nullptr && state->ready ? state->set : vk::DescriptorSet{};
}

u32 WriteRow(const Shader::PushData& push, std::span<const Entry> entries) {
    if (!Available()) {
        return 0;
    }
    const u32 zero_row = state->zero_row;
    static_assert(sizeof(push) == ::Shader::AbiV2::TablePushDwords * sizeof(u32));
    if (entries.size() > ::Shader::AbiV2::TableEntries) {
        entries = entries.first(::Shader::AbiV2::TableEntries);
    }
    std::scoped_lock lock{state->mutex};
    VideoCore::StreamBuffer& stream = state->buffer_cache->GetStreamBuffer();
    const auto [mapped, offset] =
        stream.Map(::Shader::AbiV2::TableRowBytes, ::Shader::AbiV2::TableRowBytes);
    if (mapped == nullptr) {
        return zero_row;
    }
    const u32 row = u32(offset / ::Shader::AbiV2::TableRowBytes);
    std::memset(mapped, 0, ::Shader::AbiV2::TableRowBytes);
    std::memcpy(mapped, &push, sizeof(push));
    // The module issues the row load before its bounds check selects zero (an OpSelect still
    // evaluates the load). An entry shorter than one dword can never satisfy the check, so its
    // address must not be the row's zero {0, 0}: a speculative load at device address 0, or at
    // a stale/guest-shaped address, faults the GPU. Point such entries at the zero row, whose
    // bytes are all zero and always mapped.
    const u64 zero_address =
        stream.BufferDeviceAddress() + u64(zero_row) * ::Shader::AbiV2::TableRowBytes;
    const char* log = bb_env("BB_V2_TABLE_LOG");
    for (u32 i = 0; i < entries.size(); ++i) {
        Entry entry = entries[i];
        if (entry.size < 4) {
            if (log != nullptr && (entry.address != 0 || entry.size != 0)) {
                std::printf("V2 table short entry row %u [%u] %#llx size %u -> zero row\n", row,
                            i, (unsigned long long)entry.address, entry.size);
            }
            entry.address = zero_address;
        } else if (log != nullptr && entry.address < (1ull << 32)) {
            // A real Vulkan device address is never this low; a guest/CPU address that leaked
            // into a row shows up here (0x0804d000 faulted the GPU this way).
            std::printf("V2 table bad entry row %u [%u] addr %#llx size %u\n", row, i,
                        (unsigned long long)entry.address, entry.size);
        }
        std::memcpy(mapped + ::Shader::AbiV2::TablePushDwords * sizeof(u32) + i * sizeof(Entry),
                    &entry, sizeof(entry));
    }
    stream.Commit();
    if (log != nullptr && (row < 24 || row % 256 == 0)) {
        std::printf("V2 table row %u:", row);
        for (u32 i = 0; i < entries.size(); ++i) {
            if (entries[i].address != 0 || entries[i].size != 0) {
                std::printf(" [%u]%#llx+%u", i, (unsigned long long)entries[i].address,
                            entries[i].size);
            }
        }
        std::printf("\n");
    }
    return row;
}

} // namespace Vulkan::V2Table
