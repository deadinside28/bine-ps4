// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <utility>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

#include "common/assert.h"
#include "common/serdes.h"
#include "games/game_profile.h"
#include "render/bindless.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline.h"
#include "bine_dev_inspector.h"
#include "render/scheduler.h"
#include "render/shader_stats.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/backend/spirv/emit_spirv_discard_frag.h"
#include "shader/backend/spirv/emit_spirv_quad_rect.h"
#include "shader/info.h"
#include "shader/resource.h"
#include "render/pipeline_cache.h"
#include "render/driver_pcache.h"
#include "render/shader_replace.h"
#include "render/shader_v2.h"
#include "render/v2_table.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"
#include "bbgpu/shaders/pick_id_frag.h"

namespace Vulkan {

namespace {

using Shader::Backend::SPIRV::AuxShaderType;

/// Vulkan stage bits by software stage.
constexpr std::array SwStageBits = {
    vk::ShaderStageFlagBits::eFragment,
    vk::ShaderStageFlagBits::eTessellationControl,
    vk::ShaderStageFlagBits::eTessellationEvaluation,
    vk::ShaderStageFlagBits::eVertex,
    vk::ShaderStageFlagBits::eGeometry,
    vk::ShaderStageFlagBits::eCompute,
};

/// Wave64 where the host can (GCN's lane masks are 64 bits).
const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo Wave64{
    .requiredSubgroupSize = 64,
};

/// A cached pipeline the driver rejects is a damaged cache entry: the cache is rebuilt
/// (PipelineCache::WarmUp) instead of stopping the game at every start.
template <typename Result>
vk::UniquePipeline CheckPipeline(Result result, bool preloading, const char* kind) {
    if (preloading && result.result != vk::Result::eSuccess) {
        throw Serialization::CorruptData{fmt::format("cached {} pipeline rejected by the driver: {}",
                                                     kind, vk::to_string(result.result))};
    }
    ASSERT_MSG(result.result == vk::Result::eSuccess, "Failed to create {} pipeline: {}", kind,
               vk::to_string(result.result));
    return std::move(result.value);
}

} // namespace

// Pipeline

Pipeline::Pipeline(const Instance& instance_, Scheduler& scheduler_, DescriptorHeap& desc_heap_,
                   const Shader::Profile& profile_, bool is_compute_)
    : instance{instance_}, scheduler{scheduler_}, desc_heap{desc_heap_}, profile{profile_},
      is_compute{is_compute_} {}

// A deferred compile's worker ends before the pipelines do (PipelineCache::compiler is joined
// first); a compile dropped at exit leaves the pipeline empty.
Pipeline::~Pipeline() = default;

void Pipeline::WaitCompiled() const {
    std::unique_lock lk{compile_mutex};
    compile_cv.wait(lk, [this] { return compiled.load(std::memory_order_relaxed); });
}

void Pipeline::MarkCompiled() {
    {
        std::scoped_lock lk{compile_mutex};
        compiled.store(true, std::memory_order_release);
    }
    compile_cv.notify_all();
}

void Pipeline::BuildOrDefer(const Deferral* deferral, std::function<void()> build) {
    if (!deferral) {
        build();
        return;
    }
    compiled.store(false, std::memory_order_relaxed);
    deferred = true;
    deferral->submit([this, build = std::move(build)] {
        build();
        MarkCompiled();
    });
}

void Pipeline::CreateLayouts(vk::ShaderStageFlags push_stages, const char* kind,
                             const std::string& debug_name) {
    // BB_V2_BINDLESS: a stage's sampled images and samplers are elements of the set-1 arrays
    // (BindlessWanted), so the plan slots of that stage are not declared at all: the binder
    // writes an index into the push block instead of a per-draw descriptor.
    has_bindless = false;
    for (const auto& stage_descriptors : v2_descriptors) {
        has_bindless |= std::ranges::any_of(stage_descriptors,
                                            [](const auto& descriptor) {
                                                return descriptor.bindless;
                                            });
    }
    // BB_V2_BINDLESS census: the first reason this pipeline's draws stay on per-slot
    // descriptors. The stage decides toggles/allowlist; its plan descriptors then tell the
    // plan reasons (no sampled image, storage image, the 24/8 push-block limits).
    bindless_refusal = ShaderV2::BindlessRefusal::None;
    if (!has_bindless) {
        constexpr u32 fragment_stage = u32(Shader::SwStage::Fragment);
        const Shader::Info* fs = stages[fragment_stage];
        if (fs == nullptr || (v2_stages & (1u << fragment_stage)) == 0) {
            bindless_refusal = ShaderV2::BindlessRefusal::FragmentNotV2;
        } else if (const auto stage_reason = ShaderV2::BindlessRefusalFor(*fs);
                   stage_reason != ShaderV2::BindlessRefusal::None) {
            bindless_refusal = stage_reason;
        } else {
            u32 images = 0;
            u32 samplers = 0;
            bool storage_image = false;
            for (const auto& descriptor : v2_descriptors[fragment_stage]) {
                switch (descriptor.kind) {
                case ShaderV2::DescriptorKind::SampledImage:
                    ++images;
                    break;
                case ShaderV2::DescriptorKind::StorageImage:
                    storage_image = true;
                    break;
                case ShaderV2::DescriptorKind::Sampler:
                    ++samplers;
                    break;
                default:
                    break;
                }
            }
            if (storage_image) {
                bindless_refusal = ShaderV2::BindlessRefusal::StorageImage;
            } else if (images == 0) {
                bindless_refusal = ShaderV2::BindlessRefusal::NoImages;
            } else if (images > Shader::AbiV2::BindlessMaxStageImages) {
                bindless_refusal = ShaderV2::BindlessRefusal::ImageLimit;
            } else if (samplers > Shader::AbiV2::BindlessMaxStageSamplers) {
                bindless_refusal = ShaderV2::BindlessRefusal::SamplerLimit;
            } else {
                // The plan would have been BindlessCompatible; a mixed image type fails the
                // module and leaves no fragment v2 module (FragmentNotV2 above).
                bindless_refusal = ShaderV2::BindlessRefusal::Other;
            }
        }
    }
    boost::container::small_vector<vk::DescriptorSetLayoutBinding, 32> bindings;
    // A V# stored in a guest constant table is read at run time through the table pointer at
    // Shader::AbiV2::ConstantTableBinding(stage, SGPR) (spirv_resource.cpp ConstantVar;
    // BufferStride uses it for an indexed buffer's stride). The table binder resolves the V#
    // itself, but the module also names that binding, so the layout must declare it. The stage's
    // own range keeps the two user-data records from sharing a binding.
    boost::container::small_vector<std::pair<u32, vk::ShaderStageFlags>, 16> v2_tables;
    u32 binding{};
    u32 descriptors{};
    for (const Shader::Info* stage : stages) {
        if (!stage) {
            continue;
        }
        const auto stage_bit = SwStageBits[u32(stage->sw_stage)];
        // BB_SHADER_V2=on: the stage's layout is the v2 ABI's: set 0, the Plan resources at
        // their stage range (AbiV2::ResourceBinding) and its user-data record as a storage
        // buffer at a binding above the old backend's range.
        if ((v2_stages & (1u << u32(stage->sw_stage))) != 0) {
            bindings.push_back({
                .binding = ShaderV2::UserDataBinding(u32(stage->sw_stage)),
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = stage_bit,
            });
            ++descriptors;
            // The module's own resources: binding = Plan slot, the type the generator picked.
            for (const auto& descriptor : v2_descriptors[u32(stage->sw_stage)]) {
                if (descriptor.bindless) {
                    continue; // set 1 (Bindless::Layout), indexed from the push block
                }
                // A storage buffer's V# words may be read through a guest constant table; its
                // pointer is a descriptor of its own (16384 + root) and stays in the layout in
                // table mode too, where only the buffer descriptors themselves are dropped.
                if (descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer) {
                    for (u32 i = 0; i < descriptor.dwords && i < descriptor.source.size(); ++i) {
                        if ((descriptor.table_mask & (1u << i)) == 0) {
                            continue;
                        }
                        const u32 table_binding = Shader::AbiV2::ConstantTableBinding(
                            stage->sw_stage == Shader::SwStage::Vertex, descriptor.source[i]);
                        const auto it = std::find_if(v2_tables.begin(), v2_tables.end(),
                                                     [table_binding](const auto& entry) {
                                                         return entry.first == table_binding;
                                                     });
                        if (it == v2_tables.end()) {
                            v2_tables.emplace_back(table_binding, stage_bit);
                        } else {
                            it->second |= stage_bit;
                        }
                    }
                }
                if (uses_table &&
                    descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer) {
                    continue; // set 2: the row's {address, size} entries, no descriptor
                }
                bindings.push_back({
                    .binding = descriptor.binding,
                    .descriptorType =
                        descriptor.kind == ShaderV2::DescriptorKind::Sampler
                            ? vk::DescriptorType::eSampler
                            : descriptor.kind == ShaderV2::DescriptorKind::SampledImage
                                  ? vk::DescriptorType::eSampledImage
                                  : descriptor.kind == ShaderV2::DescriptorKind::StorageImage
                                        ? vk::DescriptorType::eStorageImage
                                        : vk::DescriptorType::eStorageBuffer,
                    .descriptorCount = 1,
                    .stageFlags = stage_bit,
                });
                ++descriptors;
            }
            continue;
        }
        // The vertex stage's descriptors at their fixed base (Shader::Backend::VertexStart).
        const bool vertex = stage->sw_stage == Shader::SwStage::Vertex && !is_compute;
        const u32 before = binding;
        if (vertex) {
            binding = Shader::Backend::VertexUnifiedBase;
        }
        const auto add = [&](vk::DescriptorType type, u32 count) {
            bindings.push_back({
                .binding = binding,
                .descriptorType = type,
                .descriptorCount = count,
                .stageFlags = stage_bit,
            });
            binding += count;
            descriptors += count;
        };
        for (size_t i = 0; i < stage->buffers.size(); ++i) {
            add(vk::DescriptorType::eStorageBuffer, 1);
        }
        for (const auto& image : stage->images) {
            add(image.is_written ? vk::DescriptorType::eStorageImage
                                 : vk::DescriptorType::eSampledImage,
                image.NumBindings(*stage));
        }
        for (size_t i = 0; i < stage->samplers.size(); ++i) {
            add(vk::DescriptorType::eSampler, 1);
        }
        if (vertex) {
            binding = before;
        }
    }
    for (const auto& [table_binding, table_stages] : v2_tables) {
        bindings.push_back({
            .binding = table_binding,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = table_stages,
        });
        ++descriptors;
    }
    uses_push_descriptors = descriptors < instance.MaxPushDescriptors();
    if (v2_stages != 0 && !uses_push_descriptors) {
        static std::atomic<u32> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 16) {
            std::printf("V2 pipeline layout: %s %u descriptors, max push %u: descriptor set, not "
                        "push descriptors\n",
                        kind, descriptors, instance.MaxPushDescriptors());
        }
    }
    const auto device = instance.GetDevice();
    auto [set_result, set_layout] = device.createDescriptorSetLayoutUnique({
        .flags = uses_push_descriptors ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
                                       : vk::DescriptorSetLayoutCreateFlagBits{},
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });
    ASSERT_MSG(set_result == vk::Result::eSuccess, "Failed to create {} descriptor set layout: {}",
               kind, vk::to_string(set_result));
    desc_layout = std::move(set_layout);

    // The mod block follows the 128-byte PushData; a device below the 208 bytes cannot bind the
    // pipeline, and the selection refuses the injection before it gets here.
    const bool mod_push = (v2_stages & Shader::AbiV2::ModPushStageBit) != 0;
    ASSERT_MSG(!(mod_push && has_bindless),
               "{}: the mod injection and bindless both write push offset {}", kind,
               Shader::AbiV2::BindlessPushOffset);
    ASSERT_MSG(!mod_push || instance.MaxPushConstants() >=
                                Shader::AbiV2::ModPushOffset + Shader::AbiV2::ModPushSize,
               "{}: mod push block needs {} bytes, the device has {}", kind,
               Shader::AbiV2::ModPushOffset + Shader::AbiV2::ModPushSize,
               instance.MaxPushConstants());
    const u32 bindless_push_size = Shader::AbiV2::BindlessPushOffset +
                                   u32(sizeof(Shader::AbiV2::BindlessPushData));
    ASSERT_MSG(!has_bindless || instance.MaxPushConstants() >= bindless_push_size,
               "{}: bindless push block needs {} bytes, the device has {}", kind,
               bindless_push_size, instance.MaxPushConstants());
    // One range per pipeline layout: Vulkan forbids two push-constant ranges from naming the same
    // stage, and the graphics layout covers every graphics stage. A mod's vertex block extends
    // the one range; the other stages simply never read past their own members.
    const vk::PushConstantRange push_constants[1]{
        {
            .stageFlags = push_stages,
            .offset = 0,
            .size = uses_table ? (has_bindless ? bindless_push_size
                                              : u32(sizeof(u32)))
                    : has_bindless ? bindless_push_size
                    : mod_push     ? Shader::AbiV2::ModPushOffset + Shader::AbiV2::ModPushSize
                                   : u32(sizeof(Shader::PushData)),
        },
    };
    const vk::DescriptorSetLayout set = *desc_layout;
    // Set 1 is the global sampled-image and sampler arrays: one layout object, one persistent
    // descriptor set the binder binds with the per-draw indices. Set 2 is the per-draw table;
    // when the pipeline has no set 1, an empty layout keeps the table at index 2.
    const vk::DescriptorSetLayout bindless_layout =
        has_bindless ? Bindless::Layout() : vk::DescriptorSetLayout{};
    if (uses_table && !has_bindless) {
        auto [gap_result, gap] = device.createDescriptorSetLayoutUnique({});
        ASSERT_MSG(gap_result == vk::Result::eSuccess,
                   "{}: empty descriptor set layout: {}", kind, vk::to_string(gap_result));
        table_gap_layout = std::move(gap);
    }
    const vk::DescriptorSetLayout set_layouts[3]{
        set, has_bindless ? bindless_layout : table_gap_layout ? *table_gap_layout
                                                                  : vk::DescriptorSetLayout{},
        uses_table ? V2Table::Layout() : vk::DescriptorSetLayout{}};
    auto [layout_result, layout] = device.createPipelineLayoutUnique({
        .setLayoutCount = uses_table ? 3U : has_bindless ? 2U : 1U,
        .pSetLayouts = set_layouts,
        .pushConstantRangeCount = 1U,
        .pPushConstantRanges = push_constants,
    });
    ASSERT_MSG(layout_result == vk::Result::eSuccess, "Failed to create {} pipeline layout: {}",
               kind, vk::to_string(layout_result));
    pipeline_layout = std::move(layout);
    SetObjectName(device, *pipeline_layout, "{} PipelineLayout {}", kind, debug_name);
}

void Pipeline::BindResources(DescriptorWrites& set_writes, const Shader::PushData& push_data,
                             std::span<const vk::DescriptorImageInfo> image_infos,
                             std::span<const vk::DescriptorBufferInfo> buffer_infos,
                             std::span<const vk::DescriptorBufferInfo> table_infos,
                             const Shader::AbiV2::ModPushData* mod_push,
                             const Shader::AbiV2::BindlessPushData* bindless_push,
                             u32 table_row) const {
    const auto bind_point =
        IsCompute() ? vk::PipelineBindPoint::eCompute : vk::PipelineBindPoint::eGraphics;
    const auto stage_flags = IsCompute() ? vk::ShaderStageFlagBits::eCompute : AllGraphicsStageBits;
    const vk::PipelineLayout layout = *pipeline_layout;
    const Shader::AbiV2::ModPushData mod =
        mod_push != nullptr ? *mod_push : Shader::AbiV2::ModPushData{};
    const bool push_mod = mod_push != nullptr;
    const Shader::AbiV2::BindlessPushData bindless =
        bindless_push != nullptr ? *bindless_push : Shader::AbiV2::BindlessPushData{};
    const bool push_bindless = bindless_push != nullptr;
    const vk::DescriptorSet bindless_set = has_bindless ? Bindless::Set() : vk::DescriptorSet{};
    const vk::DescriptorSet table_set = uses_table ? V2Table::Set() : vk::DescriptorSet{};
    const bool push_table = uses_table;
    scheduler.Record([layout, stage_flags, push_data, mod, push_mod, bindless, push_bindless,
                      bindless_set, table_set, push_table, table_row,
                      bind_point](vk::CommandBuffer cmdbuf) {
        if (push_table) {
            // The row index is the only draw state in the push block; the module reads the
            // rest from the row.
            cmdbuf.pushConstants(layout, stage_flags, 0u, u32(sizeof(u32)), &table_row);
        } else {
            cmdbuf.pushConstants(layout, stage_flags, 0u, sizeof(push_data), &push_data);
        }
        // The layout has one push-constant range covering every graphics stage (two ranges
        // naming the same stage are invalid), so every push must name that whole set of stages
        // (VUID-vkCmdPushConstants-offset-01796); the block itself is read by one stage.
        if (push_mod) {
            cmdbuf.pushConstants(layout, stage_flags, Shader::AbiV2::ModPushOffset,
                                 sizeof(mod), &mod);
        }
        if (push_bindless) {
            cmdbuf.pushConstants(layout, stage_flags, Shader::AbiV2::BindlessPushOffset,
                                 sizeof(bindless), &bindless);
        }
        if (bindless_set) {
            cmdbuf.bindDescriptorSets(bind_point, layout, Shader::AbiV2::BindlessSet,
                                      bindless_set, {});
        }
        if (table_set) {
            cmdbuf.bindDescriptorSets(bind_point, layout, Shader::AbiV2::TableSet, table_set, {});
        }
    });
    if (set_writes.empty()) {
        return;
    }
    if (!uses_push_descriptors) {
        // Descriptor set updates are device calls: they stay on this thread.
        const auto desc_set = desc_heap.Commit(*desc_layout);
        for (auto& write : set_writes) {
            write.dstSet = desc_set;
        }
        instance.GetDevice().updateDescriptorSets(set_writes, {});
        scheduler.Record([bind_point, layout, desc_set](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindDescriptorSets(bind_point, layout, 0, desc_set, {});
        });
        return;
    }
    if (!scheduler.IsRecordingDeferred()) {
        scheduler.Record([&](vk::CommandBuffer cmdbuf) {
            cmdbuf.pushDescriptorSetKHR(bind_point, layout, 0, set_writes);
        });
        return;
    }
    // Deferred recording: the writes and the infos they point to are copied into the recording
    // chunk with the pointers aimed at the copies. When every write points into the caller's
    // info arrays (draws and dispatches), each array is copied once and the pointers rebased
    // (a copy per descriptor cost the recording thread ~3% of its time).
    const auto within = [](const auto* p, u32 count, const auto& array) {
        return p >= array.data() && p + count <= array.data() + array.size();
    };
    // A v2 draw's table descriptors point into their own array; a write belongs to exactly one
    // info array, so the rebase picks the array it was found in.
    const bool bulk =
        (!image_infos.empty() || !buffer_infos.empty() || !table_infos.empty()) &&
        std::ranges::all_of(set_writes, [&](const vk::WriteDescriptorSet& write) {
            return !write.pTexelBufferView &&
                   (!write.pImageInfo ||
                    within(write.pImageInfo, write.descriptorCount, image_infos)) &&
                   (!write.pBufferInfo ||
                    within(write.pBufferInfo, write.descriptorCount, buffer_infos) ||
                    within(write.pBufferInfo, write.descriptorCount, table_infos));
        });
    std::span<const vk::WriteDescriptorSet> writes;
    if (bulk) {
        scheduler.ReserveRecordData(set_writes.size() * sizeof(vk::WriteDescriptorSet) +
                                    image_infos.size_bytes() + buffer_infos.size_bytes() +
                                    table_infos.size_bytes() + 256);
        writes = scheduler.RecordData(std::span<const vk::WriteDescriptorSet>{set_writes});
        const auto images = scheduler.RecordData(image_infos);
        const auto buffers = scheduler.RecordData(buffer_infos);
        const auto tables = scheduler.RecordData(table_infos);
        for (auto& write : std::span{const_cast<vk::WriteDescriptorSet*>(writes.data()),
                                     writes.size()}) {
            if (write.pImageInfo) {
                write.pImageInfo = images.data() + (write.pImageInfo - image_infos.data());
            }
            if (write.pBufferInfo) {
                write.pBufferInfo =
                    within(write.pBufferInfo, write.descriptorCount, buffer_infos)
                        ? buffers.data() + (write.pBufferInfo - buffer_infos.data())
                        : tables.data() + (write.pBufferInfo - table_infos.data());
            }
        }
    } else {
        size_t bytes = set_writes.size() * sizeof(vk::WriteDescriptorSet) + 64;
        for (const auto& write : set_writes) {
            bytes += write.descriptorCount *
                         (sizeof(vk::DescriptorBufferInfo) + sizeof(vk::DescriptorImageInfo) +
                          sizeof(vk::BufferView)) +
                     32;
        }
        scheduler.ReserveRecordData(bytes);
        writes = scheduler.RecordData(std::span<const vk::WriteDescriptorSet>{set_writes});
        for (auto& write : std::span{const_cast<vk::WriteDescriptorSet*>(writes.data()),
                                     writes.size()}) {
            if (write.pBufferInfo) {
                write.pBufferInfo =
                    scheduler.RecordData(std::span{write.pBufferInfo, write.descriptorCount}).data();
            }
            if (write.pImageInfo) {
                write.pImageInfo =
                    scheduler.RecordData(std::span{write.pImageInfo, write.descriptorCount}).data();
            }
            if (write.pTexelBufferView) {
                write.pTexelBufferView =
                    scheduler.RecordData(std::span{write.pTexelBufferView, write.descriptorCount})
                        .data();
            }
        }
    }
    scheduler.Record([bind_point, layout, writes](vk::CommandBuffer cmdbuf) {
        cmdbuf.pushDescriptorSetKHR(bind_point, layout, 0, writes);
    });
}

std::string Pipeline::GetDebugString() const {
    std::string names;
    for (const Shader::Info* stage : stages) {
        if (stage) {
            const auto name = PipelineCache::GetShaderName(stage->hw_stage, stage->pgm_hash);
            names = names.empty() ? name : fmt::format("{},{}", names, name);
        }
    }
    return names;
}

// ComputePipeline

ComputePipeline::ComputePipeline(const Instance& instance, Scheduler& scheduler,
                                 DescriptorHeap& desc_heap, const Shader::Profile& profile,
                                 vk::PipelineCache pipeline_cache, ComputePipelineKey compute_key_,
                                 const Shader::Info& info, vk::ShaderModule module,
                                 SerializationSupport& sdata, bool preloading,
                                 const Deferral* deferral,
                                 const std::vector<ShaderV2::DescriptorBinding>* v2_descriptors_)
    : Pipeline{instance, scheduler, desc_heap, profile, true}, compute_key{compute_key_} {
    stages[u32(Shader::SwStage::Compute)] = &info;
    // Before the layouts: a v2 module's bindings are its Plan slots, so the old backend's
    // per-resource bindings must not be declared (and its constants/LDS buffer must not be
    // bound) for this pipeline.
    if (v2_descriptors_ != nullptr) {
        constexpr u32 stage = u32(Shader::SwStage::Compute);
        // Compute modules do not report their flat use: the record stays bound for them.
        v2_stages |= (1u << stage) | Shader::AbiV2::FlatStageBit(stage);
        v2_descriptors[stage] = *v2_descriptors_;
    }
    const auto debug_name = GetDebugString();
    CreateLayouts(vk::ShaderStageFlagBits::eCompute, "Compute", debug_name);
    // A host replacement (games/<game>.cpp) runs on the layout the captured program just made:
    // its bindings are the captured program's buffers in order and it reads the same PushData.
    if (const auto* replacement = ShaderReplace::Find(info.pgm_hash)) {
        // The translator appends its own buffers (the page table, the fault buffer) after the
        // program's: the replacement uses the first ones and may leave the rest unread.
        const size_t wanted = replacement->expected_buffers;
        bool contract = info.buffers.size() >= wanted;
        for (size_t i = 0; contract && i < wanted; ++i) {
            contract = !info.buffers[i].IsSpecial();
        }
        if (!contract) {
            std::printf("Replacement shader %s: cs_%016llx has %zu buffers, %zu images, %zu "
                        "samplers: not the captured contract, kept the game's program\n",
                        replacement->name, static_cast<unsigned long long>(info.pgm_hash),
                        info.buffers.size(), info.images.size(), info.samplers.size());
        } else {
            const bool verify = ShaderReplace::VerifyVariant(*replacement) &&
                                ShaderReplace::GuardAddress(instance) != 0;
            replacement_module =
                ShaderReplace::CreateModule(instance.GetDevice(), *replacement, verify);
            if (replacement_module) {
                module = *replacement_module;
                ShaderReplace::NoteReplaced(info.pgm_hash);
                if (verify) {
                    ShaderReplace::NoteVerifyPipeline(info.pgm_hash);
                }
                static std::atomic<u64> told{0};
                if (told.exchange(info.pgm_hash, std::memory_order_relaxed) != info.pgm_hash) {
                    LOG_INFO(Render_Vulkan, "Replacement shader {} for cs_{:016x}{}", replacement->name,
                             info.pgm_hash, verify ? " (verify)" : "");
                }
            }
        }
    }
    const u64 program_hash = info.pgm_hash;
    const u64 permutation = compute_key.value;
    const auto build = [this, module, pipeline_cache, preloading, debug_name, program_hash,
                        permutation] {
        const vk::ComputePipelineCreateInfo pipeline_ci{
            .flags = BbShaderStats::PipelineFlags(),
            .stage =
                {
                    .pNext = this->instance.IsSubgroupSize64Supported(
                                 vk::ShaderStageFlagBits::eCompute)
                                 ? &Wave64
                                 : nullptr,
                    .stage = vk::ShaderStageFlagBits::eCompute,
                    .module = module,
                    .pName = "main",
                },
            .layout = *pipeline_layout,
        };
        const vk::Device device = this->instance.GetDevice();
        std::shared_lock cache_lock{DriverPcache::CacheMutex()};
        pipeline = CheckPipeline(device.createComputePipelineUnique(pipeline_cache, pipeline_ci),
                                 preloading, "compute");
        SetObjectName(device, *pipeline, "Compute Pipeline {}", debug_name);
        const BbShaderStats::Stage stage{program_hash, permutation, permutation,
                                         u32(Shader::HwStage::Compute),
                                         u32(Shader::SwStage::Compute)};
        BbShaderStats::Capture(device, *pipeline, std::span{&stage, 1});
    };
    if (preloading) {
        build();
    } else {
        BuildOrDefer(deferral, build);
    }
}

ComputePipeline::~ComputePipeline() = default;

// GraphicsPipeline

namespace {

/// The dynamic state: everything Vulkan allows except what the key holds.
boost::container::static_vector<vk::DynamicState, 32> DynamicStates(const Instance& instance,
                                                                    bool has_vertex_bindings) {
    boost::container::static_vector<vk::DynamicState, 32> states = {
        vk::DynamicState::eViewportWithCount,  vk::DynamicState::eScissorWithCount,
        vk::DynamicState::eBlendConstants,     vk::DynamicState::eDepthTestEnable,
        vk::DynamicState::eDepthWriteEnable,   vk::DynamicState::eDepthCompareOp,
        vk::DynamicState::eDepthBiasEnable,    vk::DynamicState::eDepthBias,
        vk::DynamicState::eStencilTestEnable,  vk::DynamicState::eStencilReference,
        vk::DynamicState::eStencilCompareMask, vk::DynamicState::eStencilWriteMask,
        vk::DynamicState::eStencilOp,          vk::DynamicState::eCullMode,
        vk::DynamicState::eFrontFace,          vk::DynamicState::eRasterizerDiscardEnable,
        vk::DynamicState::eLineWidth,          vk::DynamicState::ePrimitiveRestartEnable,
    };
    if (instance.IsDepthBoundsSupported()) {
        states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
        states.push_back(vk::DynamicState::eDepthBounds);
    }
    if (instance.IsDynamicColorWriteMaskSupported()) {
        states.push_back(vk::DynamicState::eColorWriteMaskEXT);
    }
    if (instance.IsVertexInputDynamicState()) {
        states.push_back(vk::DynamicState::eVertexInputEXT);
    } else if (has_vertex_bindings) {
        states.push_back(vk::DynamicState::eVertexInputBindingStride);
    }
    return states;
}

/// The blend state of color attachment `i`, with GCN's differences from Vulkan emulated.
vk::PipelineColorBlendAttachmentState BlendAttachment(const Instance& instance,
                                                      const GraphicsPipelineKey& key, u32 i) {
    const auto& control = key.blend_controls[i];
    const auto src_color = GcnToVk::BlendFactor(control.color_src_factor);
    const auto dst_color = GcnToVk::BlendFactor(control.color_dst_factor);
    const auto color_blend = GcnToVk::BlendOp(control.color_func);
    const bool separate = control.separate_alpha_blend;
    const auto src_alpha = separate ? GcnToVk::BlendFactor(control.alpha_src_factor) : src_color;
    const auto dst_alpha = separate ? GcnToVk::BlendFactor(control.alpha_dst_factor) : dst_color;
    const auto alpha_blend = separate ? GcnToVk::BlendOp(control.alpha_func) : color_blend;

    // Vulkan ignores factors for min/max, but a factor zeroing one operand makes the operation
    // a selection (min(s, 0) = 0, max(s, 0) = s for normalized alpha): an equivalent add.
    auto eff_src_alpha = src_alpha;
    auto eff_dst_alpha = dst_alpha;
    auto eff_alpha_blend = alpha_blend;
    if (alpha_blend == vk::BlendOp::eMin || alpha_blend == vk::BlendOp::eMax) {
        const bool takes_max = alpha_blend == vk::BlendOp::eMax;
        if (src_alpha == vk::BlendFactor::eOne && dst_alpha == vk::BlendFactor::eZero) {
            eff_alpha_blend = vk::BlendOp::eAdd;
            eff_src_alpha = takes_max ? vk::BlendFactor::eOne : vk::BlendFactor::eZero;
            eff_dst_alpha = vk::BlendFactor::eZero;
        } else if (src_alpha == vk::BlendFactor::eZero && dst_alpha == vk::BlendFactor::eOne) {
            eff_alpha_blend = vk::BlendOp::eAdd;
            eff_src_alpha = vk::BlendFactor::eZero;
            eff_dst_alpha = takes_max ? vk::BlendFactor::eOne : vk::BlendFactor::eZero;
        }
    }
    const bool self_scale = key.color_buffers[i].blend_self_scale;
    const auto scaled_min_max = [](vk::BlendOp op, vk::BlendFactor src, vk::BlendFactor dst) {
        return (op == vk::BlendOp::eMin || op == vk::BlendOp::eMax) &&
               (src != vk::BlendFactor::eOne || dst != vk::BlendFactor::eOne);
    };
    if ((scaled_min_max(color_blend, src_color, dst_color) && !self_scale) ||
        scaled_min_max(eff_alpha_blend, eff_src_alpha, eff_dst_alpha)) {
        LOG_WARNING(Render_Vulkan,
                    "Unimplemented use of min/max blend op with blend factor not equal to one.");
    }

    constexpr auto AllComponents = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    vk::PipelineColorBlendAttachmentState state{
        .blendEnable = control.enable,
        .srcColorBlendFactor = src_color,
        .dstColorBlendFactor = dst_color,
        .colorBlendOp = color_blend,
        .srcAlphaBlendFactor = eff_src_alpha,
        .dstAlphaBlendFactor = eff_dst_alpha,
        .alphaBlendOp = eff_alpha_blend,
        .colorWriteMask =
            instance.IsDynamicColorWriteMaskSupported() ? AllComponents : key.write_masks[i],
    };
    // The shader squares its output for this attachment (PsColorBuffer::blend_self_scale): the
    // factors must not scale again.
    if (self_scale) {
        LOG_WARNING(Render_Vulkan,
                    "Emulating scaled min/max blend with squared shader output on attachment {}",
                    i);
        state.srcColorBlendFactor = vk::BlendFactor::eOne;
        state.dstColorBlendFactor = vk::BlendFactor::eOne;
    }
    // With alpha masked out of the export (CB_SHADER_MASK), GCN blends with source alpha 1;
    // the shader still writes 0 there, so alpha-based color factors are resolved here.
    const bool alpha_masked_out =
        (key.cb_shader_mask.GetMask(i) & Gcn::ColorBufferMask::ComponentA) == 0;
    const auto source_alpha_as_one = [](vk::BlendFactor factor) {
        return factor == vk::BlendFactor::eSrcAlpha ? vk::BlendFactor::eOne
                                                    : vk::BlendFactor::eZero; // 1 - A
    };
    const auto uses_source_alpha = [](vk::BlendFactor factor) {
        return factor == vk::BlendFactor::eSrcAlpha || factor == vk::BlendFactor::eOneMinusSrcAlpha;
    };
    if (alpha_masked_out && uses_source_alpha(src_color)) {
        state.srcColorBlendFactor = source_alpha_as_one(src_color);
    }
    if (alpha_masked_out && uses_source_alpha(dst_color)) {
        state.dstColorBlendFactor = source_alpha_as_one(dst_color);
    }
    return state;
}

/// bine-dev-sdk: hands the pair's v2 plans to BineQueryDrawSemantics (once per pipeline).
void NoteDevSemantics(
    std::span<const Shader::Info*, MaxShaderStages> infos,
    const std::array<const std::vector<ShaderV2::DescriptorBinding>*, MaxShaderStages>& descriptors,
    const std::array<const GcnV2::Plan::MotionPlan*, MaxShaderStages>& motion,
    const std::array<GcnV2::Plan::UpscaleHints, MaxShaderStages>& upscale) {
    constexpr u32 vertex = u32(Shader::SwStage::Vertex);
    constexpr u32 fragment = u32(Shader::SwStage::Fragment);
    if (infos[vertex] == nullptr || descriptors[vertex] == nullptr) {
        return;
    }
    BineDev::PipelinePlans plans;
    plans.vs_hash = infos[vertex]->pgm_hash;
    plans.vs_motion = motion[vertex];
    plans.vs_hints = &upscale[vertex];
    plans.num_descriptors = u32(descriptors[vertex]->size());
    if (infos[fragment] != nullptr) {
        plans.ps_hash = infos[fragment]->pgm_hash;
        if (descriptors[fragment] != nullptr) {
            plans.ps_hints = &upscale[fragment];
            plans.num_descriptors += u32(descriptors[fragment]->size());
        }
    }
    BineDev::NotePipeline(plans);
}

} // namespace

GraphicsPipeline::GraphicsPipeline(
    const Instance& instance, Scheduler& scheduler, DescriptorHeap& desc_heap,
    const Shader::Profile& profile, const GraphicsPipelineKey& key_,
    vk::PipelineCache pipeline_cache, std::span<const Shader::Info*, MaxShaderStages> infos,
    std::span<const Shader::RuntimeInfo, MaxShaderStages> runtime_infos,
    std::optional<const Shader::Gcn::FetchShaderData> fetch_shader_,
    std::span<const vk::ShaderModule> modules, SerializationSupport& sdata, bool preloading,
    const Deferral* deferral, std::function<void(const SerializationSupport&)> on_compiled,
    std::array<const std::vector<ShaderV2::DescriptorBinding>*, MaxShaderStages> v2_descriptors_,
    std::array<const GcnV2::Plan::MotionPlan*, MaxShaderStages> v2_motion_,
    bool mod_push, const std::array<float, 16>& mod_params_,
    std::array<GcnV2::Plan::UpscaleHints, MaxShaderStages> v2_upscale_)
    : Pipeline{instance, scheduler, desc_heap, profile, false}, key{key_},
      fetch_shader{std::move(fetch_shader_)} {
    v2_stages = key.v2_stages;
    uses_table = (v2_stages & Shader::AbiV2::TableStageBit) != 0;
    has_mod_push = mod_push;
    mod_params = mod_params_;
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (v2_descriptors_[stage] != nullptr) {
            v2_descriptors[stage] = *v2_descriptors_[stage];
            v2_upscale[stage] = v2_upscale_[stage];
        }
        if (v2_motion_[stage] != nullptr) {
            v2_motion[stage] = *v2_motion_[stage];
            v2_motion_present[stage] = true;
        }
    }
    std::ranges::copy(infos, stages.begin());
    NoteDevSemantics(infos, v2_descriptors_, v2_motion_, v2_upscale_);
    CreateLayouts(AllGraphicsStageBits, "Graphics", GetDebugString());
    const std::vector<Shader::RuntimeInfo> stage_runtime_infos(runtime_infos.begin(),
                                                               runtime_infos.end());
    std::array<vk::ShaderModule, MaxShaderStages> stage_modules{};
    std::copy_n(modules.begin(), std::min<size_t>(modules.size(), MaxShaderStages),
                stage_modules.begin());
    // Deferred only with dynamic vertex input: the static one reads the V#s through the stages'
    // user data, which the GPU command thread rewrites draw by draw.
    if (!deferral || preloading || !instance.IsVertexInputDynamicState()) {
        Build(runtime_infos, stage_modules, sdata, pipeline_cache, preloading);
        return;
    }
    BuildOrDefer(deferral, [this, stage_runtime_infos, stage_modules, pipeline_cache,
                            on_compiled = std::move(on_compiled)] {
        SerializationSupport data{};
        Build(std::span<const Shader::RuntimeInfo, MaxShaderStages>{stage_runtime_infos.data(),
                                                                    MaxShaderStages},
              stage_modules, data, pipeline_cache, false);
        if (on_compiled) {
            on_compiled(data);
        }
    });
}

void GraphicsPipeline::Build(std::span<const Shader::RuntimeInfo, MaxShaderStages> runtime_infos,
                             const std::array<vk::ShaderModule, MaxShaderStages>& modules,
                             SerializationSupport& sdata, vk::PipelineCache pipeline_cache,
                             bool preloading) {
    const vk::Device device = instance.GetDevice();
    const auto debug_name = GetDebugString();
    const auto& fs_info = runtime_infos[u32(Shader::SwStage::Fragment)].hw.fs;

    // Vertex input (static only without dynamic vertex input).
    if (!preloading && !instance.IsVertexInputDynamicState()) {
        VertexInputs<Gcn::Buffer> guest_buffers;
        const auto& vs_info = runtime_infos[u32(Shader::SwStage::Vertex)].sw.vs;
        GetVertexInputs(sdata.vertex_attributes, sdata.vertex_bindings, sdata.divisors,
                        guest_buffers, vs_info.step_rate_0, vs_info.step_rate_1);
    }
    const vk::PipelineVertexInputDivisorStateCreateInfo divisor_state{
        .vertexBindingDivisorCount = static_cast<u32>(sdata.divisors.size()),
        .pVertexBindingDivisors = sdata.divisors.data(),
    };
    const vk::PipelineVertexInputStateCreateInfo vertex_input{
        .pNext = sdata.divisors.empty() ? nullptr : &divisor_state,
        .vertexBindingDescriptionCount = static_cast<u32>(sdata.vertex_bindings.size()),
        .pVertexBindingDescriptions = sdata.vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(sdata.vertex_attributes.size()),
        .pVertexAttributeDescriptions = sdata.vertex_attributes.data(),
    };

    // Rect and quad lists are drawn as patches (auxiliary tessellation shaders).
    const vk::PipelineInputAssemblyStateCreateInfo input_assembly{
        .topology = GcnToVk::PrimitiveType(key.prim_type),
    };
    const bool is_rect_list = key.prim_type == Gcn::PrimitiveType::RectList;
    const bool is_quad_list = key.prim_type == Gcn::PrimitiveType::QuadList;
    const vk::PipelineTessellationStateCreateInfo tessellation_state{
        .patchControlPoints = is_rect_list ? 3U : (is_quad_list ? 4U : key.patch_control_points),
    };

    vk::StructureChain raster_chain = {
        vk::PipelineRasterizationStateCreateInfo{
            .depthClampEnable = key.depth_clamp_enable &&
                                (!key.depth_clip_enable || instance.IsDepthClipEnableSupported()),
            .rasterizerDiscardEnable = false,
            .polygonMode = GcnToVk::PolygonMode(key.polygon_mode),
            .lineWidth = 1.0f,
        },
        vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT{
            .provokingVertexMode = key.provoking_vtx_last == Gcn::ProvokingVtxLast::First
                                       ? vk::ProvokingVertexModeEXT::eFirstVertex
                                       : vk::ProvokingVertexModeEXT::eLastVertex,
        },
        vk::PipelineRasterizationDepthClipStateCreateInfoEXT{
            .depthClipEnable = key.depth_clip_enable,
        },
    };
    if (!instance.IsProvokingVertexSupported()) {
        raster_chain.unlink<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT>();
    }
    if (!instance.IsDepthClipEnableSupported()) {
        raster_chain.unlink<vk::PipelineRasterizationDepthClipStateCreateInfoEXT>();
    }

    if (!preloading) {
        sdata.multisampling = {
            .rasterizationSamples = GcnToVk::NumSamples(
                key.num_samples, instance.GetColorSampleCounts() & instance.GetDepthSampleCounts()),
            .sampleShadingEnable =
                fs_info.addr_flags.persp_sample_ena || fs_info.addr_flags.linear_sample_ena,
        };
    }
    const vk::PipelineViewportDepthClipControlCreateInfoEXT clip_control{
        .negativeOneToOne = key.clip_space == Gcn::ClipSpace::MinusWToW,
    };
    const vk::PipelineViewportStateCreateInfo viewport_info{
        .pNext = instance.IsDepthClipControlSupported() ? &clip_control : nullptr,
    };
    const auto dynamic_states = DynamicStates(instance, !sdata.vertex_bindings.empty());
    const vk::PipelineDynamicStateCreateInfo dynamic_info{
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };

    // BB_SPEC_CONST: the color-export state stays out of the module and is supplied here, from
    // the pipeline key (a preloaded pipeline has no runtime_infos from the cache). A v2 fragment
    // module declares the same 56 ids (swizzle and format) and the binder sets the v2 export
    // state from the key too.
    const bool v2_fragment =
        (key.v2_stages & (1u << u32(Shader::SwStage::Fragment))) != 0;
    std::array<u32, Shader::AbiV2::SpecConstantCount> spec_values{};
    std::array<vk::SpecializationMapEntry, Shader::AbiV2::SpecConstantCount> spec_entries{};
    vk::SpecializationInfo fragment_spec{};
    if ((v2_fragment || Shader::AbiV2::Enabled()) &&
        stages[u32(Shader::SwStage::Fragment)] &&
        stages[u32(Shader::SwStage::Fragment)]->mrt_mask != 0) {
        Shader::AbiV2::FillColorConstants(spec_values, key.color_buffers);
        for (u32 id = 0; id < Shader::AbiV2::SpecConstantCount; ++id) {
            spec_entries[id] =
                vk::SpecializationMapEntry{id, id * u32(sizeof(u32)), u32(sizeof(u32))};
        }
        fragment_spec =
            vk::SpecializationInfo{Shader::AbiV2::SpecConstantCount, spec_entries.data(),
                                   Shader::AbiV2::SpecConstantCount * sizeof(u32),
                                   spec_values.data()};
    }

    // Stages: the translated ones, or generated ones where the primitive needs them.
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, MaxShaderStages> shaders;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, vk::ShaderModule module,
                               const vk::SpecializationInfo* specialization = nullptr) {
        shaders.push_back({
            .pNext = instance.IsSubgroupSize64Supported(stage) ? &Wave64 : nullptr,
            .stage = stage,
            .module = module,
            .pName = "main",
            .pSpecializationInfo = specialization,
        });
    };
    const auto translated = [&](Shader::SwStage stage) -> vk::ShaderModule {
        return stages[u32(stage)] ? modules[u32(stage)] : vk::ShaderModule{};
    };
    if (const auto module = translated(Shader::SwStage::Vertex)) {
        add_stage(vk::ShaderStageFlagBits::eVertex, module);
    }
    if (const auto module = translated(Shader::SwStage::Geometry)) {
        add_stage(vk::ShaderStageFlagBits::eGeometry, module);
    }
    if (const auto module = translated(Shader::SwStage::TessellationControl)) {
        add_stage(vk::ShaderStageFlagBits::eTessellationControl, module);
    } else if (is_rect_list || is_quad_list) {
        if (!preloading) {
            sdata.tcs = Shader::Backend::SPIRV::EmitAuxilaryTessShader(
                is_quad_list ? AuxShaderType::QuadListTCS : AuxShaderType::RectListTCS, fs_info);
        }
        add_stage(vk::ShaderStageFlagBits::eTessellationControl, CompileSPV(sdata.tcs, device));
    }
    if (const auto module = translated(Shader::SwStage::TessellationEval)) {
        add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, module);
    } else if (is_rect_list || is_quad_list) {
        if (!preloading) {
            sdata.tes = Shader::Backend::SPIRV::EmitAuxilaryTessShader(
                AuxShaderType::PassthroughTES, fs_info);
        }
        add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, CompileSPV(sdata.tes, device));
    }
    if (const auto module = translated(Shader::SwStage::Fragment)) {
        add_stage(vk::ShaderStageFlagBits::eFragment, module,
                  fragment_spec.mapEntryCount != 0 ? &fragment_spec : nullptr);
    } else if (preloading ? !sdata.fragment.empty() : fs_info.clip_distance_emulation) {
        if (!preloading) {
            const auto& vs = runtime_infos[u32(Shader::SwStage::Vertex)].hw.vs;
            sdata.fragment = Shader::Backend::SPIRV::EmitDiscardFragmentShader(vs.outputs);
        }
        add_stage(vk::ShaderStageFlagBits::eFragment, CompileSPV(sdata.fragment, device));
    }

    // Attachments.
    const auto depth_format =
        instance.GetSupportedFormat(GcnToVk::DepthFormat(key.z_format, key.stencil_format),
                                    vk::FormatFeatureFlagBits2::eDepthStencilAttachment);
    std::array<vk::Format, Shader::IR::NumRenderTargets> color_formats;
    for (u32 i = 0; i < key.num_color_attachments; ++i) {
        const auto& color = key.color_buffers[i];
        const auto format = instance.GetSupportedFormat(
            GcnToVk::SurfaceFormat(color.data_format, color.num_format),
            vk::FormatFeatureFlagBits2::eColorAttachment);
        if (!instance.IsFormatSupported(format, vk::FormatFeatureFlagBits2::eColorAttachment)) {
            LOG_WARNING(Render_Vulkan, "color buffer format {} does not support COLOR_ATTACHMENT_BIT",
                        vk::to_string(format));
        }
        color_formats[i] = format;
    }
    std::array<vk::SampleCountFlagBits, Gcn::NUM_COLOR_BUFFERS> color_samples;
    std::ranges::transform(key.color_samples, color_samples.begin(), [this](u8 samples) {
        return samples ? GcnToVk::NumSamples(samples, instance.GetColorSampleCounts())
                       : vk::SampleCountFlagBits::e1;
    });
    const vk::AttachmentSampleCountInfoAMD mixed_samples{
        .colorAttachmentCount = key.num_color_attachments,
        .pColorAttachmentSamples = color_samples.data(),
        .depthStencilAttachmentSamples =
            GcnToVk::NumSamples(key.depth_samples, instance.GetDepthSampleCounts()),
    };
    const vk::PipelineRenderingCreateInfo rendering_ci{
        .pNext = instance.IsMixedDepthSamplesSupported() ? &mixed_samples : nullptr,
        .colorAttachmentCount = key.num_color_attachments,
        .pColorAttachmentFormats = color_formats.data(),
        .depthAttachmentFormat = key.z_format != Gcn::DepthBuffer::ZFormat::Invalid
                                     ? depth_format
                                     : vk::Format::eUndefined,
        .stencilAttachmentFormat = key.stencil_format != Gcn::DepthBuffer::StencilFormat::Invalid
                                       ? depth_format
                                       : vk::Format::eUndefined,
    };
    std::array<vk::PipelineColorBlendAttachmentState, Gcn::NUM_COLOR_BUFFERS> attachments;
    for (u32 i = 0; i < key.num_color_attachments; i++) {
        attachments[i] = BlendAttachment(instance, key, i);
    }
    const vk::PipelineColorBlendStateCreateInfo color_blending{
        .logicOpEnable =
            instance.IsLogicOpSupported() && key.logic_op != Gcn::ColorControl::LogicOp::Copy,
        .logicOp = GcnToVk::LogicOp(key.logic_op),
        .attachmentCount = key.num_color_attachments,
        .pAttachments = attachments.data(),
        .blendConstants = std::array{1.0f, 1.0f, 1.0f, 1.0f},
    };
    // Required without extended dynamic state 3 (it is all dynamic in practice).
    constexpr vk::PipelineDepthStencilStateCreateInfo depth_stencil_info{};

    const vk::GraphicsPipelineCreateInfo pipeline_ci{
        .pNext = &rendering_ci,
        .flags = BbShaderStats::PipelineFlags(),
        .stageCount = static_cast<u32>(shaders.size()),
        .pStages = shaders.data(),
        .pVertexInputState = !instance.IsVertexInputDynamicState() ? &vertex_input : nullptr,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = &tessellation_state,
        .pViewportState = &viewport_info,
        .pRasterizationState = &raster_chain.get(),
        .pMultisampleState = &sdata.multisampling,
        .pDepthStencilState =
            !instance.IsExtendedDynamicState3Supported() ? &depth_stencil_info : nullptr,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_info,
        .layout = *pipeline_layout,
    };
    std::shared_lock cache_lock{DriverPcache::CacheMutex()};
    pipeline = CheckPipeline(device.createGraphicsPipelineUnique(pipeline_cache, pipeline_ci),
                             preloading, "graphics");
    SetObjectName(device, *pipeline, "Graphics Pipeline {}", debug_name);
    std::array<BbShaderStats::Stage, MaxShaderStages> stats_stages{};
    size_t num_stats_stages = 0;
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (stages[stage]) {
            stats_stages[num_stats_stages++] = {
                stages[stage]->pgm_hash, key.stage_hashes[stage],
                std::hash<GraphicsPipelineKey>{}(key), u32(stages[stage]->hw_stage), stage};
        }
    }
    BbShaderStats::Capture(device, *pipeline,
                           std::span{stats_stages.data(), num_stats_stages});

    // The frame picker's ID variant recreates the fixed state from this.
    pick_support = sdata;
    pick_modules = modules;
    driver_cache = pipeline_cache;
}

vk::Pipeline GraphicsPipeline::GetPickPipeline() const {
    if (pick_pipeline) {
        return *pick_pipeline;
    }
    const vk::Device device = instance.GetDevice();
    const vk::Format pick_format = vk::Format::eR32Uint;

    // Stages: the game's vertex (and tessellation/geometry) modules, the flat ID fragment.
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, MaxShaderStages> shaders;
    boost::container::static_vector<vk::UniqueShaderModule, 4> owned;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, vk::ShaderModule module) {
        if (!module) {
            return;
        }
        shaders.push_back({
            .pNext = instance.IsSubgroupSize64Supported(stage) ? &Wave64 : nullptr,
            .stage = stage,
            .module = module,
            .pName = "main",
        });
    };
    owned.push_back(Check(device.createShaderModuleUnique({
        .codeSize = sizeof(PICK_ID_FRAG),
        .pCode = PICK_ID_FRAG,
    })));
    add_stage(vk::ShaderStageFlagBits::eVertex, pick_modules[u32(Shader::SwStage::Vertex)]);
    add_stage(vk::ShaderStageFlagBits::eGeometry, pick_modules[u32(Shader::SwStage::Geometry)]);
    vk::ShaderModule tcs = pick_modules[u32(Shader::SwStage::TessellationControl)];
    vk::ShaderModule tes = pick_modules[u32(Shader::SwStage::TessellationEval)];
    const bool patch = key.prim_type == Gcn::PrimitiveType::RectList ||
                       key.prim_type == Gcn::PrimitiveType::QuadList;
    if (!tcs && patch) {
        owned.push_back(vk::UniqueShaderModule{CompileSPV(pick_support.tcs, device)});
        tcs = *owned.back();
    }
    if (!tes && patch) {
        owned.push_back(vk::UniqueShaderModule{CompileSPV(pick_support.tes, device)});
        tes = *owned.back();
    }
    add_stage(vk::ShaderStageFlagBits::eTessellationControl, tcs);
    add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, tes);
    add_stage(vk::ShaderStageFlagBits::eFragment, *owned.front());

    if (shaders.empty() || !pick_modules[u32(Shader::SwStage::Vertex)]) {
        return {};
    }

    const vk::PipelineVertexInputDivisorStateCreateInfo divisor_state{
        .vertexBindingDivisorCount = static_cast<u32>(pick_support.divisors.size()),
        .pVertexBindingDivisors = pick_support.divisors.data(),
    };
    const vk::PipelineVertexInputStateCreateInfo vertex_input{
        .pNext = pick_support.divisors.empty() ? nullptr : &divisor_state,
        .vertexBindingDescriptionCount = static_cast<u32>(pick_support.vertex_bindings.size()),
        .pVertexBindingDescriptions = pick_support.vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(pick_support.vertex_attributes.size()),
        .pVertexAttributeDescriptions = pick_support.vertex_attributes.data(),
    };
    const vk::PipelineInputAssemblyStateCreateInfo input_assembly{
        .topology = GcnToVk::PrimitiveType(key.prim_type),
    };
    const bool is_rect_list = key.prim_type == Gcn::PrimitiveType::RectList;
    const bool is_quad_list = key.prim_type == Gcn::PrimitiveType::QuadList;
    const vk::PipelineTessellationStateCreateInfo tessellation_state{
        .patchControlPoints = is_rect_list ? 3U : (is_quad_list ? 4U : key.patch_control_points),
    };
    vk::StructureChain raster_chain = {
        vk::PipelineRasterizationStateCreateInfo{
            .depthClampEnable = key.depth_clamp_enable &&
                                (!key.depth_clip_enable || instance.IsDepthClipEnableSupported()),
            .rasterizerDiscardEnable = false,
            .polygonMode = GcnToVk::PolygonMode(key.polygon_mode),
            .lineWidth = 1.0f,
        },
        vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT{
            .provokingVertexMode = key.provoking_vtx_last == Gcn::ProvokingVtxLast::First
                                       ? vk::ProvokingVertexModeEXT::eFirstVertex
                                       : vk::ProvokingVertexModeEXT::eLastVertex,
        },
        vk::PipelineRasterizationDepthClipStateCreateInfoEXT{
            .depthClipEnable = key.depth_clip_enable,
        },
    };
    if (!instance.IsProvokingVertexSupported()) {
        raster_chain.unlink<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT>();
    }
    if (!instance.IsDepthClipEnableSupported()) {
        raster_chain.unlink<vk::PipelineRasterizationDepthClipStateCreateInfoEXT>();
    }
    const vk::PipelineViewportDepthClipControlCreateInfoEXT clip_control{
        .negativeOneToOne = key.clip_space == Gcn::ClipSpace::MinusWToW,
    };
    const vk::PipelineViewportStateCreateInfo viewport_info{
        .pNext = instance.IsDepthClipControlSupported() ? &clip_control : nullptr,
    };
    auto dynamic_states = DynamicStates(instance, !pick_support.vertex_bindings.empty());
    dynamic_states.erase(std::remove(dynamic_states.begin(), dynamic_states.end(),
                                     vk::DynamicState::eColorWriteMaskEXT),
                         dynamic_states.end());
    const vk::PipelineDynamicStateCreateInfo dynamic_info{
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    const vk::PipelineMultisampleStateCreateInfo multisampling{
        .rasterizationSamples = vk::SampleCountFlagBits::e1,
    };
    const vk::PipelineColorBlendAttachmentState attachment{
        .blendEnable = false,
        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
    };
    const vk::PipelineColorBlendStateCreateInfo color_blending{
        .logicOpEnable = false,
        .attachmentCount = 1,
        .pAttachments = &attachment,
    };
    constexpr vk::PipelineDepthStencilStateCreateInfo depth_stencil_info{};
    // The ID pass shares the game's depth attachment (the equality test keeps the replayed draw
    // to the pixels the real draw wrote); its format is the pipeline key's.
    const vk::Format pick_depth_format =
        key.z_format != Gcn::DepthBuffer::ZFormat::Invalid
            ? instance.GetSupportedFormat(GcnToVk::DepthFormat(key.z_format, key.stencil_format),
                                          vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
            : vk::Format::eUndefined;
    const vk::PipelineRenderingCreateInfo rendering_ci{
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &pick_format,
        .depthAttachmentFormat = pick_depth_format,
        .stencilAttachmentFormat = key.stencil_format != Gcn::DepthBuffer::StencilFormat::Invalid
                                       ? pick_depth_format
                                       : vk::Format::eUndefined,
    };
    const vk::GraphicsPipelineCreateInfo pipeline_ci{
        .pNext = &rendering_ci,
        .stageCount = static_cast<u32>(shaders.size()),
        .pStages = shaders.data(),
        .pVertexInputState = !instance.IsVertexInputDynamicState() ? &vertex_input : nullptr,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = &tessellation_state,
        .pViewportState = &viewport_info,
        .pRasterizationState = &raster_chain.get(),
        .pMultisampleState = &multisampling,
        .pDepthStencilState =
            !instance.IsExtendedDynamicState3Supported() ? &depth_stencil_info : nullptr,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_info,
        .layout = *pipeline_layout,
    };
    std::shared_lock cache_lock{DriverPcache::CacheMutex()};
    auto [result, created] = device.createGraphicsPipelineUnique(driver_cache, pipeline_ci);
    if (result != vk::Result::eSuccess) {
        std::printf("Frame picker: pipeline for %s refused: %s\n", GetDebugString().c_str(),
                    vk::to_string(result).c_str());
        return {};
    }
    pick_pipeline = std::move(created);
    SetObjectName(device, *pick_pipeline, "Pick Pipeline {}", GetDebugString());
    return *pick_pipeline;
}

GraphicsPipeline::~GraphicsPipeline() = default;

template <typename Attribute, typename Binding>
void GraphicsPipeline::GetVertexInputs(
    VertexInputs<Attribute>& attributes, VertexInputs<Binding>& bindings,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>& divisors,
    VertexInputs<Gcn::Buffer>& guest_buffers, u32 step_rate_0, u32 step_rate_1,
    std::span<const Gcn::Buffer> sharps) const {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    if (!fetch_shader || fetch_shader->attributes.empty()) {
        return;
    }
    const auto& vs_info = GetStage(Shader::SwStage::Vertex);
    const bool given = sharps.size() == fetch_shader->attributes.size();
    for (u32 index = 0; const auto& attrib : fetch_shader->attributes) {
        const auto step_rate = attrib.GetStepRate();
        const auto buffer = given ? sharps[index] : attrib.GetSharp(vs_info);
        ++index;
        // An impossible format is a V# read while the game rewrote it (seen with BBSC on,
        // 2026-10-14: data format 9 with number format 7): a float format for this draw instead
        // of ending the session.
        vk::Format format = GcnToVk::TrySurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        if (format == vk::Format::eUndefined) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_WARNING(Render_Vulkan, "vertex attribute {} with data format {} and number "
                            "format {}: read as 32-bit floats", attrib.semantic,
                            u32(buffer.GetDataFmt()), u32(buffer.GetNumberFmt()));
            }
            format = vk::Format::eR32G32B32A32Sfloat;
        }
        attributes.push_back(Attribute{
            .location = attrib.semantic,
            .binding = attrib.semantic,
            .format = format,
            .offset = 0,
        });
        bindings.push_back(Binding{
            .binding = attrib.semantic,
            .stride = buffer.GetStride(),
            .inputRate = step_rate == InstanceIdType::None ? vk::VertexInputRate::eVertex
                                                           : vk::VertexInputRate::eInstance,
        });
        const u32 divisor = step_rate == InstanceIdType::OverStepRate0   ? step_rate_0
                            : step_rate == InstanceIdType::OverStepRate1 ? step_rate_1
                                                                         : 1;
        if constexpr (std::is_same_v<Binding, vk::VertexInputBindingDescription2EXT>) {
            bindings.back().divisor = divisor;
        } else if (step_rate != InstanceIdType::None) {
            divisors.push_back({.binding = attrib.semantic, .divisor = divisor});
        }
        guest_buffers.emplace_back(buffer);
    }
}

template void GraphicsPipeline::GetVertexInputs(
    VertexInputs<vk::VertexInputAttributeDescription>&,
    VertexInputs<vk::VertexInputBindingDescription>&,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>&, VertexInputs<Gcn::Buffer>&, u32,
    u32, std::span<const Gcn::Buffer>) const;
template void GraphicsPipeline::GetVertexInputs(
    VertexInputs<vk::VertexInputAttributeDescription2EXT>&,
    VertexInputs<vk::VertexInputBindingDescription2EXT>&,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>&, VertexInputs<Gcn::Buffer>&, u32,
    u32, std::span<const Gcn::Buffer>) const;

} // namespace Vulkan
