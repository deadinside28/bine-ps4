// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Compute pipelines: the driver's create call, a host replacement's module and the stats
// capture, all under the driver cache lock (shared unless Vulkan validation serializes it).
#include <atomic>
#include <cstdio>

#include "common/assert.h"
#include "render/driver_pcache.h"
#include "render/pipeline.h"
#include "render/pipeline_common.h"
#include "render/shader_replace.h"
#include "render/shader_stats.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/bindings.h"
#include "shader/info.h"
#include "vulkan/instance.h"

namespace Vulkan {

// Real driver pipeline creations (pipeline_cache.cpp). A pipeline rebuilt from the store
// (`from_cache`) is a preloaded object, not a compile of this run.
extern std::atomic<u32> g_bb_compiles;
extern std::atomic<u32> g_bb_compiles_total;

ComputePipeline::ComputePipeline(Instance const& instance, Scheduler& scheduler,
                                 DescriptorHeap& desc_heap, Shader::Profile const& profile,
                                 vk::PipelineCache cache, ComputePipelineKey key,
                                 Shader::Info const& program_info,
                                 vk::ShaderModule shader_module,
                                 SerializationSupport& serialization, bool from_cache,
                                 const Deferral* deferred_compile,
                                 std::vector<ShaderV2::DescriptorBinding> const* descriptors_v2,
                                 std::unique_ptr<Shader::Info> owned_program_info)
    : Pipeline{instance, scheduler, desc_heap, profile, true}, compute_key{key},
      owned_program_info{std::move(owned_program_info)} {
    stages[u32(Shader::SwStage::Compute)] = &program_info;
    // Before the layouts: a v2 module's bindings are its Plan slots, so the old backend's
    // per-resource bindings must not be declared (and its constants/LDS buffer must not be
    // bound) for this pipeline.
    if (descriptors_v2 != nullptr) {
        constexpr u32 stage = u32(Shader::SwStage::Compute);
        // Compute modules do not report their flat use: the record stays bound for them.
        v2_stages |= (1u << stage) | Shader::AbiV2::FlatStageBit(stage);
        v2_descriptors[stage] = *descriptors_v2;
    }
    const auto debug_name = GetDebugString();
    CreateLayouts(vk::ShaderStageFlagBits::eCompute, "Compute", debug_name);
    // A host replacement (games/<game>.cpp) runs on the layout the captured program just made:
    // its bindings are the captured program's buffers in order and it reads the same PushData.
    if (const auto* replacement = ShaderReplace::Find(program_info.pgm_hash)) {
        // The translator appends its own buffers (the page table, the fault buffer) after the
        // program's: the replacement uses the first ones and may leave the rest unread.
        const size_t wanted = replacement->expected_buffers;
        bool contract = program_info.buffers.size() >= wanted;
        for (size_t i = 0; contract && i < wanted; ++i) {
            contract = !program_info.buffers[i].IsSpecial();
        }
        if (!contract) {
            std::printf("Replacement shader %s: cs_%016llx has %zu buffers, %zu images, %zu "
                        "samplers: not the captured contract, kept the game's program\n",
                        replacement->name,
                        static_cast<unsigned long long>(program_info.pgm_hash),
                        program_info.buffers.size(), program_info.images.size(),
                        program_info.samplers.size());
        } else {
            const bool verify = ShaderReplace::VerifyVariant(*replacement) &&
                                ShaderReplace::GuardAddress(instance) != 0;
            replacement_module =
                ShaderReplace::CreateModule(instance.GetDevice(), *replacement, verify);
            if (replacement_module) {
                shader_module = *replacement_module;
                ShaderReplace::NoteReplaced(program_info.pgm_hash);
                if (verify) {
                    ShaderReplace::NoteVerifyPipeline(program_info.pgm_hash);
                }
                static std::atomic<u64> told{0};
                if (told.exchange(program_info.pgm_hash, std::memory_order_relaxed) !=
                    program_info.pgm_hash) {
                    LOG_INFO(Render_Vulkan, "Replacement shader {} for cs_{:016x}{}",
                             replacement->name, program_info.pgm_hash,
                             verify ? " (verify)" : "");
                }
            }
        }
    }
    const u64 program_hash = program_info.pgm_hash;
    const u64 permutation = compute_key.value;
    const bool is_v2_compute = descriptors_v2 != nullptr && !replacement_module;
    const auto build = [this, shader_module, cache, from_cache, debug_name, program_hash,
                        permutation, is_v2_compute] {
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo* wave_info =
            Pipelines::ComputeWaveSize(this->instance, program_hash);
        bool auto_wave32 = false;
        if (is_v2_compute && ShaderV2::IsAutoWave32ComputeProgram(program_hash) &&
            this->instance.CanAutoComputeWave32(program_hash)) {
            wave_info = &Pipelines::Wave32;
            auto_wave32 = true;
        }
        const vk::ComputePipelineCreateInfo pipeline_ci{
            .flags = BbShaderStats::PipelineFlags(),
            .stage =
                {
                    .pNext = wave_info,
                    .stage = vk::ShaderStageFlagBits::eCompute,
                    .module = shader_module,
                    .pName = "main",
                },
            .layout = *pipeline_layout,
        };
        const vk::Device device = this->instance.GetDevice();
        DriverPcache::PipelineCreateLock cache_lock{this->instance.IsValidationEnabled()};
        pipeline = Pipelines::Check(device.createComputePipelineUnique(cache, pipeline_ci),
                                    from_cache, "compute");
        if (!from_cache) {
            // One real vkCreateComputePipelines call for a pipeline this run asked for.
            ++g_bb_compiles;
            g_bb_compiles_total.fetch_add(1, std::memory_order_relaxed);
        }
        if (is_v2_compute) {
            ShaderV2::NotePipelineSubgroupSize(auto_wave32);
        }
        SetObjectName(device, *pipeline, "Compute Pipeline {}", debug_name);
        const BbShaderStats::Stage stage{program_hash, permutation, permutation,
                                         u32(Shader::HwStage::Compute),
                                         u32(Shader::SwStage::Compute)};
        BbShaderStats::Capture(device, *pipeline, std::span{&stage, 1});
    };
    if (from_cache) {
        build();
    } else {
        BuildOrDefer(deferred_compile, build);
    }
}

ComputePipeline::~ComputePipeline() {}

} // namespace Vulkan
