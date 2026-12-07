// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: VK_EXT_graphics_pipeline_library (GPL) manager implementation.
#include "render/pipeline_gpl.h"

#include <chrono>
#include <cstring>
#include <mutex>

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <boost/container/static_vector.hpp>
#include <xxhash.h>

#include "common/assert.h"
#include "common/logging/log.h"
#include "render/driver_pcache.h"
#include "render/game_vk_state.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "vulkan/instance.h"

namespace Vulkan {

namespace {

template <typename T>
std::size_t HashPod(const T& value) noexcept {
    return static_cast<std::size_t>(XXH3_64bits(&value, sizeof(T)));
}

void MixHash(std::size_t& seed, u64 value) noexcept {
    seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

template <typename Array>
void DestroyShardMap(vk::Device device, Array& shards) {
    for (auto& shard : shards) {
        std::unique_lock lock(shard.mutex);
        for (const auto& [key, pipeline] : shard.map) {
            if (pipeline) {
                device.destroyPipeline(pipeline);
            }
        }
        shard.map.clear();
    }
}

} // namespace

std::size_t GplVertexInputKeyHash::operator()(const GplVertexInputKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, static_cast<u64>(key.topology));
    MixHash(h, key.primitive_restart_enable ? 1ULL : 0ULL);
    MixHash(h, key.vertex_input_dynamic_state ? 1ULL : 0ULL);
    MixHash(h, key.dynamic_topology ? 1ULL : 0ULL);
    return h;
}

std::size_t GplPreRasterKeyHash::operator()(const GplPreRasterKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.vs_hash);
    MixHash(h, key.gs_hash);
    MixHash(h, key.tcs_hash);
    MixHash(h, key.tes_hash);
    MixHash(h, reinterpret_cast<u64>(static_cast<VkPipelineLayout>(key.layout)));
    MixHash(h, static_cast<u64>(key.polygon_mode));
    MixHash(h, static_cast<u64>(key.provoking_vertex));
    MixHash(h, key.patch_control_points);
    MixHash(h, (key.negative_one_to_one ? 1ULL : 0ULL) |
                   (key.depth_clip_enable ? 2ULL : 0ULL) |
                   (key.depth_clamp_enable ? 4ULL : 0ULL));
    return h;
}

std::size_t GplFragmentShaderKeyHash::operator()(const GplFragmentShaderKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.fs_hash);
    MixHash(h, key.color_spec_hash);
    MixHash(h, reinterpret_cast<u64>(static_cast<VkPipelineLayout>(key.layout)));
    MixHash(h, static_cast<u64>(key.rasterization_samples));
    MixHash(h, (key.sample_shading_enable ? 1ULL : 0ULL) |
                   (key.has_spec_constants ? 2ULL : 0ULL));
    return h;
}

std::size_t GplFragmentOutputKeyHash::operator()(const GplFragmentOutputKey& key) const noexcept {
    std::size_t h = 0;
    MixHash(h, key.num_color_attachments);
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        MixHash(h, static_cast<u64>(key.color_formats[i]));
    }
    MixHash(h, static_cast<u64>(key.depth_format));
    MixHash(h, static_cast<u64>(key.stencil_format));
    MixHash(h, static_cast<u64>(key.rasterization_samples));
    MixHash(h, key.sample_shading_enable ? 1ULL : 0ULL);
    MixHash(h, key.blend_hash);
    return h;
}

std::size_t GplFullPipelineKeyHash::operator()(const GplFullPipelineKey& key) const noexcept {
    std::size_t h = GplVertexInputKeyHash{}(key.vi);
    MixHash(h, GplPreRasterKeyHash{}(key.pr));
    MixHash(h, GplFragmentShaderKeyHash{}(key.fs));
    MixHash(h, GplFragmentOutputKeyHash{}(key.fo));
    return h;
}

GplManager::GplManager(const Instance& instance_arg)
    : instance{instance_arg}, retain_lto{bb_env_off("BB_GPL_LTO") == 0} {}

GplManager::~GplManager() {
    Shutdown();
}

bool GplManager::IsEnabledByEnv() noexcept {
    static const bool enabled = bb_gpl_precompile_enabled() != 0;
    return enabled;
}

bool GplManager::IsSupported() const noexcept {
    return instance.IsGraphicsPipelineLibrarySupported();
}

u64 GplManager::HashColorSpecConstants(
    const std::array<u32, ShaderV2::GplMaxSpecConstants>& values) noexcept {
    return XXH3_64bits(values.data(), values.size() * sizeof(u32));
}

u64 GplManager::HashBlendState(const GplFragmentOutputDesc& desc,
                               u32 num_color_attachments) noexcept {
    u64 h = 0;
    const u32 count = std::min<u32>(num_color_attachments, ShaderV2::GplMaxColorAttachments);
    for (u32 i = 0; i < count; ++i) {
        const auto& b = desc.blend_attachments[i];
        const u64 packed = (static_cast<u64>(b.blendEnable) << 0) |
                           (static_cast<u64>(b.srcColorBlendFactor) << 1) |
                           (static_cast<u64>(b.dstColorBlendFactor) << 7) |
                           (static_cast<u64>(b.colorBlendOp) << 13) |
                           (static_cast<u64>(b.srcAlphaBlendFactor) << 19) |
                           (static_cast<u64>(b.dstAlphaBlendFactor) << 25) |
                           (static_cast<u64>(b.alphaBlendOp) << 31) |
                           (static_cast<u64>(static_cast<VkColorComponentFlags>(b.colorWriteMask))
                            << 37);
        h = XXH3_64bits_withSeed(&packed, sizeof(packed), h);
    }
    const u64 logic = (desc.logic_op_enable ? 1ULL : 0ULL) |
                      (static_cast<u64>(desc.logic_op) << 1);
    return XXH3_64bits_withSeed(&logic, sizeof(logic), h);
}

vk::PipelineCreateFlags GplManager::LibraryFlags() const noexcept {
    vk::PipelineCreateFlags flags = vk::PipelineCreateFlagBits::eLibraryKHR;
    if (retain_lto) {
        flags |= vk::PipelineCreateFlagBits::eRetainLinkTimeOptimizationInfoEXT;
    }
    return flags;
}

template <typename Key, typename Hash, typename Builder>
vk::Pipeline GplManager::GetOrCreateImpl(std::array<Shard<Key, Hash>, NumShards>& shards,
                                         const Key& key, const Hash& hasher,
                                         std::atomic<u64>& count_stat, std::atomic<u64>* hit_stat,
                                         std::atomic<u64>* miss_stat,
                                         std::atomic<u64>* bb_hit_stat,
                                         std::atomic<u64>* bb_miss_stat, Builder&& builder,
                                         bool* out_miss) {
    const std::size_t shard_idx = hasher(key) % NumShards;
    auto& shard = shards[shard_idx];
    {
        std::shared_lock lock(shard.mutex);
        if (const auto it = shard.map.find(key); it != shard.map.end()) {
            hits.fetch_add(1, std::memory_order_relaxed);
            BbStats::gpl_lib_hits.fetch_add(1, std::memory_order_relaxed);
            if (hit_stat != nullptr) {
                hit_stat->fetch_add(1, std::memory_order_relaxed);
            }
            if (bb_hit_stat != nullptr) {
                bb_hit_stat->fetch_add(1, std::memory_order_relaxed);
            }
            if (out_miss != nullptr) {
                *out_miss = false;
            }
            return it->second;
        }
    }

    if (out_miss != nullptr) {
        *out_miss = true;
    }
    misses.fetch_add(1, std::memory_order_relaxed);
    BbStats::gpl_lib_misses.fetch_add(1, std::memory_order_relaxed);
    if (miss_stat != nullptr) {
        miss_stat->fetch_add(1, std::memory_order_relaxed);
    }
    if (bb_miss_stat != nullptr) {
        bb_miss_stat->fetch_add(1, std::memory_order_relaxed);
    }
    vk::Pipeline created = builder();
    ASSERT_MSG(created, "GplManager: failed to build GPL library");

    std::unique_lock lock(shard.mutex);
    const auto [it, inserted] = shard.map.emplace(key, created);
    if (!inserted) {
        instance.GetDevice().destroyPipeline(created);
        return it->second;
    }
    count_stat.fetch_add(1, std::memory_order_relaxed);
    return created;
}

vk::Pipeline GplManager::GetOrCreateVertexInput(const GplVertexInputKey& key,
                                                vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(vi_shards, key, GplVertexInputKeyHash{}, vi_count, nullptr, nullptr,
                           nullptr, nullptr, [&] { return BuildVertexInput(key, cache); },
                           out_miss);
}

vk::Pipeline GplManager::GetOrCreatePreRaster(const GplPreRasterKey& key,
                                              const GplPreRasterDesc& desc,
                                              vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(pre_raster_shards, key, GplPreRasterKeyHash{}, pre_raster_count,
                           &pre_raster_hits, &pre_raster_misses, &BbStats::gpl_pre_raster_hits,
                           &BbStats::gpl_pre_raster_misses,
                           [&] { return BuildPreRaster(key, desc, cache); }, out_miss);
}

vk::Pipeline GplManager::GetOrCreateFragmentShader(const GplFragmentShaderKey& key,
                                                   const GplFragmentShaderDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(fs_shards, key, GplFragmentShaderKeyHash{}, fs_count, &fs_hits,
                           &fs_misses, &BbStats::gpl_fs_hits, &BbStats::gpl_fs_misses,
                           [&] { return BuildFragmentShader(key, desc, cache); }, out_miss);
}

vk::Pipeline GplManager::GetOrCreateFragmentOutput(const GplFragmentOutputKey& key,
                                                   const GplFragmentOutputDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    return GetOrCreateImpl(fo_shards, key, GplFragmentOutputKeyHash{}, fo_count, nullptr, nullptr,
                           nullptr, nullptr, [&] { return BuildFragmentOutput(key, desc, cache); },
                           out_miss);
}

vk::Pipeline GplManager::BuildVertexInput(const GplVertexInputKey& key,
                                          vk::PipelineCache cache) const {
    const vk::Device device = instance.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eVertexInputInterface;

    vk::PipelineInputAssemblyStateCreateInfo ia_state{};
    ia_state.topology = key.topology;
    ia_state.primitiveRestartEnable = key.primitive_restart_enable;

    const vk::PipelineVertexInputStateCreateInfo empty_vi{};
    const bool dyn_vi = key.vertex_input_dynamic_state && instance.IsVertexInputDynamicState();
    boost::container::static_vector<vk::DynamicState, 4> dyn_states;
    dyn_states.push_back(vk::DynamicState::ePrimitiveRestartEnable);
    if (key.dynamic_topology) {
        dyn_states.push_back(vk::DynamicState::ePrimitiveTopology);
    }
    if (dyn_vi) {
        dyn_states.push_back(vk::DynamicState::eVertexInputEXT);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = u32(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.pVertexInputState = dyn_vi ? nullptr : &empty_vi;
    gp_info.pInputAssemblyState = &ia_state;
    gp_info.pDynamicState = &dyn_info;

    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create VertexInput GPL library: {}",
               vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildPreRaster(const GplPreRasterKey& key, const GplPreRasterDesc& desc,
                                        vk::PipelineCache cache) const {
    const vk::Device device = instance.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;

    boost::container::static_vector<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo, 4>
        subgroup_infos;
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, 4> stages;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, vk::ShaderModule module,
                               const std::optional<u32>& subgroup_size) {
        if (!module) {
            return;
        }
        const void* pnext = nullptr;
        if (subgroup_size.has_value()) {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.requiredSubgroupSize = *subgroup_size;
            subgroup_infos.push_back(sg);
            pnext = &subgroup_infos.back();
        }
        vk::PipelineShaderStageCreateInfo st{};
        st.pNext = pnext;
        st.stage = stage;
        st.module = module;
        st.pName = "main";
        stages.push_back(st);
    };
    add_stage(vk::ShaderStageFlagBits::eVertex, desc.vs_module, desc.vs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationControl, desc.tcs_module,
              desc.tcs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, desc.tes_module,
              desc.tes_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eGeometry, desc.gs_module, desc.gs_subgroup_size);

    vk::PipelineViewportDepthClipControlCreateInfoEXT clip_ctrl{};
    clip_ctrl.negativeOneToOne = key.negative_one_to_one;
    vk::PipelineViewportStateCreateInfo vp_state{};
    if (instance.IsDepthClipControlSupported()) {
        vp_state.pNext = &clip_ctrl;
    }

    vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_info{};
    provoking_info.provokingVertexMode = key.provoking_vertex;
    vk::PipelineRasterizationDepthClipStateCreateInfoEXT depth_clip_info{};
    depth_clip_info.depthClipEnable = key.depth_clip_enable;
    void* raster_pnext = nullptr;
    if (instance.IsProvokingVertexSupported()) {
        provoking_info.pNext = raster_pnext;
        raster_pnext = &provoking_info;
    }
    if (instance.IsDepthClipEnableSupported() &&
        (!GameVkDirect::StaticsExtEnabled() || !instance.IsDynamicDepthClipEnableSupported())) {
        depth_clip_info.pNext = raster_pnext;
        raster_pnext = &depth_clip_info;
    }

    vk::PipelineRasterizationStateCreateInfo rs_state{};
    rs_state.pNext = raster_pnext;
    rs_state.depthClampEnable = key.depth_clamp_enable;
    rs_state.polygonMode = key.polygon_mode;
    rs_state.lineWidth = 1.0f;

    const bool has_tess = desc.tcs_module || desc.tes_module;
    vk::PipelineTessellationStateCreateInfo tess_state{};
    tess_state.patchControlPoints = key.patch_control_points > 0 ? key.patch_control_points : 3u;

    boost::container::static_vector<vk::DynamicState, 16> dyn_states = {
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
        vk::DynamicState::eCullMode,
        vk::DynamicState::eFrontFace,
        vk::DynamicState::eDepthBiasEnable,
        vk::DynamicState::eDepthBias,
        vk::DynamicState::eRasterizerDiscardEnable,
        vk::DynamicState::eLineWidth,
    };
    if (GameVkDirect::StaticsExtEnabled()) {
        if (instance.IsDynamicDepthClipEnableSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClipEnableEXT);
        }
        if (instance.IsDynamicDepthClipNegativeOneToOneSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClipNegativeOneToOneEXT);
        }
        if (instance.IsDynamicDepthClampEnableSupported()) {
            dyn_states.push_back(vk::DynamicState::eDepthClampEnableEXT);
        }
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = u32(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.stageCount = u32(stages.size());
    gp_info.pStages = stages.data();
    gp_info.pTessellationState = has_tess ? &tess_state : nullptr;
    gp_info.pViewportState = &vp_state;
    gp_info.pRasterizationState = &rs_state;
    gp_info.pDynamicState = &dyn_info;
    gp_info.layout = key.layout;

    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create PreRaster GPL library: {}",
               vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildFragmentShader(const GplFragmentShaderKey& key,
                                             const GplFragmentShaderDesc& desc,
                                             vk::PipelineCache cache) const {
    const vk::Device device = instance.GetDevice();
    vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{};
    gpl_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader;

    std::array<vk::SpecializationMapEntry, ShaderV2::GplMaxSpecConstants> spec_entries{};
    vk::SpecializationInfo spec_info{};
    if (key.has_spec_constants) {
        for (u32 id = 0; id < ShaderV2::GplMaxSpecConstants; ++id) {
            spec_entries[id] =
                vk::SpecializationMapEntry{id, id * u32(sizeof(u32)), u32(sizeof(u32))};
        }
        spec_info.mapEntryCount = u32(spec_entries.size());
        spec_info.pMapEntries = spec_entries.data();
        spec_info.dataSize = ShaderV2::GplMaxSpecConstants * sizeof(u32);
        spec_info.pData = desc.spec_values.data();
    }

    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_info{};
    const void* stage_pnext = nullptr;
    if (desc.fs_subgroup_size.has_value()) {
        subgroup_info.requiredSubgroupSize = *desc.fs_subgroup_size;
        stage_pnext = &subgroup_info;
    }

    vk::PipelineShaderStageCreateInfo stage_info{};
    stage_info.pNext = stage_pnext;
    stage_info.stage = vk::ShaderStageFlagBits::eFragment;
    stage_info.module = desc.fs_module;
    stage_info.pName = "main";
    stage_info.pSpecializationInfo = key.has_spec_constants ? &spec_info : nullptr;

    vk::PipelineMultisampleStateCreateInfo ms_state{};
    ms_state.rasterizationSamples = key.rasterization_samples;
    ms_state.sampleShadingEnable = key.sample_shading_enable;
    const vk::PipelineDepthStencilStateCreateInfo ds_state{};

    boost::container::static_vector<vk::DynamicState, 12> dyn_states = {
        vk::DynamicState::eDepthTestEnable,
        vk::DynamicState::eDepthWriteEnable,
        vk::DynamicState::eDepthCompareOp,
        vk::DynamicState::eStencilTestEnable,
        vk::DynamicState::eStencilReference,
        vk::DynamicState::eStencilWriteMask,
        vk::DynamicState::eStencilCompareMask,
        vk::DynamicState::eStencilOp,
    };
    if (instance.IsDepthBoundsSupported()) {
        dyn_states.push_back(vk::DynamicState::eDepthBounds);
        dyn_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = u32(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.stageCount = 1;
    gp_info.pStages = &stage_info;
    gp_info.pMultisampleState = &ms_state;
    gp_info.pDepthStencilState = &ds_state;
    gp_info.pDynamicState = &dyn_info;
    gp_info.layout = key.layout;

    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create FragmentShader GPL library: {}",
               vk::to_string(res));
    return pipe;
}

vk::Pipeline GplManager::BuildFragmentOutput(const GplFragmentOutputKey& key,
                                             const GplFragmentOutputDesc& desc,
                                             vk::PipelineCache cache) const {
    const vk::Device device = instance.GetDevice();
    vk::AttachmentSampleCountInfoAMD sample_counts{
        .colorAttachmentCount = key.num_color_attachments,
        .pColorAttachmentSamples = desc.color_samples.data(),
        .depthStencilAttachmentSamples = desc.depth_samples,
    };
    const vk::PipelineRenderingCreateInfo rendering_info{
        .pNext = desc.mixed_depth_samples ? &sample_counts : nullptr,
        .colorAttachmentCount = key.num_color_attachments,
        .pColorAttachmentFormats = key.color_formats.data(),
        .depthAttachmentFormat = key.depth_format,
        .stencilAttachmentFormat = key.stencil_format,
    };
    const vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{
        .pNext = &rendering_info,
        .flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentOutputInterface,
    };

    vk::PipelineMultisampleStateCreateInfo ms_state{};
    ms_state.rasterizationSamples = key.rasterization_samples;
    ms_state.sampleShadingEnable = key.sample_shading_enable;
    vk::PipelineColorBlendStateCreateInfo cb_state{};
    cb_state.logicOpEnable = desc.logic_op_enable;
    cb_state.logicOp = desc.logic_op;
    cb_state.attachmentCount = key.num_color_attachments;
    cb_state.pAttachments = desc.blend_attachments.data();
    cb_state.blendConstants = std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f};

    boost::container::static_vector<vk::DynamicState, 4> dyn_states = {
        vk::DynamicState::eBlendConstants,
    };
    if (instance.IsDynamicColorWriteMaskSupported()) {
        dyn_states.push_back(vk::DynamicState::eColorWriteMaskEXT);
    }
    vk::PipelineDynamicStateCreateInfo dyn_info{};
    dyn_info.dynamicStateCount = u32(dyn_states.size());
    dyn_info.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &gpl_info;
    gp_info.flags = LibraryFlags();
    gp_info.pMultisampleState = &ms_state;
    gp_info.pColorBlendState = &cb_state;
    gp_info.pDynamicState = &dyn_info;

    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create FragmentOutput GPL library: {}",
               vk::to_string(res));
    return pipe;
}

vk::UniquePipeline GplManager::LinkFast(vk::Pipeline vi, vk::Pipeline pre_raster,
                                        vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                        vk::PipelineLayout layout, vk::PipelineCache cache) {
    return LinkInternal(vi, pre_raster, frag_shader, frag_out, layout, cache, false);
}

vk::UniquePipeline GplManager::LinkOptimized(vk::Pipeline vi, vk::Pipeline pre_raster,
                                             vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                             vk::PipelineLayout layout, vk::PipelineCache cache) {
    return LinkInternal(vi, pre_raster, frag_shader, frag_out, layout, cache, true);
}

vk::UniquePipeline GplManager::LinkInternal(vk::Pipeline vi, vk::Pipeline pre_raster,
                                            vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                            vk::PipelineLayout layout, vk::PipelineCache cache,
                                            bool optimized) {
    const std::array<vk::Pipeline, 4> libs{vi, pre_raster, frag_shader, frag_out};
    const vk::PipelineLibraryCreateInfoKHR lib_info{
        .libraryCount = static_cast<u32>(libs.size()),
        .pLibraries = libs.data(),
    };
    const vk::GraphicsPipelineCreateInfo link_ci{
        .pNext = &lib_info,
        .flags = optimized ? vk::PipelineCreateFlagBits::eLinkTimeOptimizationEXT
                           : vk::PipelineCreateFlags{},
        .layout = layout,
    };

    const auto start = std::chrono::steady_clock::now();
    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    auto [res, pipe] = instance.GetDevice().createGraphicsPipelineUnique(cache, link_ci);
    const auto elapsed_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());

    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to link GPL pipeline ({}): {}",
               optimized ? "LTO" : "FAST_LINK", vk::to_string(res));

    if (optimized) {
        optimized_links.fetch_add(1, std::memory_order_relaxed);
        optimized_link_total_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
        BbStats::gpl_optimized_links.fetch_add(1, std::memory_order_relaxed);
        BbStats::gpl_optimized_link_total_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    } else {
        fast_links.fetch_add(1, std::memory_order_relaxed);
        fast_link_total_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
        BbStats::gpl_fast_links.fetch_add(1, std::memory_order_relaxed);
        BbStats::gpl_fast_link_total_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    }
    return std::move(pipe);
}

std::shared_ptr<vk::UniquePipeline> GplManager::FindOptimized(const GplFullPipelineKey& key) const {
    const std::size_t shard_idx = GplFullPipelineKeyHash{}(key) % NumShards;
    const auto& shard = opt_shards[shard_idx];
    std::shared_lock lock(shard.mutex);
    if (const auto it = shard.map.find(key); it != shard.map.end()) {
        optimized_hits.fetch_add(1, std::memory_order_relaxed);
        BbStats::gpl_optimized_hits.fetch_add(1, std::memory_order_relaxed);
        return it->second;
    }
    return {};
}

void GplManager::StoreOptimized(const GplFullPipelineKey& key,
                                std::shared_ptr<vk::UniquePipeline> pipe) {
    if (!pipe || !*pipe) {
        return;
    }
    const std::size_t shard_idx = GplFullPipelineKeyHash{}(key) % NumShards;
    auto& shard = opt_shards[shard_idx];
    std::unique_lock lock(shard.mutex);
    shard.map.try_emplace(key, std::move(pipe));
}

void GplManager::EnqueueLtoTask(std::function<void()> task) {
    std::scoped_lock lock{lto_mutex};
    if (lto_stopping) {
        return;
    }
    if (lto_workers.empty()) {
        const u32 num_workers = 2;
        lto_workers.reserve(num_workers);
        for (u32 i = 0; i < num_workers; ++i) {
            lto_workers.emplace_back([this] {
#ifndef _WIN32
                setpriority(PRIO_PROCESS, 0, 10);
#endif
                for (;;) {
                    std::function<void()> next;
                    {
                        std::unique_lock lk{lto_mutex};
                        lto_cv.wait(lk, [&] { return lto_stopping || !lto_queue.empty(); });
                        if (lto_stopping && lto_queue.empty()) {
                            return;
                        }
                        next = std::move(lto_queue.front());
                        lto_queue.pop_front();
                    }
                    if (next) {
                        next();
                    }
                }
            });
        }
    }
    lto_queue.push_back(std::move(task));
    lto_cv.notify_one();
}

void GplManager::RetirePipeline(vk::UniquePipeline pipe, u64 retire_frame) {
    if (!pipe) {
        return;
    }
    std::scoped_lock lock{retired_mutex};
    retired_pipelines.emplace_back(retire_frame, std::move(pipe));
}

void GplManager::DrainRetired(u64 current_frame) {
    std::vector<vk::UniquePipeline> to_destroy;
    {
        std::scoped_lock lock{retired_mutex};
        if (retired_pipelines.empty()) {
            return;
        }
        size_t keep = 0;
        for (size_t i = 0; i < retired_pipelines.size(); ++i) {
            if (retired_pipelines[i].first <= current_frame) {
                to_destroy.push_back(std::move(retired_pipelines[i].second));
            } else {
                if (keep != i) {
                    retired_pipelines[keep] = std::move(retired_pipelines[i]);
                }
                ++keep;
            }
        }
        retired_pipelines.resize(keep);
    }
    to_destroy.clear();
}

void GplManager::Shutdown() {
    {
        std::scoped_lock lock{lto_mutex};
        lto_stopping = true;
    }
    lto_cv.notify_all();
    for (auto& w : lto_workers) {
        if (w.joinable()) {
            w.join();
        }
    }
    lto_workers.clear();
    {
        std::scoped_lock lock{retired_mutex};
        retired_pipelines.clear();
    }
    for (auto& shard : opt_shards) {
        std::unique_lock lock(shard.mutex);
        shard.map.clear();
    }
    const vk::Device device = instance.GetDevice();
    if (!device) {
        return;
    }
    DestroyShardMap(device, vi_shards);
    DestroyShardMap(device, pre_raster_shards);
    DestroyShardMap(device, fs_shards);
    DestroyShardMap(device, fo_shards);
}

GplStats GplManager::GetStats() const noexcept {
    return {
        .vertex_input_count = vi_count.load(std::memory_order_relaxed),
        .pre_raster_count = pre_raster_count.load(std::memory_order_relaxed),
        .fragment_shader_count = fs_count.load(std::memory_order_relaxed),
        .fragment_output_count = fo_count.load(std::memory_order_relaxed),
        .hits = hits.load(std::memory_order_relaxed),
        .misses = misses.load(std::memory_order_relaxed),
        .pre_raster_hits = pre_raster_hits.load(std::memory_order_relaxed),
        .pre_raster_misses = pre_raster_misses.load(std::memory_order_relaxed),
        .fs_hits = fs_hits.load(std::memory_order_relaxed),
        .fs_misses = fs_misses.load(std::memory_order_relaxed),
        .fast_links = fast_links.load(std::memory_order_relaxed),
        .optimized_links = optimized_links.load(std::memory_order_relaxed),
        .optimized_hits = optimized_hits.load(std::memory_order_relaxed),
        .fast_link_total_ns = fast_link_total_ns.load(std::memory_order_relaxed),
        .optimized_link_total_ns = optimized_link_total_ns.load(std::memory_order_relaxed),
    };
}

} // namespace Vulkan
