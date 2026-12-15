// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `GplManager` (`VK_EXT_graphics_pipeline_library`) over
// `BineGpuRenderApi`.

#include "render/pipeline_gpl.h"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <fmt/format.h>

#include "common/assert.h"
#include "render/driver_pcache.h"
#include "render/game_vk_state.h"
#include "render/render_abi_loader.h"
#include "render/stage_info_serdes.h"
#include "shader/abi_v2/spec_constants.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "vulkan/instance.h"

namespace Vulkan {

namespace {

std::atomic<bool> g_eds3_device_supported{true};

void MixHash(std::size_t& seed, u64 value) noexcept {
    seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

void LockPipelineCacheTrampoline(void* /*user_data*/, int32_t exclusive) noexcept {
    try {
        if (exclusive != 0) {
            DriverPcache::CacheMutex().lock();
        } else {
            DriverPcache::CacheMutex().lock_shared();
        }
    } catch (...) {
    }
}

void UnlockPipelineCacheTrampoline(void* /*user_data*/, int32_t exclusive) noexcept {
    try {
        if (exclusive != 0) {
            DriverPcache::CacheMutex().unlock();
        } else {
            DriverPcache::CacheMutex().unlock_shared();
        }
    } catch (...) {
    }
}

void OnGplStatTrampoline(void* /*user_data*/, uint32_t stat_kind, uint64_t delta) noexcept {
    switch (static_cast<BineGpuGplStatKind>(stat_kind)) {
    case BINE_GPU_GPL_STAT_LIB_HIT:
        BbStats::gpl_lib_hits.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_LIB_MISS:
        BbStats::gpl_lib_misses.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_PRE_RASTER_HIT:
        BbStats::gpl_pre_raster_hits.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_PRE_RASTER_MISS:
        BbStats::gpl_pre_raster_misses.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_FS_HIT:
        BbStats::gpl_fs_hits.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_FS_MISS:
        BbStats::gpl_fs_misses.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_FAST_LINK:
        BbStats::gpl_fast_links.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_FAST_LINK_NS:
        BbStats::gpl_fast_link_total_ns.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_OPT_LINK:
        BbStats::gpl_optimized_links.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_OPT_LINK_NS:
        BbStats::gpl_optimized_link_total_ns.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_GPL_STAT_OPT_HIT:
        BbStats::gpl_optimized_hits.fetch_add(delta, std::memory_order_relaxed);
        break;
    }
}

struct LtoTaskClosure {
    std::function<void()> fn;
};

void RunLtoTaskTrampoline(void* user_data) noexcept {
    try {
        auto* ctx = static_cast<LtoTaskClosure*>(user_data);
        if (ctx != nullptr && ctx->fn) {
            ctx->fn();
        }
    } catch (...) {
    }
}

void DestroyLtoTaskTrampoline(void* user_data) noexcept {
    delete static_cast<LtoTaskClosure*>(user_data);
}

BineGpuGplVertexInputKey ToAbiViKey(const GplVertexInputKey& k) noexcept {
    BineGpuGplVertexInputKey out{};
    bine_gpu_gpl_vertex_input_key_init(&out);
    out.topology = static_cast<uint32_t>(k.topology);
    out.primitive_restart_enable = k.primitive_restart_enable ? 1u : 0u;
    out.vertex_input_dynamic_state = k.vertex_input_dynamic_state ? 1u : 0u;
    out.dynamic_topology = k.dynamic_topology ? 1u : 0u;
    return out;
}

BineGpuGplPreRasterKey ToAbiPrKey(const GplPreRasterKey& k) noexcept {
    BineGpuGplPreRasterKey out{};
    bine_gpu_gpl_pre_raster_key_init(&out);
    out.vs_hash = k.vs_hash;
    out.gs_hash = k.gs_hash;
    out.tcs_hash = k.tcs_hash;
    out.tes_hash = k.tes_hash;
    out.layout = reinterpret_cast<BineGpuVkPipelineLayout>(static_cast<VkPipelineLayout>(k.layout));
    out.polygon_mode = static_cast<uint32_t>(k.polygon_mode);
    out.provoking_vertex = static_cast<uint32_t>(k.provoking_vertex);
    out.patch_control_points = k.patch_control_points;
    out.negative_one_to_one = k.negative_one_to_one ? 1u : 0u;
    out.depth_clip_enable = k.depth_clip_enable ? 1u : 0u;
    out.depth_clamp_enable = k.depth_clamp_enable ? 1u : 0u;
    return out;
}

GplFragmentShaderKey NormalizeFsKey(const GplFragmentShaderKey& k) noexcept {
    GplFragmentShaderKey out = k;
    // Callers already set has_spec_constants=false for dynamic-spec Ready FS libraries and
    // has_spec_constants=true for static-spec non-Ready GPL FS libraries (BB_GPL_NON_READY=1).
    // Preserving out.has_spec_constants here ensures non-Ready FS modules (e.g. display copy
    // passes with CB_COMP_SWAP=BGRA) keep their SpecId 0..55 specialization constants.
    if (!out.has_spec_constants) {
        out.color_spec_hash = 0;
    }
    return out;
}

GplFullPipelineKey NormalizeFullKey(const GplFullPipelineKey& k) noexcept {
    GplFullPipelineKey out = k;
    out.fs = NormalizeFsKey(out.fs);
    return out;
}

BineGpuGplFragmentShaderKey ToAbiFsKey(const GplFragmentShaderKey& k_in) noexcept {
    const GplFragmentShaderKey k = NormalizeFsKey(k_in);
    BineGpuGplFragmentShaderKey out{};
    bine_gpu_gpl_fragment_shader_key_init(&out);
    out.fs_hash = k.fs_hash;
    out.color_spec_hash = k.color_spec_hash;
    out.layout = reinterpret_cast<BineGpuVkPipelineLayout>(static_cast<VkPipelineLayout>(k.layout));
    out.rasterization_samples = static_cast<uint32_t>(k.rasterization_samples);
    out.sample_shading_enable = k.sample_shading_enable ? 1u : 0u;
    out.has_spec_constants = k.has_spec_constants ? 1u : 0u;
    return out;
}

BineGpuGplFragmentOutputKey ToAbiFoKey(const GplFragmentOutputKey& k) noexcept {
    BineGpuGplFragmentOutputKey out{};
    bine_gpu_gpl_fragment_output_key_init(&out);
    out.num_color_attachments = k.num_color_attachments;
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        out.color_formats[i] = static_cast<uint32_t>(k.color_formats[i]);
    }
    out.depth_format = static_cast<uint32_t>(k.depth_format);
    out.stencil_format = static_cast<uint32_t>(k.stencil_format);
    out.rasterization_samples = static_cast<uint32_t>(k.rasterization_samples);
    out.sample_shading_enable = k.sample_shading_enable ? 1u : 0u;
    out.blend_hash = k.blend_hash;
    return out;
}

BineGpuGplFragmentOutputDesc ToAbiFoDesc(const GplFragmentOutputDesc& d) noexcept {
    BineGpuGplFragmentOutputDesc out{};
    bine_gpu_gpl_fragment_output_desc_init(&out);
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        const auto& b = d.blend_attachments[i];
        out.blend_attachments[i] = BineGpuGplBlendAttachment{
            .blend_enable = b.blendEnable ? 1u : 0u,
            .src_color_blend_factor = static_cast<uint32_t>(b.srcColorBlendFactor),
            .dst_color_blend_factor = static_cast<uint32_t>(b.dstColorBlendFactor),
            .color_blend_op = static_cast<uint32_t>(b.colorBlendOp),
            .src_alpha_blend_factor = static_cast<uint32_t>(b.srcAlphaBlendFactor),
            .dst_alpha_blend_factor = static_cast<uint32_t>(b.dstAlphaBlendFactor),
            .alpha_blend_op = static_cast<uint32_t>(b.alphaBlendOp),
            .color_write_mask = static_cast<uint32_t>(b.colorWriteMask),
        };
        out.color_samples[i] = static_cast<uint32_t>(d.color_samples[i]);
    }
    out.depth_samples = static_cast<uint32_t>(d.depth_samples);
    out.logic_op = static_cast<uint32_t>(d.logic_op);
    out.logic_op_enable = d.logic_op_enable ? 1u : 0u;
    out.mixed_depth_samples = d.mixed_depth_samples ? 1u : 0u;
    return out;
}

BineGpuGplFullPipelineKey ToAbiFullKey(const GplFullPipelineKey& k) noexcept {
    BineGpuGplFullPipelineKey out{};
    bine_gpu_gpl_full_pipeline_key_init(&out);
    out.vi = ToAbiViKey(k.vi);
    out.pr = ToAbiPrKey(k.pr);
    out.fs = ToAbiFsKey(k.fs);
    out.fo = ToAbiFoKey(k.fo);
    return out;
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

std::size_t GplFragmentShaderKeyHash::operator()(const GplFragmentShaderKey& key_in) const noexcept {
    const GplFragmentShaderKey key = NormalizeFsKey(key_in);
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
    : instance_{instance_arg}, retain_lto_{bb_env_on("BB_GPL_LTO") != 0} {
    g_eds3_device_supported.store(instance_arg.IsGplEds3Supported(), std::memory_order_relaxed);
    BineGpuGplConfig cfg{};
    bine_gpu_gpl_config_init(&cfg);
    cfg.retain_lto = retain_lto_ ? 1u : 0u;
    cfg.statics_ext_enabled =
        (GameVkDirect::DynamicDepthClipClampEnabled() ? BINE_GPU_GPL_CONFIG_STATICS_EXT : 0u) |
        (BbToggle::GplFsDynamicSpec() ? BINE_GPU_GPL_CONFIG_FS_DYNAMIC_SPEC : 0u);
    bine_gpu_gpl_config_set_eds3_pre_raster(&cfg, IsEds3PreRasterEnabled() ? 1 : 0);
    cfg.lock_pipeline_cache_fn = &LockPipelineCacheTrampoline;
    cfg.unlock_pipeline_cache_fn = &UnlockPipelineCacheTrampoline;
    cfg.on_stat_fn = &OnGplStatTrampoline;
    cfg.user_data = nullptr;

    handle_ = RenderAbi::RequireRenderApi()->gpl_manager_create(instance_.AbiHandle(), &cfg);
}

GplManager::~GplManager() {
    Shutdown();
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->gpl_manager_destroy(handle_);
        handle_ = nullptr;
    }
}

bool GplManager::IsEnabledByEnv() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_gpl_precompile_enabled() != 0;
    });
}

bool GplManager::IsEds3PreRasterEnabled() const noexcept {
    return Toggles::GplEds3Enabled() && instance_.IsGplEds3Supported();
}

bool GplManager::IsEds3PreRasterActive() noexcept {
    return Toggles::GplEds3Enabled() && g_eds3_device_supported.load(std::memory_order_relaxed);
}

void GplManager::SetEds3DeviceSupportedForTest(bool supported) noexcept {
    g_eds3_device_supported.store(supported, std::memory_order_relaxed);
}

bool GplManager::IsSupported() const noexcept {
    return handle_ != nullptr &&
           RenderAbi::RequireRenderApi()->gpl_manager_is_supported(handle_) != 0;
}

u64 GplManager::HashColorSpecConstants(
    const std::array<u32, ShaderV2::GplMaxSpecConstants>& values) noexcept {
    return RenderAbi::RequireRenderApi()->gpl_hash_color_spec_constants(
        values.data(), static_cast<uint32_t>(values.size()));
}

u64 GplManager::HashBlendState(const GplFragmentOutputDesc& desc,
                               u32 num_color_attachments) noexcept {
    const BineGpuGplFragmentOutputDesc abi_desc = ToAbiFoDesc(desc);
    return RenderAbi::RequireRenderApi()->gpl_hash_blend_state(&abi_desc, num_color_attachments);
}

vk::Pipeline GplManager::GetOrCreateVertexInput(const GplVertexInputKey& key,
                                                vk::PipelineCache cache, bool* out_miss) {
    const BineGpuGplVertexInputKey abi_key = ToAbiViKey(key);
    int32_t miss = 0;
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_get_or_create_vertex_input(
        handle_, &abi_key,
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        out_miss != nullptr ? &miss : nullptr);
    if (out_miss != nullptr) {
        *out_miss = (miss != 0);
    }
    return vk::Pipeline{reinterpret_cast<VkPipeline>(raw)};
}

vk::Pipeline GplManager::GetOrCreatePreRaster(const GplPreRasterKey& key,
                                              const GplPreRasterDesc& desc, vk::PipelineCache cache,
                                              bool* out_miss) {
    GplPreRasterKey eff_key = key;
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(eff_key);
    }
    const BineGpuGplPreRasterKey abi_key = ToAbiPrKey(eff_key);
    BineGpuGplPreRasterDesc abi_desc{};
    bine_gpu_gpl_pre_raster_desc_init(&abi_desc);
    abi_desc.vs_module =
        reinterpret_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(desc.vs_module));
    abi_desc.gs_module =
        reinterpret_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(desc.gs_module));
    abi_desc.tcs_module =
        reinterpret_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(desc.tcs_module));
    abi_desc.tes_module =
        reinterpret_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(desc.tes_module));
    abi_desc.vs_subgroup_size = desc.vs_subgroup_size.value_or(0u);
    abi_desc.gs_subgroup_size = desc.gs_subgroup_size.value_or(0u);
    abi_desc.tcs_subgroup_size = desc.tcs_subgroup_size.value_or(0u);
    abi_desc.tes_subgroup_size = desc.tes_subgroup_size.value_or(0u);

    int32_t miss = 0;
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_get_or_create_pre_raster(
        handle_, &abi_key, &abi_desc,
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        out_miss != nullptr ? &miss : nullptr);
    if (out_miss != nullptr) {
        *out_miss = (miss != 0);
    }
    if (raw != nullptr && !HasPreRaster(eff_key)) {
        const std::size_t idx = GplPreRasterKeyHash{}(eff_key) & (NumShards - 1);
        auto& shard = pr_known_shards_[idx];
        std::unique_lock lock(shard.mutex);
        shard.map.try_emplace(eff_key, u8{1});
    }
    return vk::Pipeline{reinterpret_cast<VkPipeline>(raw)};
}

vk::Pipeline GplManager::GetOrCreateFragmentShader(const GplFragmentShaderKey& key,
                                                   const GplFragmentShaderDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    const BineGpuGplFragmentShaderKey abi_key = ToAbiFsKey(key);
    BineGpuGplFragmentShaderDesc abi_desc{};
    bine_gpu_gpl_fragment_shader_desc_init(&abi_desc);
    abi_desc.fs_module =
        reinterpret_cast<BineGpuVkShaderModule>(static_cast<VkShaderModule>(desc.fs_module));
    abi_desc.fs_subgroup_size = desc.fs_subgroup_size.value_or(0u);
    if (abi_key.has_spec_constants != 0u) {
        for (u32 i = 0; i < ShaderV2::GplMaxSpecConstants; ++i) {
            abi_desc.spec_values[i] = desc.spec_values[i];
        }
    }

    int32_t miss = 0;
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_get_or_create_fragment_shader(
        handle_, &abi_key, &abi_desc,
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        out_miss != nullptr ? &miss : nullptr);
    if (out_miss != nullptr) {
        *out_miss = (miss != 0);
    }
    if (raw != nullptr && !HasFragmentShader(key)) {
        const std::size_t idx = GplFragmentShaderKeyHash{}(key) & (NumShards - 1);
        auto& shard = fs_known_shards_[idx];
        std::unique_lock lock(shard.mutex);
        shard.map.try_emplace(key, u8{1});
    }
    return vk::Pipeline{reinterpret_cast<VkPipeline>(raw)};
}

bool GplManager::WarmPreRasterAndDestroy(const GplPreRasterKey& key_in,
                                         const GplPreRasterDesc& desc, vk::PipelineCache cache) {
    const vk::Device device = instance_.GetDevice();
    if (!device || !IsSupported() || !key_in.layout) {
        return false;
    }
    const bool eds3 = IsEds3PreRasterEnabled();
    const bool statics_ext = GameVkDirect::DynamicDepthClipClampEnabled();
    GplPreRasterKey key = key_in;
    if (eds3) {
        NormalizePreRasterKeyEds3(key);
    }

    const vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{
        .flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders,
    };

    std::array<vk::PipelineShaderStageCreateInfo, 4> stages{};
    std::array<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo, 4> sg_infos{};
    u32 stage_count = 0;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage_bit, vk::ShaderModule mod,
                               const std::optional<u32>& sg_size) {
        if (!mod) {
            return;
        }
        const void* pnext = nullptr;
        if (sg_size.has_value() && *sg_size != 0u) {
            sg_infos[stage_count].requiredSubgroupSize = *sg_size;
            pnext = &sg_infos[stage_count];
        }
        stages[stage_count++] = vk::PipelineShaderStageCreateInfo{
            .pNext = pnext,
            .stage = stage_bit,
            .module = mod,
            .pName = "main",
        };
    };
    add_stage(vk::ShaderStageFlagBits::eVertex, desc.vs_module, desc.vs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationControl, desc.tcs_module,
              desc.tcs_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, desc.tes_module,
              desc.tes_subgroup_size);
    add_stage(vk::ShaderStageFlagBits::eGeometry, desc.gs_module, desc.gs_subgroup_size);

    vk::PipelineViewportDepthClipControlCreateInfoEXT clip_ctrl{};
    clip_ctrl.negativeOneToOne = !eds3 && key.negative_one_to_one;
    vk::PipelineViewportStateCreateInfo vp_state{};
    if (!eds3 && instance_.IsDepthClipControlSupported() &&
        !(statics_ext && instance_.IsDynamicDepthClipNegativeOneToOneSupported())) {
        vp_state.pNext = &clip_ctrl;
    }

    vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_info{};
    provoking_info.provokingVertexMode = key.provoking_vertex;
    vk::PipelineRasterizationDepthClipStateCreateInfoEXT depth_clip_info{};
    depth_clip_info.depthClipEnable = key.depth_clip_enable;
    void* raster_pnext = nullptr;
    if (!eds3 && instance_.IsProvokingVertexSupported()) {
        provoking_info.pNext = raster_pnext;
        raster_pnext = &provoking_info;
    }
    if (!eds3 && instance_.IsDepthClipEnableSupported() &&
        (!statics_ext || !instance_.IsDynamicDepthClipEnableSupported())) {
        depth_clip_info.pNext = raster_pnext;
        raster_pnext = &depth_clip_info;
    }

    vk::PipelineRasterizationStateCreateInfo rs_state{};
    rs_state.pNext = raster_pnext;
    rs_state.depthClampEnable = !eds3 && key.depth_clamp_enable;
    rs_state.polygonMode = eds3 ? vk::PolygonMode::eFill : key.polygon_mode;
    rs_state.lineWidth = 1.0f;

    const bool has_tess = static_cast<bool>(desc.tcs_module) || static_cast<bool>(desc.tes_module);
    vk::PipelineTessellationStateCreateInfo tess_state{};
    tess_state.patchControlPoints = key.patch_control_points > 0 ? key.patch_control_points : 3u;

    std::array<vk::DynamicState, 16> dyn_states{};
    u32 dyn_count = 0;
    const auto push_dyn = [&](vk::DynamicState ds) { dyn_states[dyn_count++] = ds; };
    push_dyn(vk::DynamicState::eViewportWithCount);
    push_dyn(vk::DynamicState::eScissorWithCount);
    push_dyn(vk::DynamicState::eCullMode);
    push_dyn(vk::DynamicState::eFrontFace);
    push_dyn(vk::DynamicState::eDepthBiasEnable);
    push_dyn(vk::DynamicState::eDepthBias);
    push_dyn(vk::DynamicState::eRasterizerDiscardEnable);
    push_dyn(vk::DynamicState::eLineWidth);
    if (eds3) {
        push_dyn(vk::DynamicState::ePolygonModeEXT);
        push_dyn(vk::DynamicState::eDepthClampEnableEXT);
        push_dyn(vk::DynamicState::eDepthClipEnableEXT);
        push_dyn(vk::DynamicState::eDepthClipNegativeOneToOneEXT);
        push_dyn(vk::DynamicState::eProvokingVertexModeEXT);
    } else if (statics_ext) {
        if (instance_.IsDynamicDepthClipEnableSupported()) {
            push_dyn(vk::DynamicState::eDepthClipEnableEXT);
        }
        if (instance_.IsDynamicDepthClipNegativeOneToOneSupported()) {
            push_dyn(vk::DynamicState::eDepthClipNegativeOneToOneEXT);
        }
        if (instance_.IsDynamicDepthClampEnableSupported()) {
            push_dyn(vk::DynamicState::eDepthClampEnableEXT);
        }
    }
    const vk::PipelineDynamicStateCreateInfo dyn_info{
        .dynamicStateCount = dyn_count,
        .pDynamicStates = dyn_states.data(),
    };

    vk::PipelineCreateFlags flags = vk::PipelineCreateFlagBits::eLibraryKHR;
    if (retain_lto_) {
        flags |= vk::PipelineCreateFlagBits::eRetainLinkTimeOptimizationInfoEXT;
    }

    const vk::GraphicsPipelineCreateInfo gp_info{
        .pNext = &gpl_info,
        .flags = flags,
        .stageCount = stage_count,
        .pStages = stages.data(),
        .pTessellationState = has_tess ? &tess_state : nullptr,
        .pViewportState = &vp_state,
        .pRasterizationState = &rs_state,
        .pDynamicState = &dyn_info,
        .layout = key.layout,
    };

    DriverPcache::PipelineCreateLock cache_lock{instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    if (pipe) {
        device.destroyPipeline(pipe);
    }
    return res == vk::Result::eSuccess;
}

bool GplManager::WarmFragmentShaderAndDestroy(const GplFragmentShaderKey& key_in,
                                              const GplFragmentShaderDesc& desc,
                                              vk::PipelineCache cache) {
    const vk::Device device = instance_.GetDevice();
    if (!device || !IsSupported() || !key_in.layout) {
        return false;
    }
    const GplFragmentShaderKey key = NormalizeFsKey(key_in);
    const bool use_spec = key.has_spec_constants;

    const vk::GraphicsPipelineLibraryCreateInfoEXT gpl_info{
        .flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader,
    };

    std::array<vk::SpecializationMapEntry, ShaderV2::GplMaxSpecConstants> spec_entries{};
    vk::SpecializationInfo spec_info{};
    if (use_spec) {
        for (u32 id = 0; id < ShaderV2::GplMaxSpecConstants; ++id) {
            spec_entries[id] =
                vk::SpecializationMapEntry{id, id * u32(sizeof(u32)), u32(sizeof(u32))};
        }
        spec_info.mapEntryCount = static_cast<u32>(spec_entries.size());
        spec_info.pMapEntries = spec_entries.data();
        spec_info.dataSize = ShaderV2::GplMaxSpecConstants * sizeof(u32);
        spec_info.pData = desc.spec_values.data();
    }

    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_info{};
    const void* stage_pnext = nullptr;
    if (desc.fs_subgroup_size.has_value() && *desc.fs_subgroup_size != 0u) {
        subgroup_info.requiredSubgroupSize = *desc.fs_subgroup_size;
        stage_pnext = &subgroup_info;
    }

    const vk::PipelineShaderStageCreateInfo stage_info{
        .pNext = stage_pnext,
        .stage = vk::ShaderStageFlagBits::eFragment,
        .module = desc.fs_module,
        .pName = "main",
        .pSpecializationInfo = use_spec ? &spec_info : nullptr,
    };

    vk::PipelineMultisampleStateCreateInfo ms_state{};
    ms_state.rasterizationSamples =
        key.rasterization_samples != vk::SampleCountFlagBits{} ? key.rasterization_samples
                                                               : vk::SampleCountFlagBits::e1;
    ms_state.sampleShadingEnable = key.sample_shading_enable;
    const vk::PipelineDepthStencilStateCreateInfo ds_state{};

    std::array<vk::DynamicState, 12> dyn_states{};
    u32 dyn_count = 0;
    const auto push_dyn = [&](vk::DynamicState ds) { dyn_states[dyn_count++] = ds; };
    push_dyn(vk::DynamicState::eDepthTestEnable);
    push_dyn(vk::DynamicState::eDepthWriteEnable);
    push_dyn(vk::DynamicState::eDepthCompareOp);
    push_dyn(vk::DynamicState::eStencilTestEnable);
    push_dyn(vk::DynamicState::eStencilReference);
    push_dyn(vk::DynamicState::eStencilWriteMask);
    push_dyn(vk::DynamicState::eStencilCompareMask);
    push_dyn(vk::DynamicState::eStencilOp);
    if (instance_.IsDepthBoundsSupported()) {
        push_dyn(vk::DynamicState::eDepthBounds);
        push_dyn(vk::DynamicState::eDepthBoundsTestEnable);
    }
    const vk::PipelineDynamicStateCreateInfo dyn_info{
        .dynamicStateCount = dyn_count,
        .pDynamicStates = dyn_states.data(),
    };

    vk::PipelineCreateFlags flags = vk::PipelineCreateFlagBits::eLibraryKHR;
    if (retain_lto_) {
        flags |= vk::PipelineCreateFlagBits::eRetainLinkTimeOptimizationInfoEXT;
    }

    const bool has_fs = static_cast<bool>(stage_info.module);
    const vk::GraphicsPipelineCreateInfo gp_info{
        .pNext = &gpl_info,
        .flags = flags,
        .stageCount = has_fs ? 1u : 0u,
        .pStages = has_fs ? &stage_info : nullptr,
        .pMultisampleState = &ms_state,
        .pDepthStencilState = &ds_state,
        .pDynamicState = &dyn_info,
        .layout = key.layout,
    };

    DriverPcache::PipelineCreateLock cache_lock{instance_.IsValidationEnabled()};
    const auto [res, pipe] = device.createGraphicsPipeline(cache, gp_info);
    if (pipe) {
        device.destroyPipeline(pipe);
    }
    return res == vk::Result::eSuccess;
}

vk::Pipeline GplManager::GetOrCreateFragmentOutput(const GplFragmentOutputKey& key,
                                                   const GplFragmentOutputDesc& desc,
                                                   vk::PipelineCache cache, bool* out_miss) {
    const BineGpuGplFragmentOutputKey abi_key = ToAbiFoKey(key);
    const BineGpuGplFragmentOutputDesc abi_desc = ToAbiFoDesc(desc);

    int32_t miss = 0;
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_get_or_create_fragment_output(
        handle_, &abi_key, &abi_desc,
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        out_miss != nullptr ? &miss : nullptr);
    if (out_miss != nullptr) {
        *out_miss = (miss != 0);
    }
    return vk::Pipeline{reinterpret_cast<VkPipeline>(raw)};
}

vk::UniquePipeline GplManager::LinkFast(vk::Pipeline vi, vk::Pipeline pre_raster,
                                        vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                        vk::PipelineLayout layout, vk::PipelineCache cache) {
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_link_pipeline(
        handle_, reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(vi)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pre_raster)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(frag_shader)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(frag_out)),
        reinterpret_cast<BineGpuVkPipelineLayout>(static_cast<VkPipelineLayout>(layout)),
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        /*optimized=*/0);
    if (raw == nullptr) {
        return vk::UniquePipeline{};
    }
    return vk::UniquePipeline{vk::Pipeline{reinterpret_cast<VkPipeline>(raw)},
                              instance_.GetDevice()};
}

vk::UniquePipeline GplManager::LinkOptimized(vk::Pipeline vi, vk::Pipeline pre_raster,
                                             vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                             vk::PipelineLayout layout, vk::PipelineCache cache) {
    const BineGpuVkPipeline raw = RenderAbi::RequireRenderApi()->gpl_link_pipeline(
        handle_, reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(vi)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(pre_raster)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(frag_shader)),
        reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(frag_out)),
        reinterpret_cast<BineGpuVkPipelineLayout>(static_cast<VkPipelineLayout>(layout)),
        reinterpret_cast<BineGpuVkPipelineCache>(static_cast<VkPipelineCache>(cache)),
        /*optimized=*/1);
    if (raw == nullptr) {
        return vk::UniquePipeline{};
    }
    return vk::UniquePipeline{vk::Pipeline{reinterpret_cast<VkPipeline>(raw)},
                              instance_.GetDevice()};
}

bool GplManager::HasPreRaster(const GplPreRasterKey& key) const {
    GplPreRasterKey eff_key = key;
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(eff_key);
    }
    const std::size_t idx = GplPreRasterKeyHash{}(eff_key) & (NumShards - 1);
    const auto& shard = pr_known_shards_[idx];
    std::shared_lock lock(shard.mutex);
    return shard.map.contains(eff_key);
}

bool GplManager::HasFragmentShader(const GplFragmentShaderKey& key) const {
    const std::size_t idx = GplFragmentShaderKeyHash{}(key) & (NumShards - 1);
    const auto& shard = fs_known_shards_[idx];
    std::shared_lock lock(shard.mutex);
    return shard.map.contains(key);
}

std::shared_ptr<vk::UniquePipeline> GplManager::FindOptimized(const GplFullPipelineKey& key_in) const {
    GplFullPipelineKey eff = NormalizeFullKey(key_in);
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(eff.pr);
    }
    const std::size_t shard_idx = GplFullPipelineKeyHash{}(eff) % NumShards;
    const auto& shard = opt_shards_[shard_idx];
    std::shared_ptr<vk::UniquePipeline> found;
    {
        std::shared_lock lock(shard.mutex);
        const auto it = shard.map.find(eff);
        if (it == shard.map.end()) {
            return nullptr;
        }
        found = it->second;
    }
    if (found && handle_ != nullptr) {
        const BineGpuGplFullPipelineKey abi_key = ToAbiFullKey(eff);
        (void)RenderAbi::RequireRenderApi()->gpl_find_optimized(handle_, &abi_key);
    }
    return found;
}

void GplManager::StoreOptimized(const GplFullPipelineKey& key_in,
                                std::shared_ptr<vk::UniquePipeline> pipe) {
    if (!pipe || !*pipe) {
        return;
    }
    GplFullPipelineKey eff = NormalizeFullKey(key_in);
    if (IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(eff.pr);
    }
    const vk::Pipeline raw_handle = **pipe;
    bool inserted = false;
    {
        const std::size_t shard_idx = GplFullPipelineKeyHash{}(eff) % NumShards;
        auto& shard = opt_shards_[shard_idx];
        std::unique_lock lock(shard.mutex);
        inserted = shard.map.try_emplace(eff, std::move(pipe)).second;
    }
    if (inserted && handle_ != nullptr) {
        const BineGpuGplFullPipelineKey abi_key = ToAbiFullKey(eff);
        RenderAbi::RequireRenderApi()->gpl_store_optimized(
            handle_, &abi_key,
            reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(raw_handle)),
            /*take_ownership=*/0);
    }
}

void GplManager::EnqueueLtoTask(std::function<void()> task) {
    if (!task || handle_ == nullptr) {
        return;
    }
    auto* ctx = new LtoTaskClosure{std::move(task)};
    RenderAbi::RequireRenderApi()->gpl_enqueue_lto_task(handle_, &RunLtoTaskTrampoline, ctx,
                                                        &DestroyLtoTaskTrampoline);
}

void GplManager::RetirePipeline(vk::UniquePipeline pipe, u64 retire_frame) {
    if (!pipe) {
        return;
    }
    const vk::Pipeline raw = pipe.release();
    RenderAbi::RequireRenderApi()->gpl_retire_pipeline(
        handle_, reinterpret_cast<BineGpuVkPipeline>(static_cast<VkPipeline>(raw)), retire_frame);
}

void GplManager::DrainRetired(u64 current_frame) {
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->gpl_drain_retired(handle_, current_frame);
    }
}

void GplManager::Shutdown() {
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->gpl_manager_shutdown(handle_);
    }
    for (auto& shard : opt_shards_) {
        std::unique_lock lock(shard.mutex);
        shard.map.clear();
    }
    for (auto& shard : pr_known_shards_) {
        std::unique_lock lock(shard.mutex);
        shard.map.clear();
    }
    for (auto& shard : fs_known_shards_) {
        std::unique_lock lock(shard.mutex);
        shard.map.clear();
    }
}

GplStats GplManager::GetStats() const noexcept {
    GplStats out{};
    if (handle_ == nullptr) {
        return out;
    }
    BineGpuGplStats abi{};
    bine_gpu_gpl_stats_init(&abi);
    if (RenderAbi::RequireRenderApi()->gpl_get_stats(handle_, &abi) == 0) {
        return out;
    }
    out.vertex_input_count = abi.vertex_input_count;
    out.pre_raster_count = abi.pre_raster_count;
    out.fragment_shader_count = abi.fragment_shader_count;
    out.fragment_output_count = abi.fragment_output_count;
    out.hits = abi.hits;
    out.misses = abi.misses;
    out.pre_raster_hits = abi.pre_raster_hits;
    out.pre_raster_misses = abi.pre_raster_misses;
    out.fs_hits = abi.fs_hits;
    out.fs_misses = abi.fs_misses;
    out.fast_links = abi.fast_links;
    out.optimized_links = abi.optimized_links;
    out.optimized_hits = abi.optimized_hits;
    out.fast_link_total_ns = abi.fast_link_total_ns;
    out.optimized_link_total_ns = abi.optimized_link_total_ns;
    return out;
}


namespace {

struct RtDiagKey {
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    u64 stage_state_hash = 0;
    bool operator==(const RtDiagKey&) const noexcept = default;
};

struct RtDiagKeyHash {
    std::size_t operator()(const RtDiagKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.pgm_hash);
        MixHash(h, k.stage_state_hash);
        MixHash(h, k.sw_stage);
        return h;
    }
};

std::mutex g_rt_diag_mutex;
std::unordered_map<RtDiagKey, GplRuntimeStageDiag, RtDiagKeyHash> g_rt_diag_map;
std::unordered_set<u64> g_logged_gpl_misses;

void AppendPart(std::vector<std::string>& out, std::string s) {
    if (!s.empty()) {
        out.push_back(std::move(s));
    }
}

std::string JoinParts(const std::vector<std::string>& parts, std::string_view sep = ", ") {
    if (parts.empty()) {
        return "none";
    }
    std::string res = parts[0];
    for (std::size_t i = 1; i < parts.size(); ++i) {
        res.append(sep);
        res.append(parts[i]);
    }
    return res;
}

std::string FormatImagesSummary(const std::vector<GcnV2::Spirv::ImageSpecialization>& imgs) {
    if (imgs.empty()) {
        return "[]";
    }
    std::string out = "[";
    for (std::size_t i = 0; i < imgs.size(); ++i) {
        if (i > 0) {
            out += ";";
        }
        const auto& im = imgs[i];
        out += fmt::format("slot={}:dim={},arr={},cube={},cls={},conv={},srgb={},1mip={}",
                           im.slot, u32(im.dim), int(im.arrayed), int(im.cube), u32(im.sample),
                           u32(im.num_conversion), int(im.is_srgb), int(im.single_mip));
    }
    out += "]";
    return out;
}

std::string FormatSwizzle4(const Gcn::CompMapping& sw) {
    return fmt::format("{}{}{}{}", u32(sw.array[0]), u32(sw.array[1]), u32(sw.array[2]),
                       u32(sw.array[3]));
}

std::string FormatAttrsSummary(const std::vector<GcnV2::Spirv::VertexInputAttribute>& attrs) {
    if (attrs.empty()) {
        return "[]";
    }
    std::string out = "[";
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        if (i > 0) {
            out += ";";
        }
        const auto& a = attrs[i];
        out += fmt::format("loc={}@v{}:nfmt={},conv={},swz={}", a.location, a.dest_vgpr,
                           u32(a.number_format), u32(a.number_conversion),
                           FormatSwizzle4(a.swizzle));
    }
    out += "]";
    return out;
}

std::string FormatExportsSummary(const GcnV2::Spirv::VertexExportMap& exp) {
    const auto empty_out = GcnV2::Spirv::VertexExportMap{}.position[0][0].output;
    std::string out = "[";
    bool first = true;
    for (u32 p = 0; p < 3u; ++p) {
        for (u32 c = 0; c < 4u; ++c) {
            const auto& slot = exp.position[p][c];
            if (slot.output != empty_out) {
                if (!first) {
                    out += ",";
                }
                first = false;
                out += fmt::format("pos{}.{}={}:{}", p + 1u, c, u32(slot.output), slot.index);
            }
        }
    }
    out += "]";
    return out;
}

std::string FormatFsInputsSummary(const GcnV2::Spirv::FragmentStageInfo& fs) {
    std::string out = fmt::format("n={}[", fs.num_inputs);
    for (u32 i = 0; i < fs.num_inputs && i < fs.inputs.size(); ++i) {
        if (i > 0) {
            out += ";";
        }
        const auto& in = fs.inputs[i];
        out += fmt::format("{}:loc={},flat={},def={}:{},pass={}", i, in.location, int(in.is_flat),
                           int(in.is_default), in.default_value, int(in.is_passthrough));
    }
    out += "]";
    return out;
}

void DiffCommonStageFields(const ShaderV2::ShaderScanner::DiagVariantRecord& sv,
                           const GplRuntimeStageDiag& rt, std::vector<std::string>& diffs) {
    if (sv.subgroup_size != rt.subgroup_size) {
        AppendPart(diffs, fmt::format("subgroup_size({}->{})", sv.subgroup_size, rt.subgroup_size));
    }
    if (rt.needs_buffer_offsets) {
        AppendPart(diffs, "needs_buffer_offsets(0->1)");
    }
    const u32 s_fp = BinePs4::StageInfoSerdes::PackFloatModeFlags(sv.float_modes);
    const u32 r_fp = BinePs4::StageInfoSerdes::PackFloatModeFlags(rt.float_modes);
    if (s_fp != r_fp) {
        AppendPart(diffs, fmt::format("float_modes(0x{:03x}->0x{:03x})", s_fp, r_fp));
    }
    if (u64(sv.num_buffers) != rt.buffer_formats_state) {
        AppendPart(diffs, fmt::format("buffer_formats_state(scan_nbuf={} vs rt=0x{:x}[nbuf={}])",
                                      sv.num_buffers, rt.buffer_formats_state, rt.num_buffers));
    }
    if (rt.table_formats_state != 0) {
        AppendPart(diffs, fmt::format("table_formats_state(0->0x{:x})", rt.table_formats_state));
    }
    const auto& s = sv.ready_info;
    const auto& r = rt.ready_info;
    if (s.page_shift != r.page_shift)
        AppendPart(diffs, fmt::format("ready.page_shift({}->{})", s.page_shift, r.page_shift));
    if (s.allow_images != r.allow_images)
        AppendPart(diffs, fmt::format("ready.allow_images({}->{})", int(s.allow_images), int(r.allow_images)));
    if (s.verify != r.verify)
        AppendPart(diffs, fmt::format("ready.verify({}->{})", int(s.verify), int(r.verify)));
    if (s.flat_only != r.flat_only)
        AppendPart(diffs, fmt::format("ready.flat_only({}->{})", int(s.flat_only), int(r.flat_only)));
    if (s.scene_mip_bias != r.scene_mip_bias)
        AppendPart(diffs, fmt::format("ready.scene_mip_bias({}->{})", int(s.scene_mip_bias), int(r.scene_mip_bias)));
    if (s.index_only != r.index_only)
        AppendPart(diffs, fmt::format("ready.index_only({}->{})", int(s.index_only), int(r.index_only)));
    if (s.slim_6mrt != r.slim_6mrt)
        AppendPart(diffs, fmt::format("ready.slim_6mrt({}->{})", int(s.slim_6mrt), int(r.slim_6mrt)));
    if (s.allow_motion != r.allow_motion)
        AppendPart(diffs, fmt::format("ready.allow_motion({}->{})", int(s.allow_motion), int(r.allow_motion)));
    if (s.multistage != r.multistage)
        AppendPart(diffs, fmt::format("ready.multistage({}->{})", int(s.multistage), int(r.multistage)));
    if (s.dynamic_bda != r.dynamic_bda)
        AppendPart(diffs, fmt::format("ready.dynamic_bda({}->{})", int(s.dynamic_bda), int(r.dynamic_bda)));
    if (s.dynamic_scene_jitter != r.dynamic_scene_jitter)
        AppendPart(diffs, fmt::format("ready.dynamic_scene_jitter({}->{})",
                                      int(s.dynamic_scene_jitter), int(r.dynamic_scene_jitter)));
}

void DiffVertexStageInfo(const GcnV2::Spirv::VertexStageInfo& s,
                         const GcnV2::Spirv::VertexStageInfo& r,
                         std::vector<std::string>& diffs) {
    if (s.pulled.size() != r.pulled.size())
        AppendPart(diffs, fmt::format("vertex_pull({}->{})", s.pulled.size(), r.pulled.size()));
    const std::string s_attrs = FormatAttrsSummary(s.attributes);
    const std::string r_attrs = FormatAttrsSummary(r.attributes);
    if (s_attrs != r_attrs)
        AppendPart(diffs, fmt::format("attributes({}->{})", s_attrs, r_attrs));
    if (s.num_input_vgprs != r.num_input_vgprs)
        AppendPart(diffs, fmt::format("num_input_vgprs({}->{})", s.num_input_vgprs, r.num_input_vgprs));
    if (s.step_rate_0 != r.step_rate_0)
        AppendPart(diffs, fmt::format("step_rate_0({}->{})", s.step_rate_0, r.step_rate_0));
    if (s.step_rate_1 != r.step_rate_1)
        AppendPart(diffs, fmt::format("step_rate_1({}->{})", s.step_rate_1, r.step_rate_1));
    if (s.clip_disabled != r.clip_disabled)
        AppendPart(diffs, fmt::format("clip_disabled({}->{})", int(s.clip_disabled), int(r.clip_disabled)));
    if (s.depth_negative_one_to_one != r.depth_negative_one_to_one)
        AppendPart(diffs, fmt::format("depth_negative_one_to_one({}->{})",
                                      int(s.depth_negative_one_to_one),
                                      int(r.depth_negative_one_to_one)));
    if (s.scene_jitter != r.scene_jitter)
        AppendPart(diffs, fmt::format("scene_jitter({}->{})", int(s.scene_jitter), int(r.scene_jitter)));
    if (s.scene_jitter_address != r.scene_jitter_address)
        AppendPart(diffs, fmt::format("scene_jitter_addr(0x{:x}->0x{:x})",
                                      s.scene_jitter_address, r.scene_jitter_address));
    if (s.motion_vectors != r.motion_vectors)
        AppendPart(diffs, fmt::format("motion_vectors({}->{})", int(s.motion_vectors), int(r.motion_vectors)));
    if (s.user_clip_plane_mask != r.user_clip_plane_mask ||
        s.dynamic_user_clip_planes != r.dynamic_user_clip_planes)
        AppendPart(diffs, fmt::format("ucp_mask(0x{:x}[dyn={}]->0x{:x}[dyn={}])",
                                      s.user_clip_plane_mask, int(s.dynamic_user_clip_planes),
                                      r.user_clip_plane_mask, int(r.dynamic_user_clip_planes)));
    if (s.clip_distance_emulation != r.clip_distance_emulation)
        AppendPart(diffs, fmt::format("clip_distance_emulation({}->{})",
                                      int(s.clip_distance_emulation),
                                      int(r.clip_distance_emulation)));
    if (s.subtract_base_vertex != r.subtract_base_vertex ||
        s.base_vertex_sgpr != r.base_vertex_sgpr ||
        s.subtract_base_instance != r.subtract_base_instance ||
        s.base_instance_sgpr != r.base_instance_sgpr)
        AppendPart(diffs, fmt::format("base_vtx_inst({}:{}/{}:{}->{}:{}/{}:{})",
                                      int(s.subtract_base_vertex), s.base_vertex_sgpr,
                                      int(s.subtract_base_instance), s.base_instance_sgpr,
                                      int(r.subtract_base_vertex), r.base_vertex_sgpr,
                                      int(r.subtract_base_instance), r.base_instance_sgpr));
    const std::string s_exp = FormatExportsSummary(s.exports);
    const std::string r_exp = FormatExportsSummary(r.exports);
    if (s_exp != r_exp)
        AppendPart(diffs, fmt::format("exports({}->{})", s_exp, r_exp));
    const std::string s_img = FormatImagesSummary(s.images);
    const std::string r_img = FormatImagesSummary(r.images);
    if (s_img != r_img)
        AppendPart(diffs, fmt::format("images({}->{})", s_img, r_img));
    if (s.samplers.size() != r.samplers.size())
        AppendPart(diffs, fmt::format("samplers.size({}->{})", s.samplers.size(), r.samplers.size()));
}

void DiffFragmentStageInfo(const GcnV2::Spirv::FragmentStageInfo& s,
                           const GcnV2::Spirv::FragmentStageInfo& r,
                           std::vector<std::string>& diffs) {
    const u32 s_bary = (u32(s.persp_sample) << 0) | (u32(s.persp_center) << 1) |
                       (u32(s.persp_centroid) << 2) | (u32(s.persp_pull_model) << 3) |
                       (u32(s.linear_sample) << 4) | (u32(s.linear_center) << 5) |
                       (u32(s.linear_centroid) << 6) | (u32(s.line_stipple) << 7);
    const u32 r_bary = (u32(r.persp_sample) << 0) | (u32(r.persp_center) << 1) |
                       (u32(r.persp_centroid) << 2) | (u32(r.persp_pull_model) << 3) |
                       (u32(r.linear_sample) << 4) | (u32(r.linear_center) << 5) |
                       (u32(r.linear_centroid) << 6) | (u32(r.line_stipple) << 7);
    if (s_bary != r_bary)
        AppendPart(diffs, fmt::format("bary_flags(0x{:02x}->0x{:02x})", s_bary, r_bary));
    const u32 s_pos = (u32(s.pos_x) << 0) | (u32(s.pos_y) << 1) | (u32(s.pos_z) << 2) |
                      (u32(s.pos_w) << 3) | (u32(s.en_pos_x) << 4) | (u32(s.en_pos_y) << 5) |
                      (u32(s.en_pos_z) << 6) | (u32(s.en_pos_w) << 7);
    const u32 r_pos = (u32(r.pos_x) << 0) | (u32(r.pos_y) << 1) | (u32(r.pos_z) << 2) |
                      (u32(r.pos_w) << 3) | (u32(r.en_pos_x) << 4) | (u32(r.en_pos_y) << 5) |
                      (u32(r.en_pos_z) << 6) | (u32(r.en_pos_w) << 7);
    if (s_pos != r_pos)
        AppendPart(diffs, fmt::format("frag_coord_mask(0x{:02x}->0x{:02x})", s_pos, r_pos));
    if (s.front_face != r.front_face || s.en_front_face != r.en_front_face ||
        s.front_face_all_bits != r.front_face_all_bits)
        AppendPart(diffs, fmt::format("front_face({}/{}/all={}->{}/{}/all={})",
                                      int(s.front_face), int(s.en_front_face),
                                      int(s.front_face_all_bits), int(r.front_face),
                                      int(r.en_front_face), int(r.front_face_all_bits)));
    if (s.ancillary != r.ancillary || s.en_ancillary != r.en_ancillary)
        AppendPart(diffs, fmt::format("ancillary({}/{}->{}/{})", int(s.ancillary),
                                      int(s.en_ancillary), int(r.ancillary), int(r.en_ancillary)));
    if (s.sample_coverage != r.sample_coverage || s.en_sample_coverage != r.en_sample_coverage ||
        s.num_samples != r.num_samples)
        AppendPart(diffs, fmt::format("sample_coverage({}/{}/samples={}->{}/{}/samples={})",
                                      int(s.sample_coverage), int(s.en_sample_coverage),
                                      s.num_samples, int(r.sample_coverage),
                                      int(r.en_sample_coverage), r.num_samples));
    if (s.dual_source_blending != r.dual_source_blending)
        AppendPart(diffs, fmt::format("dual_source_blending({}->{})",
                                      int(s.dual_source_blending), int(r.dual_source_blending)));
    if (s.motion_vectors != r.motion_vectors)
        AppendPart(diffs, fmt::format("motion_vectors({}->{})", int(s.motion_vectors), int(r.motion_vectors)));
    if (s.clip_distance_emulation != r.clip_distance_emulation)
        AppendPart(diffs, fmt::format("clip_distance_emulation({}->{})",
                                      int(s.clip_distance_emulation),
                                      int(r.clip_distance_emulation)));
    if (s.bindless_all != r.bindless_all)
        AppendPart(diffs, fmt::format("bindless_all({}->{})", int(s.bindless_all), int(r.bindless_all)));
    if (s.barycentrics != r.barycentrics || s.manual_interpolation != r.manual_interpolation ||
        s.integer_interpolation_fix != r.integer_interpolation_fix)
        AppendPart(diffs, fmt::format("interp_mode({}/{}/{}->{}/{}/{})",
                                      u32(s.barycentrics), int(s.manual_interpolation),
                                      int(s.integer_interpolation_fix), u32(r.barycentrics),
                                      int(r.manual_interpolation),
                                      int(r.integer_interpolation_fix)));
    const std::string s_in = FormatFsInputsSummary(s);
    const std::string r_in = FormatFsInputsSummary(r);
    if (s_in != r_in)
        AppendPart(diffs, fmt::format("inputs({}->{})", s_in, r_in));
    const std::string s_img = FormatImagesSummary(s.images);
    const std::string r_img = FormatImagesSummary(r.images);
    if (s_img != r_img)
        AppendPart(diffs, fmt::format("images({}->{})", s_img, r_img));
    if (s.samplers.size() != r.samplers.size())
        AppendPart(diffs, fmt::format("samplers.size({}->{})", s.samplers.size(), r.samplers.size()));
}

std::string FormatActiveColorSpecs(const std::array<u32, ShaderV2::GplMaxSpecConstants>& spec_values,
                                   u32 active_mrt_mask) {
    std::string out = "[";
    bool first = true;
    const u32 mask = active_mrt_mask != 0 ? (active_mrt_mask & 0xFFu) : 0x1u;
    for (u32 cb = 0; cb < 8u; ++cb) {
        if (((mask >> cb) & 1u) == 0u) {
            continue;
        }
        if (!first) {
            out += ";";
        }
        first = false;
        const u32 exp_fmt = spec_values[Shader::AbiV2::ColorExportFormatSpecId(cb)];
        const u32 base = cb * 7u;
        out += fmt::format("mrt{}:exp={},w=[{},{},{},{},{},{},{}]", cb, exp_fmt,
                           spec_values[base + 0u], spec_values[base + 1u], spec_values[base + 2u],
                           spec_values[base + 3u], spec_values[base + 4u], spec_values[base + 5u],
                           spec_values[base + 6u]);
    }
    out += "]";
    return out;
}

} // namespace

void RecordGplRuntimeStageDiag(GplRuntimeStageDiag entry) {
    if (!entry.valid) {
        return;
    }
    std::lock_guard lock{g_rt_diag_mutex};
    g_rt_diag_map[RtDiagKey{entry.pgm_hash, entry.sw_stage, entry.stage_state_hash}] =
        std::move(entry);
}

bool LookupGplRuntimeStageDiag(u64 pgm_hash, u32 sw_stage, u64 stage_state_hash,
                               GplRuntimeStageDiag& out) {
    std::lock_guard lock{g_rt_diag_mutex};
    const auto it = g_rt_diag_map.find(RtDiagKey{pgm_hash, sw_stage, stage_state_hash});
    if (it == g_rt_diag_map.end()) {
        out = {};
        return false;
    }
    out = it->second;
    return true;
}

std::string FormatGplPreRasterMissDiag(
    u64 pgm_hash, u64 rt_stage_state, const GplPreRasterKey& pr_key,
    std::optional<u32> rt_subgroup_size, vk::PipelineLayout expected_ready_layout,
    const ShaderV2::ShaderScanner::DiagProgramRecord* scan_rec,
    const GplRuntimeStageDiag* rt_diag) {
    const u64 rt_layout_u64 =
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(pr_key.layout)));
    const u64 ready_layout_u64 = static_cast<u64>(
        reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(expected_ready_layout)));

    std::string out = fmt::format(
        "[GPL-MISS-DIAG] stage=PreRaster pgm=0x{:016x} rt_vs_hash=0x{:016x} rt_state=0x{:016x}\n",
        pgm_hash, pr_key.vs_hash, rt_stage_state);

    if (scan_rec == nullptr || !scan_rec->scanned) {
        out += "  scanner: NOT_SCANNED (GCN hash was not found in game files by ShaderScanner)\n";
        return out;
    }
    if (!scan_rec->frontend_ok) {
        out += fmt::format("  scanner: SCAN_FRONTEND_FAILED (reason={})\n",
                           scan_rec->refusal_reason.empty() ? "unknown" : scan_rec->refusal_reason);
        return out;
    }
    if (scan_rec->variants.empty()) {
        out += fmt::format("  scanner: SCAN_COMPILE_REFUSED (reason={})\n",
                           scan_rec->refusal_reason.empty() ? "no_variants"
                                                            : scan_rec->refusal_reason);
        return out;
    }

    const ShaderV2::ShaderScanner::DiagVariantRecord* exact_spirv = nullptr;
    for (const auto& v : scan_rec->variants) {
        if (v.stage_gpl_hash == pr_key.vs_hash || v.stage_state_hash == rt_stage_state) {
            exact_spirv = &v;
            break;
        }
    }
    const ShaderV2::ShaderScanner::DiagVariantRecord* best = exact_spirv;
    if (best == nullptr) {
        const bool want_motion =
            rt_diag && rt_diag->vertex_info && rt_diag->vertex_info->motion_vectors;
        for (const auto& v : scan_rec->variants) {
            if (v.vertex_info && v.vertex_info->motion_vectors == want_motion) {
                best = &v;
                break;
            }
        }
        if (best == nullptr) {
            best = &scan_rec->variants.front();
        }
    }

    std::vector<std::string> key_diffs;
    if (exact_spirv == nullptr) {
        AppendPart(key_diffs, fmt::format("vs_hash/SPIR-V(scan_state=0x{:016x}->rt_state=0x{:016x})",
                                          best->stage_state_hash, rt_stage_state));
    } else if (!exact_spirv->stage_lib_compiled) {
        AppendPart(key_diffs, "stage_lib_not_compiled(BB_SHADER_PRECOMPILE_LIBS=0)");
    }
    const u64 scan_layout =
        scan_rec->ready_layout_handle != 0 ? scan_rec->ready_layout_handle : ready_layout_u64;
    if (scan_layout != 0 && rt_layout_u64 != scan_layout) {
        AppendPart(key_diffs,
                   fmt::format("PipelineLayout(scan=0x{:x}->rt=0x{:x}{})", scan_layout,
                               rt_layout_u64,
                               rt_layout_u64 != ready_layout_u64 ? "[non-Ready]" : ""));
    }
    if (pr_key.polygon_mode != vk::PolygonMode::eFill)
        AppendPart(key_diffs, fmt::format("polygon_mode(Fill->{})", u32(pr_key.polygon_mode)));
    if (pr_key.provoking_vertex != vk::ProvokingVertexModeEXT::eFirstVertex)
        AppendPart(key_diffs,
                   fmt::format("provoking_vertex(First->{})", u32(pr_key.provoking_vertex)));
    if (pr_key.patch_control_points != 0)
        AppendPart(key_diffs,
                   fmt::format("patch_control_points(0->{})", pr_key.patch_control_points));
    if (pr_key.negative_one_to_one)
        AppendPart(key_diffs, "negative_one_to_one(0->1)");
    if (!pr_key.depth_clip_enable)
        AppendPart(key_diffs, "depth_clip_enable(1->0)");
    if (pr_key.depth_clamp_enable)
        AppendPart(key_diffs, "depth_clamp_enable(0->1)");
    if (pr_key.gs_hash != 0 || pr_key.tcs_hash != 0 || pr_key.tes_hash != 0)
        AppendPart(key_diffs, "aux_stage_hashes!=0");
    if (rt_subgroup_size.has_value() && best->subgroup_size != *rt_subgroup_size)
        AppendPart(key_diffs,
                   fmt::format("subgroup_size({}->{})", best->subgroup_size, *rt_subgroup_size));

    out += fmt::format("  scanner: SCANNED_OK (variants={}, warm_cache={}, spirv_match={})\n",
                       scan_rec->variants.size(), int(scan_rec->warm_cache_run),
                       int(exact_spirv != nullptr));
    out += fmt::format("  key_diff: {}\n", JoinParts(key_diffs));

    if (exact_spirv == nullptr) {
        if (!best->has_stage_info) {
            out += "  stage_diff: warm_cache_entry (run cold without gpl_spirv_cache.bin for full StageInfo diff)\n";
        } else if (rt_diag == nullptr || !rt_diag->valid || !rt_diag->vertex_info.has_value()) {
            out += "  stage_diff: runtime_stage_info_unavailable (module loaded from disk BlobStore)\n";
        } else {
            std::vector<std::string> sdiffs;
            DiffCommonStageFields(*best, *rt_diag, sdiffs);
            if (best->vertex_info.has_value()) {
                DiffVertexStageInfo(*best->vertex_info, *rt_diag->vertex_info, sdiffs);
            }
            out += fmt::format("  stage_diff: {}\n", JoinParts(sdiffs));
        }
    }
    return out;
}

std::string FormatGplFragmentMissDiag(
    u64 pgm_hash, u64 rt_stage_state, const GplFragmentShaderKey& fs_key,
    const GplFragmentShaderDesc& fs_desc, u32 active_mrt_mask,
    vk::PipelineLayout expected_ready_layout,
    const ShaderV2::ShaderScanner::DiagProgramRecord* scan_rec,
    const GplRuntimeStageDiag* rt_diag) {
    const u64 rt_layout_u64 =
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(fs_key.layout)));
    const u64 ready_layout_u64 = static_cast<u64>(
        reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(expected_ready_layout)));

    std::string out = fmt::format(
        "[GPL-MISS-DIAG] stage=FragmentShader pgm=0x{:016x} rt_fs_hash=0x{:016x} rt_state=0x{:016x}\n",
        pgm_hash, fs_key.fs_hash, rt_stage_state);

    if (scan_rec == nullptr || !scan_rec->scanned) {
        out += "  scanner: NOT_SCANNED (GCN hash was not found in game files by ShaderScanner)\n";
        return out;
    }
    if (!scan_rec->frontend_ok) {
        out += fmt::format("  scanner: SCAN_FRONTEND_FAILED (reason={})\n",
                           scan_rec->refusal_reason.empty() ? "unknown" : scan_rec->refusal_reason);
        return out;
    }
    if (scan_rec->variants.empty()) {
        out += fmt::format("  scanner: SCAN_COMPILE_REFUSED (reason={})\n",
                           scan_rec->refusal_reason.empty() ? "no_variants"
                                                            : scan_rec->refusal_reason);
        return out;
    }

    const ShaderV2::ShaderScanner::DiagVariantRecord* exact_spirv = nullptr;
    for (const auto& v : scan_rec->variants) {
        if (v.stage_gpl_hash == fs_key.fs_hash || v.stage_state_hash == rt_stage_state) {
            exact_spirv = &v;
            break;
        }
    }
    const ShaderV2::ShaderScanner::DiagVariantRecord* best = exact_spirv;
    if (best == nullptr) {
        const bool want_motion =
            rt_diag && rt_diag->fragment_info && rt_diag->fragment_info->motion_vectors;
        for (const auto& v : scan_rec->variants) {
            if (v.fragment_info && v.fragment_info->motion_vectors == want_motion) {
                // The scanner emits both mip variants for the same motion mode.
                if (!best) {
                    best = &v;
                }
                if (!rt_diag || bb_env_off("BB_GPL_UNIFY_SYNTH") ||
                    v.ready_info.scene_mip_bias == rt_diag->ready_info.scene_mip_bias) {
                    best = &v;
                    break;
                }
            }
        }
        if (best == nullptr) {
            best = &scan_rec->variants.front();
        }
    }

    std::vector<std::string> key_diffs;
    if (exact_spirv == nullptr) {
        AppendPart(key_diffs, fmt::format("fs_hash/SPIR-V(scan_state=0x{:016x}->rt_state=0x{:016x})",
                                          best->stage_state_hash, rt_stage_state));
    } else if (!exact_spirv->stage_lib_compiled) {
        AppendPart(key_diffs, "stage_lib_not_compiled(BB_SHADER_PRECOMPILE_LIBS=0)");
    }
    const u64 scan_layout =
        scan_rec->ready_layout_handle != 0 ? scan_rec->ready_layout_handle : ready_layout_u64;
    if (scan_layout != 0 && rt_layout_u64 != scan_layout) {
        AppendPart(key_diffs,
                   fmt::format("PipelineLayout(scan=0x{:x}->rt=0x{:x}{})", scan_layout,
                               rt_layout_u64,
                               rt_layout_u64 != ready_layout_u64 ? "[non-Ready]" : ""));
    }
    const bool cspec_matched =
        std::find(best->color_spec_hashes.begin(), best->color_spec_hashes.end(),
                  fs_key.color_spec_hash) != best->color_spec_hashes.end();
    if (fs_key.has_spec_constants && !cspec_matched) {
        std::string scan_cs = "[";
        for (std::size_t i = 0; i < best->color_spec_hashes.size(); ++i) {
            if (i > 0) scan_cs += ",";
            scan_cs += fmt::format("0x{:016x}", best->color_spec_hashes[i]);
        }
        scan_cs += "]";
        AppendPart(key_diffs,
                   fmt::format("color_spec_hash(scan={}->rt=0x{:016x} {})", scan_cs,
                               fs_key.color_spec_hash,
                               FormatActiveColorSpecs(fs_desc.spec_values, active_mrt_mask)));
    }
    if (fs_key.rasterization_samples != vk::SampleCountFlagBits::e1) {
        AppendPart(key_diffs, fmt::format("rasterization_samples(1->{})",
                                          u32(fs_key.rasterization_samples)));
    }
    if (fs_key.sample_shading_enable != best->sample_shading_enable) {
        AppendPart(key_diffs,
                   fmt::format("sample_shading_enable({}->{})", int(best->sample_shading_enable),
                               int(fs_key.sample_shading_enable)));
    }
    if (!BbToggle::GplFsDynamicSpec() && !fs_key.has_spec_constants) {
        AppendPart(key_diffs, "has_spec_constants(1->0)");
    }
    if (fs_desc.fs_subgroup_size.has_value() &&
        best->subgroup_size != *fs_desc.fs_subgroup_size) {
        AppendPart(key_diffs, fmt::format("subgroup_size({}->{})", best->subgroup_size,
                                          *fs_desc.fs_subgroup_size));
    }

    out += fmt::format("  scanner: SCANNED_OK (variants={}, warm_cache={}, spirv_match={})\n",
                       scan_rec->variants.size(), int(scan_rec->warm_cache_run),
                       int(exact_spirv != nullptr));
    out += fmt::format("  key_diff: {}\n", JoinParts(key_diffs));

    if (exact_spirv == nullptr) {
        if (!best->has_stage_info) {
            out += "  stage_diff: warm_cache_entry (run cold without gpl_spirv_cache.bin for full StageInfo diff)\n";
        } else if (rt_diag == nullptr || !rt_diag->valid || !rt_diag->fragment_info.has_value()) {
            out += "  stage_diff: runtime_stage_info_unavailable (module loaded from disk BlobStore)\n";
        } else {
            std::vector<std::string> sdiffs;
            DiffCommonStageFields(*best, *rt_diag, sdiffs);
            if (best->fragment_info.has_value()) {
                DiffFragmentStageInfo(*best->fragment_info, *rt_diag->fragment_info, sdiffs);
            }
            out += fmt::format("  stage_diff: {}\n", JoinParts(sdiffs));
        }
    }
    return out;
}

void ReportRuntimeGplPreRasterMiss(u64 pgm_hash, u64 rt_stage_state,
                                   const GplPreRasterKey& pr_key,
                                   std::optional<u32> rt_subgroup_size,
                                   vk::PipelineLayout expected_ready_layout) {
    if (!BbToggle::GplMissDiagEnabled() ||
        !ShaderV2::ShaderScanner::HasCompletedPrecompile() ||
        ShaderV2::ShaderScanner::IsPrecompileInProgress()) {
        return;
    }
    std::size_t dedup = GplPreRasterKeyHash{}(pr_key);
    MixHash(dedup, pgm_hash);
    MixHash(dedup, 1ULL);
    {
        std::lock_guard lock{g_rt_diag_mutex};
        if (!g_logged_gpl_misses.insert(static_cast<u64>(dedup)).second) {
            return;
        }
    }
    ShaderV2::ShaderScanner::DiagProgramRecord scan_rec{};
    const bool found_scan = ShaderV2::ShaderScanner::LookupDiagProgram(
        pgm_hash, u32(Shader::SwStage::Vertex), scan_rec);
    GplRuntimeStageDiag rt_diag{};
    const bool found_rt = LookupGplRuntimeStageDiag(
        pgm_hash, u32(Shader::SwStage::Vertex), rt_stage_state, rt_diag);
    const std::string msg = FormatGplPreRasterMissDiag(
        pgm_hash, rt_stage_state, pr_key, rt_subgroup_size, expected_ready_layout,
        found_scan ? &scan_rec : nullptr, found_rt ? &rt_diag : nullptr);
    std::fwrite(msg.data(), 1, msg.size(), stderr);
    std::fflush(stderr);
}

void ReportRuntimeGplFragmentMiss(u64 pgm_hash, u64 rt_stage_state,
                                  const GplFragmentShaderKey& fs_key,
                                  const GplFragmentShaderDesc& fs_desc, u32 active_mrt_mask,
                                  vk::PipelineLayout expected_ready_layout) {
    if (!BbToggle::GplMissDiagEnabled() ||
        !ShaderV2::ShaderScanner::HasCompletedPrecompile() ||
        ShaderV2::ShaderScanner::IsPrecompileInProgress()) {
        return;
    }
    std::size_t dedup = GplFragmentShaderKeyHash{}(fs_key);
    MixHash(dedup, pgm_hash);
    MixHash(dedup, 2ULL);
    {
        std::lock_guard lock{g_rt_diag_mutex};
        if (!g_logged_gpl_misses.insert(static_cast<u64>(dedup)).second) {
            return;
        }
    }
    ShaderV2::ShaderScanner::DiagProgramRecord scan_rec{};
    const bool found_scan = ShaderV2::ShaderScanner::LookupDiagProgram(
        pgm_hash, u32(Shader::SwStage::Fragment), scan_rec);
    GplRuntimeStageDiag rt_diag{};
    const bool found_rt = LookupGplRuntimeStageDiag(
        pgm_hash, u32(Shader::SwStage::Fragment), rt_stage_state, rt_diag);
    const std::string msg = FormatGplFragmentMissDiag(
        pgm_hash, rt_stage_state, fs_key, fs_desc, active_mrt_mask, expected_ready_layout,
        found_scan ? &scan_rec : nullptr, found_rt ? &rt_diag : nullptr);
    std::fwrite(msg.data(), 1, msg.size(), stderr);
    std::fflush(stderr);
}

} // namespace Vulkan
