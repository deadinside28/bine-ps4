// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `GplManager` (`VK_EXT_graphics_pipeline_library`) over
// `BineGpuRenderApi`.

#include "render/pipeline_gpl.h"

#include <atomic>
#include <mutex>

#include "common/assert.h"
#include "render/driver_pcache.h"
#include "render/game_vk_state.h"
#include "render/render_abi_loader.h"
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
    if (BbToggle::GplFsDynamicSpec() || !out.has_spec_constants) {
        out.color_spec_hash = 0;
        out.has_spec_constants = false;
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
    : instance_{instance_arg}, retain_lto_{bb_env_off("BB_GPL_LTO") == 0} {
    g_eds3_device_supported.store(instance_arg.IsGplEds3Supported(), std::memory_order_relaxed);
    BineGpuGplConfig cfg{};
    bine_gpu_gpl_config_init(&cfg);
    cfg.retain_lto = retain_lto_ ? 1u : 0u;
    cfg.statics_ext_enabled =
        (GameVkDirect::StaticsExtEnabled() ? BINE_GPU_GPL_CONFIG_STATICS_EXT : 0u) |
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
    static const bool enabled = bb_gpl_precompile_enabled() != 0;
    return enabled;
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
    return vk::Pipeline{reinterpret_cast<VkPipeline>(raw)};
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

} // namespace Vulkan
