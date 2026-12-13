// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `GplPipelineStateCache` over `BineGpuRenderApi`.

#include "render/gpl_pipeline_cache.h"

#include <string>

#include "common/elf_info.h"
#include "common/path_util.h"
#include "render/game_vk_state.h"
#include "render/pipeline_gpl.h"
#include "render/render_abi_loader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {

namespace {

[[nodiscard]] std::string PathToUtf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] BineGpuGplCacheKey ToAbiCacheKey(const ShaderV2::GplStateCacheKey& key) noexcept {
    BineGpuGplCacheKey abi{};
    bine_gpu_gpl_cache_key_init(&abi);
    abi.v2_module_version = key.v2_module_version;
    abi.header_flags =
        (GameVkDirect::DynamicTopologyEnabled() ? BINE_GPU_GPL_CACHE_FLAG_DYNAMIC_TOPOLOGY : 0u) |
        (GplManager::IsEds3PreRasterActive() ? BINE_GPU_GPL_CACHE_FLAG_EDS3_PRE_RASTER : 0u) |
        (BbToggle::GplFsDynamicSpec() ? BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC : 0u);
    abi.translator_hash = key.translator_hash;
    abi.ready_flags = key.ready_flags;
    abi.game_scan_fingerprint = key.game_scan_fingerprint;
    return abi;
}

[[nodiscard]] BineGpuGplPipelineStateEntry ToAbiStateEntry(
    const GplPipelineStateEntry& e) noexcept {
    BineGpuGplPipelineStateEntry out{};
    bine_gpu_gpl_pipeline_state_entry_init(&out);

    out.vi_key.topology = static_cast<uint32_t>(e.vi_key.topology);
    out.vi_key.primitive_restart_enable = e.vi_key.primitive_restart_enable ? 1u : 0u;
    out.vi_key.vertex_input_dynamic_state = e.vi_key.vertex_input_dynamic_state ? 1u : 0u;
    out.vi_key.dynamic_topology = e.vi_key.dynamic_topology ? 1u : 0u;

    out.pr_key.vs_hash = e.pr_key.vs_hash;
    out.pr_key.gs_hash = e.pr_key.gs_hash;
    out.pr_key.tcs_hash = e.pr_key.tcs_hash;
    out.pr_key.tes_hash = e.pr_key.tes_hash;
    out.pr_key.layout = nullptr;
    out.pr_key.polygon_mode = static_cast<uint32_t>(e.pr_key.polygon_mode);
    out.pr_key.provoking_vertex = static_cast<uint32_t>(e.pr_key.provoking_vertex);
    out.pr_key.patch_control_points = e.pr_key.patch_control_points;
    out.pr_key.negative_one_to_one = e.pr_key.negative_one_to_one ? 1u : 0u;
    out.pr_key.depth_clip_enable = e.pr_key.depth_clip_enable ? 1u : 0u;
    out.pr_key.depth_clamp_enable = e.pr_key.depth_clamp_enable ? 1u : 0u;
    if (GplManager::IsEds3PreRasterActive()) {
        bine_gpu_gpl_pre_raster_key_normalize_eds3(&out.pr_key);
    }

    out.vs_pgm_hash = e.vs_pgm_hash;
    out.vs_stage_state_hash = e.vs_stage_state_hash;
    out.vs_subgroup_size = e.vs_subgroup_size;
    out.fs_subgroup_size = e.fs_subgroup_size;

    const bool use_fs_spec = !BbToggle::GplFsDynamicSpec() && e.fs_key.has_spec_constants;
    out.fs_key.fs_hash = e.fs_key.fs_hash;
    out.fs_key.color_spec_hash = use_fs_spec ? e.fs_key.color_spec_hash : 0ull;
    out.fs_key.layout = nullptr;
    out.fs_key.rasterization_samples = static_cast<uint32_t>(e.fs_key.rasterization_samples);
    out.fs_key.sample_shading_enable = e.fs_key.sample_shading_enable ? 1u : 0u;
    out.fs_key.has_spec_constants = use_fs_spec ? 1u : 0u;

    out.fs_pgm_hash = e.fs_pgm_hash;
    out.fs_stage_state_hash = e.fs_stage_state_hash;
    if (use_fs_spec) {
        for (u32 i = 0; i < ShaderV2::GplMaxSpecConstants; ++i) {
            out.fs_spec_values[i] = e.fs_spec_values[i];
        }
    }

    out.fo_key.num_color_attachments = e.fo_key.num_color_attachments;
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        out.fo_key.color_formats[i] = static_cast<uint32_t>(e.fo_key.color_formats[i]);
    }
    out.fo_key.depth_format = static_cast<uint32_t>(e.fo_key.depth_format);
    out.fo_key.stencil_format = static_cast<uint32_t>(e.fo_key.stencil_format);
    out.fo_key.rasterization_samples = static_cast<uint32_t>(e.fo_key.rasterization_samples);
    out.fo_key.sample_shading_enable = e.fo_key.sample_shading_enable ? 1u : 0u;
    out.fo_key.blend_hash = e.fo_key.blend_hash;

    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        const auto& b = e.fo_desc.blend_attachments[i];
        out.fo_desc.blend_attachments[i] = BineGpuGplBlendAttachment{
            .blend_enable = b.blendEnable ? 1u : 0u,
            .src_color_blend_factor = static_cast<uint32_t>(b.srcColorBlendFactor),
            .dst_color_blend_factor = static_cast<uint32_t>(b.dstColorBlendFactor),
            .color_blend_op = static_cast<uint32_t>(b.colorBlendOp),
            .src_alpha_blend_factor = static_cast<uint32_t>(b.srcAlphaBlendFactor),
            .dst_alpha_blend_factor = static_cast<uint32_t>(b.dstAlphaBlendFactor),
            .alpha_blend_op = static_cast<uint32_t>(b.alphaBlendOp),
            .color_write_mask = static_cast<uint32_t>(b.colorWriteMask),
        };
        out.fo_desc.color_samples[i] = static_cast<uint32_t>(e.fo_desc.color_samples[i]);
    }
    out.fo_desc.depth_samples = static_cast<uint32_t>(e.fo_desc.depth_samples);
    out.fo_desc.logic_op = static_cast<uint32_t>(e.fo_desc.logic_op);
    out.fo_desc.logic_op_enable = e.fo_desc.logic_op_enable ? 1u : 0u;
    out.fo_desc.mixed_depth_samples = e.fo_desc.mixed_depth_samples ? 1u : 0u;
    return out;
}

[[nodiscard]] GplPipelineStateEntry FromAbiStateEntry(
    const BineGpuGplPipelineStateEntry& e) noexcept {
    GplPipelineStateEntry out{};
    out.vi_key.topology = static_cast<vk::PrimitiveTopology>(e.vi_key.topology);
    out.vi_key.primitive_restart_enable = e.vi_key.primitive_restart_enable != 0u;
    out.vi_key.vertex_input_dynamic_state = e.vi_key.vertex_input_dynamic_state != 0u;
    out.vi_key.dynamic_topology = e.vi_key.dynamic_topology != 0u;

    out.pr_key.vs_hash = e.pr_key.vs_hash;
    out.pr_key.gs_hash = e.pr_key.gs_hash;
    out.pr_key.tcs_hash = e.pr_key.tcs_hash;
    out.pr_key.tes_hash = e.pr_key.tes_hash;
    out.pr_key.polygon_mode = static_cast<vk::PolygonMode>(e.pr_key.polygon_mode);
    out.pr_key.provoking_vertex = static_cast<vk::ProvokingVertexModeEXT>(e.pr_key.provoking_vertex);
    out.pr_key.patch_control_points = e.pr_key.patch_control_points;
    out.pr_key.negative_one_to_one = e.pr_key.negative_one_to_one != 0u;
    out.pr_key.depth_clip_enable = e.pr_key.depth_clip_enable != 0u;
    out.pr_key.depth_clamp_enable = e.pr_key.depth_clamp_enable != 0u;

    out.vs_pgm_hash = e.vs_pgm_hash;
    out.vs_stage_state_hash = e.vs_stage_state_hash;
    out.vs_subgroup_size = e.vs_subgroup_size;
    out.fs_subgroup_size = e.fs_subgroup_size;

    const bool use_fs_spec = !BbToggle::GplFsDynamicSpec() && (e.fs_key.has_spec_constants != 0u);
    out.fs_key.fs_hash = e.fs_key.fs_hash;
    out.fs_key.color_spec_hash = use_fs_spec ? e.fs_key.color_spec_hash : 0ull;
    out.fs_key.rasterization_samples =
        static_cast<vk::SampleCountFlagBits>(e.fs_key.rasterization_samples);
    out.fs_key.sample_shading_enable = e.fs_key.sample_shading_enable != 0u;
    out.fs_key.has_spec_constants = use_fs_spec;

    out.fs_pgm_hash = e.fs_pgm_hash;
    out.fs_stage_state_hash = e.fs_stage_state_hash;
    if (use_fs_spec) {
        for (u32 i = 0; i < ShaderV2::GplMaxSpecConstants; ++i) {
            out.fs_spec_values[i] = e.fs_spec_values[i];
        }
    }

    out.fo_key.num_color_attachments = e.fo_key.num_color_attachments;
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        out.fo_key.color_formats[i] = static_cast<vk::Format>(e.fo_key.color_formats[i]);
    }
    out.fo_key.depth_format = static_cast<vk::Format>(e.fo_key.depth_format);
    out.fo_key.stencil_format = static_cast<vk::Format>(e.fo_key.stencil_format);
    out.fo_key.rasterization_samples =
        static_cast<vk::SampleCountFlagBits>(e.fo_key.rasterization_samples);
    out.fo_key.sample_shading_enable = e.fo_key.sample_shading_enable != 0u;
    out.fo_key.blend_hash = e.fo_key.blend_hash;

    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        const auto& b = e.fo_desc.blend_attachments[i];
        out.fo_desc.blend_attachments[i] = vk::PipelineColorBlendAttachmentState{
            .blendEnable = b.blend_enable != 0u,
            .srcColorBlendFactor = static_cast<vk::BlendFactor>(b.src_color_blend_factor),
            .dstColorBlendFactor = static_cast<vk::BlendFactor>(b.dst_color_blend_factor),
            .colorBlendOp = static_cast<vk::BlendOp>(b.color_blend_op),
            .srcAlphaBlendFactor = static_cast<vk::BlendFactor>(b.src_alpha_blend_factor),
            .dstAlphaBlendFactor = static_cast<vk::BlendFactor>(b.dst_alpha_blend_factor),
            .alphaBlendOp = static_cast<vk::BlendOp>(b.alpha_blend_op),
            .colorWriteMask = static_cast<vk::ColorComponentFlags>(b.color_write_mask),
        };
        out.fo_desc.color_samples[i] =
            static_cast<vk::SampleCountFlagBits>(e.fo_desc.color_samples[i]);
    }
    out.fo_desc.depth_samples = static_cast<vk::SampleCountFlagBits>(e.fo_desc.depth_samples);
    out.fo_desc.logic_op = static_cast<vk::LogicOp>(e.fo_desc.logic_op);
    out.fo_desc.logic_op_enable = e.fo_desc.logic_op_enable != 0u;
    out.fo_desc.mixed_depth_samples = e.fo_desc.mixed_depth_samples != 0u;
    return out;
}

void VisitStateEntryTrampoline(void* user_data, const BineGpuGplPipelineStateEntry* entry) noexcept {
    try {
        auto* vec = static_cast<std::vector<GplPipelineStateEntry>*>(user_data);
        if (vec != nullptr && entry != nullptr) {
            vec->push_back(FromAbiStateEntry(*entry));
        }
    } catch (...) {
    }
}

} // namespace

GplPipelineStateCache::GplPipelineStateCache()
    : handle_{RenderAbi::RequireRenderApi()->gpl_pipeline_cache_create()}, owns_{true} {}

GplPipelineStateCache::GplPipelineStateCache(BineGpuGplPipelineCacheHandle borrowed,
                                             BorrowTag) noexcept
    : handle_{borrowed}, owns_{false} {}

GplPipelineStateCache::~GplPipelineStateCache() {
    if (owns_ && handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->gpl_pipeline_cache_destroy(handle_);
        handle_ = nullptr;
    }
}

GplPipelineStateCache& GplPipelineStateCache::Global() {
    static GplPipelineStateCache instance{
        RenderAbi::RequireRenderApi()->gpl_pipeline_cache_global(), BorrowTag{}};
    return instance;
}

std::filesystem::path GplPipelineStateCache::DefaultPath() {
    return Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
           std::filesystem::path{Common::ElfInfo::Instance().GameSerial()} / "gpl_pipelines.bin";
}

bool GplPipelineStateCache::Load(const std::filesystem::path& path,
                                 const ShaderV2::GplStateCacheKey& expected_key) {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(expected_key);
    return RenderAbi::RequireRenderApi()->gpl_pipeline_cache_load(handle_, u8.c_str(), &abi_key) !=
           0;
}

bool GplPipelineStateCache::Save(const std::filesystem::path& path,
                                 const ShaderV2::GplStateCacheKey& key) const {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(key);
    return RenderAbi::RequireRenderApi()->gpl_pipeline_cache_save(handle_, u8.c_str(), &abi_key) !=
           0;
}

bool GplPipelineStateCache::SaveIfDirty(const std::filesystem::path& path,
                                        const ShaderV2::GplStateCacheKey& key) {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(key);
    return RenderAbi::RequireRenderApi()->gpl_pipeline_cache_save_if_dirty(handle_, u8.c_str(),
                                                                           &abi_key) != 0;
}

bool GplPipelineStateCache::RecordPipeline(GplPipelineStateEntry entry) {
    const BineGpuGplPipelineStateEntry abi_entry = ToAbiStateEntry(entry);
    return RenderAbi::RequireRenderApi()->gpl_pipeline_cache_record(handle_, &abi_entry) != 0;
}

std::vector<GplPipelineStateEntry> GplPipelineStateCache::AllEntries() const {
    std::vector<GplPipelineStateEntry> out;
    const uint64_t n = RenderAbi::RequireRenderApi()->gpl_pipeline_cache_count(handle_);
    if (n != 0ull) {
        out.reserve(static_cast<std::size_t>(n));
    }
    RenderAbi::RequireRenderApi()->gpl_pipeline_cache_for_each(handle_, &VisitStateEntryTrampoline,
                                                               &out);
    return out;
}

size_t GplPipelineStateCache::Count() const {
    return static_cast<size_t>(RenderAbi::RequireRenderApi()->gpl_pipeline_cache_count(handle_));
}

bool GplPipelineStateCache::IsDirty() const {
    return RenderAbi::RequireRenderApi()->gpl_pipeline_cache_is_dirty(handle_) != 0;
}

void GplPipelineStateCache::Clear() {
    RenderAbi::RequireRenderApi()->gpl_pipeline_cache_clear(handle_);
}

} // namespace Vulkan
