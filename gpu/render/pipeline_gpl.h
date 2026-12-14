// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for
// `VK_EXT_graphics_pipeline_library` (`GplManager`).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

#include <bine/gpu_render_abi.h>
#include <tsl/robin_map.h>

#include "common/types.h"
#include "render/gpl_cache_key.h"
#include "render/shader_scanner.h"
#include "shader/v2/spirv/spirv.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

struct GplVertexInputKey {
    vk::PrimitiveTopology topology = vk::PrimitiveTopology::eTriangleList;
    bool primitive_restart_enable = false;
    bool vertex_input_dynamic_state = true;
    bool dynamic_topology = false;

    bool operator==(const GplVertexInputKey&) const = default;
};

struct GplVertexInputKeyHash {
    std::size_t operator()(const GplVertexInputKey& key) const noexcept;
};

struct GplPreRasterKey {
    u64 vs_hash = 0;
    u64 gs_hash = 0;
    u64 tcs_hash = 0;
    u64 tes_hash = 0;
    vk::PipelineLayout layout{};
    vk::PolygonMode polygon_mode = vk::PolygonMode::eFill;
    vk::ProvokingVertexModeEXT provoking_vertex = vk::ProvokingVertexModeEXT::eFirstVertex;
    u32 patch_control_points = 0;
    bool negative_one_to_one = false;
    bool depth_clip_enable = true;
    bool depth_clamp_enable = false;

    bool operator==(const GplPreRasterKey&) const = default;
};

struct GplPreRasterKeyHash {
    std::size_t operator()(const GplPreRasterKey& key) const noexcept;
};

inline void NormalizePreRasterKeyEds3(GplPreRasterKey& key) noexcept {
    key.polygon_mode = vk::PolygonMode::eFill;
    key.provoking_vertex = vk::ProvokingVertexModeEXT::eFirstVertex;
    key.negative_one_to_one = false;
    key.depth_clip_enable = true;
    key.depth_clamp_enable = false;
}

struct GplPreRasterDesc {
    vk::ShaderModule vs_module{};
    vk::ShaderModule gs_module{};
    vk::ShaderModule tcs_module{};
    vk::ShaderModule tes_module{};
    std::optional<u32> vs_subgroup_size = std::nullopt;
    std::optional<u32> gs_subgroup_size = std::nullopt;
    std::optional<u32> tcs_subgroup_size = std::nullopt;
    std::optional<u32> tes_subgroup_size = std::nullopt;
};

struct GplFragmentShaderKey {
    u64 fs_hash = 0;
    u64 color_spec_hash = 0;
    vk::PipelineLayout layout{};
    vk::SampleCountFlagBits rasterization_samples = vk::SampleCountFlagBits::e1;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;

    bool operator==(const GplFragmentShaderKey&) const = default;
};

struct GplFragmentShaderKeyHash {
    std::size_t operator()(const GplFragmentShaderKey& key) const noexcept;
};

struct GplFragmentShaderDesc {
    vk::ShaderModule fs_module{};
    std::optional<u32> fs_subgroup_size = std::nullopt;
    std::array<u32, ShaderV2::GplMaxSpecConstants> spec_values{};
};

struct GplFragmentOutputKey {
    u32 num_color_attachments = 0;
    std::array<vk::Format, ShaderV2::GplMaxColorAttachments> color_formats{};
    vk::Format depth_format = vk::Format::eUndefined;
    vk::Format stencil_format = vk::Format::eUndefined;
    vk::SampleCountFlagBits rasterization_samples = vk::SampleCountFlagBits::e1;
    bool sample_shading_enable = false;
    u64 blend_hash = 0;

    bool operator==(const GplFragmentOutputKey&) const = default;
};

struct GplFragmentOutputKeyHash {
    std::size_t operator()(const GplFragmentOutputKey& key) const noexcept;
};

struct GplFullPipelineKey {
    GplVertexInputKey vi{};
    GplPreRasterKey pr{};
    GplFragmentShaderKey fs{};
    GplFragmentOutputKey fo{};

    bool operator==(const GplFullPipelineKey&) const = default;
};

struct GplFullPipelineKeyHash {
    std::size_t operator()(const GplFullPipelineKey& key) const noexcept;
};

struct GplFragmentOutputDesc {
    std::array<vk::PipelineColorBlendAttachmentState, ShaderV2::GplMaxColorAttachments>
        blend_attachments{};
    bool logic_op_enable = false;
    vk::LogicOp logic_op = vk::LogicOp::eCopy;
    std::array<vk::SampleCountFlagBits, ShaderV2::GplMaxColorAttachments> color_samples{};
    vk::SampleCountFlagBits depth_samples = vk::SampleCountFlagBits::e1;
    bool mixed_depth_samples = false;
};

struct GplStats {
    u64 vertex_input_count = 0;
    u64 pre_raster_count = 0;
    u64 fragment_shader_count = 0;
    u64 fragment_output_count = 0;
    u64 hits = 0;
    u64 misses = 0;
    u64 pre_raster_hits = 0;
    u64 pre_raster_misses = 0;
    u64 fs_hits = 0;
    u64 fs_misses = 0;
    u64 fast_links = 0;
    u64 optimized_links = 0;
    u64 optimized_hits = 0;
    u64 fast_link_total_ns = 0;
    u64 optimized_link_total_ns = 0;

    [[nodiscard]] double AvgFastLinkUs() const noexcept {
        return fast_links > 0 ? (double(fast_link_total_ns) / double(fast_links)) / 1000.0 : 0.0;
    }

    [[nodiscard]] double AvgOptimizedLinkMs() const noexcept {
        return optimized_links > 0
                   ? (double(optimized_link_total_ns) / double(optimized_links)) / 1e6
                   : 0.0;
    }
};

class GplManager {
public:
    explicit GplManager(const Instance& instance);
    ~GplManager();

    GplManager(const GplManager&) = delete;
    GplManager& operator=(const GplManager&) = delete;

    [[nodiscard]] static bool IsEnabledByEnv() noexcept;
    [[nodiscard]] bool IsSupported() const noexcept;
    [[nodiscard]] bool IsEds3PreRasterEnabled() const noexcept;
    [[nodiscard]] static bool IsEds3PreRasterActive() noexcept;
    static void SetEds3DeviceSupportedForTest(bool supported) noexcept;
    [[nodiscard]] bool RetainsLtoInfo() const noexcept { return retain_lto_; }

    [[nodiscard]] static u64 HashColorSpecConstants(
        const std::array<u32, ShaderV2::GplMaxSpecConstants>& values) noexcept;

    [[nodiscard]] static u64 HashBlendState(const GplFragmentOutputDesc& desc,
                                            u32 num_color_attachments) noexcept;

    [[nodiscard]] vk::Pipeline GetOrCreateVertexInput(const GplVertexInputKey& key,
                                                      vk::PipelineCache cache = {},
                                                      bool* out_miss = nullptr);

    [[nodiscard]] vk::Pipeline GetOrCreatePreRaster(const GplPreRasterKey& key,
                                                    const GplPreRasterDesc& desc,
                                                    vk::PipelineCache cache = {},
                                                    bool* out_miss = nullptr);

    [[nodiscard]] vk::Pipeline GetOrCreateFragmentShader(const GplFragmentShaderKey& key,
                                                         const GplFragmentShaderDesc& desc,
                                                         vk::PipelineCache cache = {},
                                                         bool* out_miss = nullptr);

    /// Fossilize-style warm-and-destroy: builds the stage library `VkPipeline` through `cache`
    /// so the driver compiles and caches it in `DriverPcache` / `MESA_SHADER_CACHE`, then
    /// immediately destroys the `VkPipeline` without retaining it in `GplManager`.
    [[nodiscard]] bool WarmPreRasterAndDestroy(const GplPreRasterKey& key,
                                               const GplPreRasterDesc& desc,
                                               vk::PipelineCache cache = {});
    [[nodiscard]] bool WarmFragmentShaderAndDestroy(const GplFragmentShaderKey& key,
                                                    const GplFragmentShaderDesc& desc,
                                                    vk::PipelineCache cache = {});

    void SetFossilizeWarmMode(bool enabled) noexcept {
        fossilize_warm_mode_.store(enabled, std::memory_order_release);
    }
    [[nodiscard]] bool IsFossilizeWarmMode() const noexcept {
        return fossilize_warm_mode_.load(std::memory_order_acquire);
    }

    [[nodiscard]] vk::Pipeline GetOrCreateFragmentOutput(const GplFragmentOutputKey& key,
                                                         const GplFragmentOutputDesc& desc,
                                                         vk::PipelineCache cache = {},
                                                         bool* out_miss = nullptr);

    [[nodiscard]] vk::UniquePipeline LinkFast(vk::Pipeline vi, vk::Pipeline pre_raster,
                                              vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                              vk::PipelineLayout layout,
                                              vk::PipelineCache cache = {});

    [[nodiscard]] vk::UniquePipeline LinkOptimized(vk::Pipeline vi, vk::Pipeline pre_raster,
                                                   vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                                   vk::PipelineLayout layout,
                                                   vk::PipelineCache cache = {});

    [[nodiscard]] bool HasPreRaster(const GplPreRasterKey& key) const;
    [[nodiscard]] bool HasFragmentShader(const GplFragmentShaderKey& key) const;

    [[nodiscard]] std::shared_ptr<vk::UniquePipeline> FindOptimized(
        const GplFullPipelineKey& key) const;

    void StoreOptimized(const GplFullPipelineKey& key, std::shared_ptr<vk::UniquePipeline> pipe);

    void EnqueueLtoTask(std::function<void()> task);

    void RetirePipeline(vk::UniquePipeline pipe, u64 retire_frame);
    void DrainRetired(u64 current_frame);
    void Shutdown();

    [[nodiscard]] GplStats GetStats() const noexcept;

private:
    static constexpr std::size_t NumShards = 16;

    template <typename Key, typename Hash, typename Value>
    struct ValueShard {
        mutable std::shared_mutex mutex;
        tsl::robin_map<Key, Value, Hash> map;
    };

    const Instance& instance_;
    bool retain_lto_ = false;
    std::atomic<bool> fossilize_warm_mode_{false};
    BineGpuGplManagerHandle handle_{nullptr};
    std::array<ValueShard<GplFullPipelineKey, GplFullPipelineKeyHash,
                          std::shared_ptr<vk::UniquePipeline>>,
               NumShards>
        opt_shards_;
    std::array<ValueShard<GplPreRasterKey, GplPreRasterKeyHash, u8>, NumShards> pr_known_shards_;
    std::array<ValueShard<GplFragmentShaderKey, GplFragmentShaderKeyHash, u8>, NumShards>
        fs_known_shards_;
};

struct GplRuntimeStageDiag {
    bool valid = false;
    bool ready = false;
    bool pulled = false;
    bool needs_buffer_offsets = false;
    u32 sw_stage = 0;
    u32 subgroup_size = 64;
    u32 num_buffers = 0;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u64 buffer_formats_state = 0;
    u64 table_formats_state = 0;
    GcnV2::Spirv::FloatModes float_modes{};
    GcnV2::Spirv::ReadyInfo ready_info{};
    std::optional<GcnV2::Spirv::VertexStageInfo> vertex_info;
    std::optional<GcnV2::Spirv::FragmentStageInfo> fragment_info;
};

void RecordGplRuntimeStageDiag(GplRuntimeStageDiag entry);
[[nodiscard]] bool LookupGplRuntimeStageDiag(u64 pgm_hash, u32 sw_stage, u64 stage_state_hash,
                                             GplRuntimeStageDiag& out);
[[nodiscard]] std::string FormatGplPreRasterMissDiag(
    u64 pgm_hash, u64 rt_stage_state, const GplPreRasterKey& pr_key,
    std::optional<u32> rt_subgroup_size, vk::PipelineLayout expected_ready_layout,
    const ShaderV2::ShaderScanner::DiagProgramRecord* scan_rec,
    const GplRuntimeStageDiag* rt_diag);
[[nodiscard]] std::string FormatGplFragmentMissDiag(
    u64 pgm_hash, u64 rt_stage_state, const GplFragmentShaderKey& fs_key,
    const GplFragmentShaderDesc& fs_desc, u32 active_mrt_mask,
    vk::PipelineLayout expected_ready_layout,
    const ShaderV2::ShaderScanner::DiagProgramRecord* scan_rec,
    const GplRuntimeStageDiag* rt_diag);
void ReportRuntimeGplPreRasterMiss(u64 pgm_hash, u64 rt_stage_state,
                                   const GplPreRasterKey& pr_key,
                                   std::optional<u32> rt_subgroup_size,
                                   vk::PipelineLayout expected_ready_layout);
void ReportRuntimeGplFragmentMiss(u64 pgm_hash, u64 rt_stage_state,
                                  const GplFragmentShaderKey& fs_key,
                                  const GplFragmentShaderDesc& fs_desc, u32 active_mrt_mask,
                                  vk::PipelineLayout expected_ready_layout);

} // namespace Vulkan
