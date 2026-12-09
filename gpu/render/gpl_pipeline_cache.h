// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for
// `GplPipelineStateCache` (`user/cache/<serial>/gpl_pipelines.bin`).
#pragma once

#include <array>
#include <filesystem>
#include <vector>

#include <bine/gpu_render_abi.h>

#include "common/types.h"
#include "render/gpl_cache_key.h"
#include "render/pipeline_gpl.h"

namespace Vulkan {

struct GplPipelineStateEntry {
    GplVertexInputKey vi_key{};
    GplPreRasterKey pr_key{};
    u64 vs_pgm_hash = 0;
    u64 vs_stage_state_hash = 0;
    u32 vs_subgroup_size = 64;
    GplFragmentShaderKey fs_key{};
    u64 fs_pgm_hash = 0;
    u64 fs_stage_state_hash = 0;
    u32 fs_subgroup_size = 64;
    std::array<u32, ShaderV2::GplMaxSpecConstants> fs_spec_values{};
    GplFragmentOutputKey fo_key{};
    GplFragmentOutputDesc fo_desc{};
};

class GplPipelineStateCache {
public:
    struct BorrowTag {};

    GplPipelineStateCache();
    GplPipelineStateCache(BineGpuGplPipelineCacheHandle borrowed, BorrowTag) noexcept;
    ~GplPipelineStateCache();

    GplPipelineStateCache(const GplPipelineStateCache&) = delete;
    GplPipelineStateCache& operator=(const GplPipelineStateCache&) = delete;

    [[nodiscard]] static GplPipelineStateCache& Global();
    [[nodiscard]] static std::filesystem::path DefaultPath();

    bool Load(const std::filesystem::path& path, const ShaderV2::GplStateCacheKey& expected_key);
    bool Save(const std::filesystem::path& path, const ShaderV2::GplStateCacheKey& key) const;
    bool SaveIfDirty(const std::filesystem::path& path, const ShaderV2::GplStateCacheKey& key);

    bool RecordPipeline(GplPipelineStateEntry entry);

    [[nodiscard]] std::vector<GplPipelineStateEntry> AllEntries() const;
    [[nodiscard]] size_t Count() const;
    [[nodiscard]] bool IsDirty() const;
    void Clear();

private:
    BineGpuGplPipelineCacheHandle handle_{nullptr};
    bool owns_{false};
};

} // namespace Vulkan
