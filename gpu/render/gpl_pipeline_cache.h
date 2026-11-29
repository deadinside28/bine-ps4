// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: self-learning disk cache of observed full GPL pipeline states
// (`user/cache/<serial>/gpl_pipelines.bin`). Records (VI, PreRaster, FS, FO) keys and
// non-key descriptors on runtime misses so startup precompilation can LTO-link them
// in parallel before gameplay.
#pragma once

#include <array>
#include <filesystem>
#include <mutex>
#include <unordered_set>
#include <vector>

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

/// Thread-safe, deduplicating disk cache of observed full GPL pipeline states.
class GplPipelineStateCache {
public:
    GplPipelineStateCache() = default;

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
    static GplFullPipelineKey MakeDedupKey(const GplPipelineStateEntry& entry) noexcept;

    mutable std::mutex mutex_;
    mutable std::mutex save_mutex_;
    std::vector<GplPipelineStateEntry> entries_;
    std::unordered_set<GplFullPipelineKey, GplFullPipelineKeyHash> seen_;
    u64 generation_ = 0;
    bool dirty_ = false;
};

} // namespace Vulkan
