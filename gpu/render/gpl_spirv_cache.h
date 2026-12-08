// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: compact disk cache of precompiled GPL stage SPIR-V binaries
// (`user/cache/<serial>/gpl_spirv_cache.bin`). Eliminates Startup ScanGame + V2FrontEndCache +
// EmitSpirv on warm starts when the game directory stamp and translator/Ready keys match.
#pragma once

#include <array>
#include <filesystem>
#include <vector>

#include "common/types.h"
#include "render/gpl_cache_key.h"

namespace Vulkan::ShaderV2 {

/// Cached SPIR-V payload for a single GPL stage library (PreRaster VS, FragmentShader PS, or Compute CS).
struct GplSpirvCacheEntry {
    static constexpr u8 StageFragment = 0;
    static constexpr u8 StageVertex = 1;
    static constexpr u8 StageCompute = 2;

    u8 stage = StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, GplMaxSpecConstants> spec_values{};
    std::vector<u32> spirv;
};

class GplSpirvCache {
public:
    /// Default path: `user/cache/<serial>/gpl_spirv_cache.bin`.
    [[nodiscard]] static std::filesystem::path DefaultPath();

    /// Default path of the small runtime delta: `user/cache/<serial>/gpl_spirv_runtime.bin`.
    /// The game's own Ready compilation writes here the exact stage states of the full
    /// pipelines it records, so the next start can LTO-link them without rescanning the game.
    [[nodiscard]] static std::filesystem::path DefaultRuntimePath();

    /// Thread-safe: remembers a Ready VS/FS module the game compiled for `stage_state_hash`.
    /// Empty SPIR-V, non-VS/FS stages and duplicates are ignored.
    static void RecordRuntimeEntry(GplSpirvCacheEntry entry);

    /// Whether the runtime delta has entries not yet written to disk.
    [[nodiscard]] static bool RuntimeDirty();

    /// Atomically writes the accumulated runtime entries to `path` (same format as the main
    /// cache). Returns true when nothing was dirty or the write succeeded.
    static bool SaveRuntimeIfDirty(const std::filesystem::path& path,
                                   const GplStateCacheKey& key);

    /// Number of runtime entries held in memory (diagnostics).
    [[nodiscard]] static size_t RuntimeCount();

    /// Fast O(1) header-only validation (< 1 ms) to check whether `path` is a valid warm cache
    /// for `expected_key` without reading the SPIR-V payload.
    [[nodiscard]] static bool IsHeaderValid(const std::filesystem::path& path,
                                            const GplStateCacheKey& expected_key);

    /// Loads and validates `gpl_spirv_cache.bin` into `out_entries`. Clears `out_entries` and
    /// returns false if missing, corrupt, or header-mismatched.
    [[nodiscard]] static bool Load(const std::filesystem::path& path,
                                   const GplStateCacheKey& expected_key,
                                   std::vector<GplSpirvCacheEntry>& out_entries);

    /// Atomically writes `entries` (deduplicated) to `path` via a temporary file + rename.
    static bool Save(const std::filesystem::path& path, const GplStateCacheKey& key,
                     const std::vector<GplSpirvCacheEntry>& entries);
};

} // namespace Vulkan::ShaderV2
