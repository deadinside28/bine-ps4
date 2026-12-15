// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: compact disk cache of precompiled GPL stage SPIR-V binaries
// (`user/cache/<serial>/gpl_spirv_cache.bin`). Eliminates Startup ScanGame + V2FrontEndCache +
// EmitSpirv on warm starts when the game directory stamp and translator/Ready keys match.
#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <shared_mutex>
#include <span>
#include <unordered_map>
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

/// Zero-copy view into an indexed `gpl_spirv_cache.bin` entry.
struct GplSpirvEntryRef {
    u8 stage = GplSpirvCacheEntry::StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, GplMaxSpecConstants> spec_values{};
    std::span<const u32> spirv{};
};

/// Offset-indexed / mmap reader for `gpl_spirv_cache.bin` (and optional `gpl_spirv_runtime.bin`).
/// Keeps only a compact metadata index in heap RAM (~1-2 MiB) instead of loading all SPIR-V
/// payloads into memory. Thread-safe for concurrent O(1) lookups.
class GplSpirvIndexedCache {
public:
    GplSpirvIndexedCache() = default;
    ~GplSpirvIndexedCache();

    GplSpirvIndexedCache(const GplSpirvIndexedCache&) = delete;
    GplSpirvIndexedCache& operator=(const GplSpirvIndexedCache&) = delete;

    [[nodiscard]] static GplSpirvIndexedCache& Global();

    [[nodiscard]] bool Open(const std::filesystem::path& path, const GplStateCacheKey& expected_key,
                            bool use_mmap = true);
    [[nodiscard]] bool AppendFile(const std::filesystem::path& path,
                                  const GplStateCacheKey& expected_key, bool use_mmap = true);
    void Close() noexcept;

    [[nodiscard]] bool IsOpen() const noexcept;
    [[nodiscard]] bool IsMapped() const noexcept;
    [[nodiscard]] size_t EntryCount() const noexcept;

    void SetDriverWarmed(bool warmed) noexcept;
    [[nodiscard]] bool IsDriverWarmed() const noexcept;

    [[nodiscard]] bool HasWarmedPreRaster(u64 pgm_hash, u64 stage_state_hash,
                                          u32 subgroup_size) const noexcept;
    [[nodiscard]] bool HasWarmedFragmentShader(
        u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size, bool sample_shading_enable,
        bool has_spec_constants,
        const std::array<u32, GplMaxSpecConstants>* spec_values = nullptr) const noexcept;

    [[nodiscard]] bool Lookup(u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                              GplSpirvEntryRef& out_ref, std::vector<u32>& scratch_spirv) const;

    [[nodiscard]] bool ReadAt(size_t index, GplSpirvEntryRef& out_ref,
                              std::vector<u32>& scratch_spirv) const;

private:
    struct MappedFile {
        int fd = -1;
        std::filesystem::path path{};
        const u8* mapped_ptr = nullptr;
        size_t mapped_size = 0;
        u64 file_size = 0;
    };

    static constexpr u32 kNoNext = ~0u;

    struct IndexedRecord {
        u64 pgm_hash = 0;
        u64 stage_state_hash = 0;
        u64 spirv_offset = 0;
        u32 spirv_bytes = 0;
        u32 subgroup_size = 64;
        u32 next_same_key = kNoNext;
        u16 file_index = 0;
        u8 stage = 0;
        u8 sample_shading_enable = 0;
        u8 has_spec_constants = 0;
        u8 spec_count = 0;
        std::array<u32, GplMaxSpecConstants> spec_values{};
    };

    struct LookupKey {
        u64 pgm_hash = 0;
        u64 stage_state_hash = 0;
        u32 subgroup_size = 0;
        u8 stage = 0;

        bool operator==(const LookupKey&) const noexcept = default;
    };

    struct LookupKeyHash {
        size_t operator()(const LookupKey& k) const noexcept {
            u64 h = k.pgm_hash;
            h ^= k.stage_state_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= (u64(k.subgroup_size) << 8) | k.stage;
            return static_cast<size_t>(h);
        }
    };

    bool AppendFileLocked(const std::filesystem::path& path, const GplStateCacheKey& expected_key,
                          bool use_mmap);
    bool ReadAtLocked(size_t index, GplSpirvEntryRef& out_ref,
                      std::vector<u32>& scratch_spirv) const;
    static bool ReadBytesAt(const MappedFile& file, u64 offset, void* dst, size_t size) noexcept;
    static void CloseFile(MappedFile& file) noexcept;

    mutable std::shared_mutex mutex_{};
    bool open_ = false;
    bool driver_warmed_ = false;
    std::vector<MappedFile> files_{};
    std::vector<IndexedRecord> records_{};
    std::unordered_map<LookupKey, size_t, LookupKeyHash> index_{};
};

} // namespace Vulkan::ShaderV2
