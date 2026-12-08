// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/gpl_spirv_cache.h"

#include <cstring>
#include <iterator>
#include <mutex>
#include <system_error>
#include <unordered_set>

#include <fmt/format.h>
#include <xxhash.h>

#include "common/elf_info.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace Vulkan::ShaderV2 {

namespace {

constexpr u32 GplSpirvMagic = 0x56505347u; // "GSPV"
constexpr u32 GplSpirvFormatVersion = 1u;

#pragma pack(push, 1)
struct GplSpirvHeader {
    u32 magic = GplSpirvMagic;
    u32 version = GplSpirvFormatVersion;
    u32 v2_module_version = 0;
    u32 reserved = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_dir_stamp = 0;
    u32 entry_count = 0;
    u32 reserved2 = 0;
};

struct GplSpirvRecordHeader {
    u8 stage = 0;
    u8 sample_shading_enable = 0;
    u8 has_spec_constants = 0;
    u8 reserved = 0;
    u32 subgroup_size = 64;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 spirv_bytes = 0;
    u32 spec_count = 0;
};
#pragma pack(pop)
static_assert(sizeof(GplSpirvHeader) == 48);
static_assert(sizeof(GplSpirvRecordHeader) == 32);

bool HeaderMatches(const GplSpirvHeader& header, const GplStateCacheKey& expected_key) noexcept {
    if (header.magic != GplSpirvMagic || header.version != GplSpirvFormatVersion) {
        return false;
    }
    if (header.v2_module_version != expected_key.v2_module_version ||
        header.translator_hash != expected_key.translator_hash ||
        header.ready_flags != expected_key.ready_flags) {
        return false;
    }
    if (expected_key.game_scan_fingerprint != 0 &&
        header.game_dir_stamp != expected_key.game_scan_fingerprint) {
        return false;
    }
    return true;
}

struct SpirvDedupKey {
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u64 spec_hash = 0;
    u32 subgroup_size = 0;
    u8 stage = 0;
    u8 sample_shading_enable = 0;
    u8 has_spec_constants = 0;

    bool operator==(const SpirvDedupKey&) const noexcept = default;
};

struct SpirvDedupKeyHash {
    size_t operator()(const SpirvDedupKey& k) const noexcept {
        return static_cast<size_t>(XXH3_64bits(&k, sizeof(k)));
    }
};

SpirvDedupKey MakeSpirvDedupKey(const GplSpirvCacheEntry& e) noexcept {
    u64 spec_hash = 0;
    if (e.has_spec_constants) {
        spec_hash = XXH3_64bits(e.spec_values.data(), e.spec_values.size() * sizeof(u32));
    }
    return SpirvDedupKey{
        .pgm_hash = e.pgm_hash,
        .stage_state_hash = e.stage_state_hash,
        .spec_hash = spec_hash,
        .subgroup_size = e.subgroup_size,
        .stage = e.stage,
        .sample_shading_enable = u8(e.sample_shading_enable ? 1 : 0),
        .has_spec_constants = u8(e.has_spec_constants ? 1 : 0),
    };
}

} // namespace

std::filesystem::path GplSpirvCache::DefaultPath() {
    return Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
           std::filesystem::path{Common::ElfInfo::Instance().GameSerial()} /
           "gpl_spirv_cache.bin";
}

std::filesystem::path GplSpirvCache::DefaultRuntimePath() {
    std::filesystem::path path = DefaultPath();
    if (!path.empty()) {
        path.replace_filename("gpl_spirv_runtime.bin");
    }
    return path;
}

namespace {

struct RuntimeSpirvKey {
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 0;
    u8 stage = 0;

    bool operator==(const RuntimeSpirvKey&) const noexcept = default;
};

struct RuntimeSpirvKeyHash {
    size_t operator()(const RuntimeSpirvKey& k) const noexcept {
        u64 h = k.pgm_hash;
        h ^= k.stage_state_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (u64(k.subgroup_size) << 8) | k.stage;
        return static_cast<size_t>(h);
    }
};

// Small by design: the game compiles a few hundred Ready VS/FS states in a session, while the
// canonical cache holds thousands of translated programs.
constexpr size_t MaxRuntimeSpirvEntries = 32768;

struct RuntimeSpirvStore {
    std::mutex mutex;
    std::vector<GplSpirvCacheEntry> entries;
    std::unordered_set<RuntimeSpirvKey, RuntimeSpirvKeyHash> seen;
    u64 generation = 0;
    bool dirty = false;
};

RuntimeSpirvStore& RuntimeSpirv() {
    static RuntimeSpirvStore store;
    return store;
}

} // namespace

void GplSpirvCache::RecordRuntimeEntry(GplSpirvCacheEntry entry) {
    if (entry.spirv.empty() || entry.stage_state_hash == 0 ||
        (entry.stage != GplSpirvCacheEntry::StageFragment &&
         entry.stage != GplSpirvCacheEntry::StageVertex &&
         entry.stage != GplSpirvCacheEntry::StageCompute)) {
        return;
    }
    auto& store = RuntimeSpirv();
    const RuntimeSpirvKey key{entry.pgm_hash, entry.stage_state_hash, entry.subgroup_size,
                              entry.stage};
    std::lock_guard lock{store.mutex};
    if (store.entries.size() >= MaxRuntimeSpirvEntries ||
        !store.seen.insert(key).second) {
        return;
    }
    // The lookup ignores the spec constants; the full pipeline record carries them.
    entry.has_spec_constants = false;
    entry.sample_shading_enable = false;
    entry.spec_values = {};
    store.entries.push_back(std::move(entry));
    ++store.generation;
    store.dirty = true;
}

bool GplSpirvCache::RuntimeDirty() {
    auto& store = RuntimeSpirv();
    std::lock_guard lock{store.mutex};
    return store.dirty;
}

size_t GplSpirvCache::RuntimeCount() {
    auto& store = RuntimeSpirv();
    std::lock_guard lock{store.mutex};
    return store.entries.size();
}

bool GplSpirvCache::SaveRuntimeIfDirty(const std::filesystem::path& path,
                                       const GplStateCacheKey& key) {
    std::vector<GplSpirvCacheEntry> snapshot;
    u64 snapshot_generation = 0;
    {
        auto& store = RuntimeSpirv();
        std::lock_guard lock{store.mutex};
        if (!store.dirty) {
            return true;
        }
        snapshot = store.entries;
        snapshot_generation = store.generation;
    }
    // The in-memory store only holds modules this session compiled. A state seen in another
    // area earlier would be lost on overwrite, so keep the entries already on disk (a failed
    // Load means missing or key-mismatched: the session's own set is then the whole truth).
    std::vector<GplSpirvCacheEntry> disk_entries;
    if (Load(path, key, disk_entries) && !disk_entries.empty()) {
        disk_entries.insert(disk_entries.end(), std::make_move_iterator(snapshot.begin()),
                            std::make_move_iterator(snapshot.end()));
        snapshot = std::move(disk_entries);
    }
    if (!Save(path, key, snapshot)) {
        return false;
    }
    {
        auto& store = RuntimeSpirv();
        std::lock_guard lock{store.mutex};
        if (store.generation == snapshot_generation) {
            store.dirty = false;
        }
    }
    return true;
}

bool GplSpirvCache::IsHeaderValid(const std::filesystem::path& path,
                                  const GplStateCacheKey& expected_key) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen() || file.GetSize() < sizeof(GplSpirvHeader)) {
        return false;
    }
    GplSpirvHeader header{};
    if (file.ReadRaw<GplSpirvHeader>(&header, 1) != 1) {
        return false;
    }
    return HeaderMatches(header, expected_key);
}

bool GplSpirvCache::Load(const std::filesystem::path& path, const GplStateCacheKey& expected_key,
                         std::vector<GplSpirvCacheEntry>& out_entries) {
    out_entries.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return false;
    }
    const u64 file_size = file.GetSize();
    if (file_size < sizeof(GplSpirvHeader) || file_size > (2048ull << 20)) {
        LOG_WARNING(Render, "gpl_spirv_cache.bin: invalid size {} bytes, invalidating", file_size);
        return false;
    }

    std::vector<u8> bytes(static_cast<size_t>(file_size));
    if (file.Read(bytes) != bytes.size()) {
        LOG_WARNING(Render, "gpl_spirv_cache.bin: short read, invalidating");
        return false;
    }

    GplSpirvHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (!HeaderMatches(header, expected_key)) {
        LOG_INFO(Render, "gpl_spirv_cache.bin: header mismatch, invalidating");
        return false;
    }

    size_t offset = sizeof(GplSpirvHeader);
    out_entries.reserve(header.entry_count);
    for (u32 i = 0; i < header.entry_count; ++i) {
        if (offset + sizeof(GplSpirvRecordHeader) > bytes.size()) {
            LOG_WARNING(Render, "gpl_spirv_cache.bin: truncated record header, invalidating");
            out_entries.clear();
            return false;
        }
        GplSpirvRecordHeader rec{};
        std::memcpy(&rec, bytes.data() + offset, sizeof(rec));
        offset += sizeof(GplSpirvRecordHeader);

        if ((rec.stage != GplSpirvCacheEntry::StageFragment &&
             rec.stage != GplSpirvCacheEntry::StageVertex &&
             rec.stage != GplSpirvCacheEntry::StageCompute) ||
            rec.spirv_bytes == 0 || (rec.spirv_bytes % sizeof(u32)) != 0 ||
            rec.spec_count > GplMaxSpecConstants) {
            LOG_WARNING(Render, "gpl_spirv_cache.bin: invalid record metadata, invalidating");
            out_entries.clear();
            return false;
        }

        const size_t spec_bytes = static_cast<size_t>(rec.spec_count) * sizeof(u32);
        if (offset + spec_bytes + rec.spirv_bytes > bytes.size()) {
            LOG_WARNING(Render, "gpl_spirv_cache.bin: truncated record payload, invalidating");
            out_entries.clear();
            return false;
        }

        GplSpirvCacheEntry entry{};
        entry.stage = rec.stage;
        entry.sample_shading_enable = rec.sample_shading_enable != 0;
        entry.has_spec_constants = rec.has_spec_constants != 0;
        entry.subgroup_size = rec.subgroup_size;
        entry.pgm_hash = rec.pgm_hash;
        entry.stage_state_hash = rec.stage_state_hash;
        if (rec.spec_count > 0) {
            std::memcpy(entry.spec_values.data(), bytes.data() + offset, spec_bytes);
            offset += spec_bytes;
        }
        entry.spirv.resize(rec.spirv_bytes / sizeof(u32));
        std::memcpy(entry.spirv.data(), bytes.data() + offset, rec.spirv_bytes);
        offset += rec.spirv_bytes;
        out_entries.push_back(std::move(entry));
    }

    return true;
}

bool GplSpirvCache::Save(const std::filesystem::path& path, const GplStateCacheKey& key,
                         const std::vector<GplSpirvCacheEntry>& entries) {
    std::vector<const GplSpirvCacheEntry*> unique;
    unique.reserve(entries.size());
    std::unordered_set<SpirvDedupKey, SpirvDedupKeyHash> seen;
    seen.reserve(entries.size());
    size_t total_payload_bytes = 0;

    for (const auto& e : entries) {
        if (e.spirv.empty()) {
            continue;
        }
        if (seen.insert(MakeSpirvDedupKey(e)).second) {
            unique.push_back(&e);
            const size_t spec_count =
                e.has_spec_constants ? GplMaxSpecConstants : 0u;
            total_payload_bytes += sizeof(GplSpirvRecordHeader) +
                                   spec_count * sizeof(u32) +
                                   e.spirv.size() * sizeof(u32);
        }
    }

    std::vector<u8> buffer(sizeof(GplSpirvHeader) + total_payload_bytes);
    GplSpirvHeader header{};
    header.magic = GplSpirvMagic;
    header.version = GplSpirvFormatVersion;
    header.v2_module_version = key.v2_module_version;
    header.translator_hash = key.translator_hash;
    header.ready_flags = key.ready_flags;
    header.game_dir_stamp = key.game_scan_fingerprint;
    header.entry_count = static_cast<u32>(unique.size());
    std::memcpy(buffer.data(), &header, sizeof(header));

    size_t offset = sizeof(GplSpirvHeader);
    for (const GplSpirvCacheEntry* e : unique) {
        const u32 spec_count = e->has_spec_constants ? GplMaxSpecConstants : 0u;
        const u32 spirv_bytes = static_cast<u32>(e->spirv.size() * sizeof(u32));
        GplSpirvRecordHeader rec{};
        rec.stage = e->stage;
        rec.sample_shading_enable = e->sample_shading_enable ? 1u : 0u;
        rec.has_spec_constants = e->has_spec_constants ? 1u : 0u;
        rec.subgroup_size = e->subgroup_size;
        rec.pgm_hash = e->pgm_hash;
        rec.stage_state_hash = e->stage_state_hash;
        rec.spirv_bytes = spirv_bytes;
        rec.spec_count = spec_count;
        std::memcpy(buffer.data() + offset, &rec, sizeof(rec));
        offset += sizeof(rec);
        if (spec_count > 0) {
            const size_t spec_bytes = static_cast<size_t>(spec_count) * sizeof(u32);
            std::memcpy(buffer.data() + offset, e->spec_values.data(), spec_bytes);
            offset += spec_bytes;
        }
        std::memcpy(buffer.data() + offset, e->spirv.data(), spirv_bytes);
        offset += spirv_bytes;
    }

    std::error_code ec;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            LOG_WARNING(Render, "gpl_spirv_cache.bin: failed to create directory {}: {}",
                        parent.string(), ec.message());
            return false;
        }
    }

#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const std::filesystem::path tmp_path{fmt::format("{}.tmp.{}", path.string(), pid)};
    {
        Common::FS::IOFile file{tmp_path, Common::FS::FileAccessMode::Write};
        if (!file.IsOpen()) {
            LOG_WARNING(Render, "gpl_spirv_cache.bin: failed to open {} for write",
                        tmp_path.string());
            return false;
        }
        if (file.Write(buffer) != buffer.size()) {
            file.Close();
            std::filesystem::remove(tmp_path, ec);
            LOG_WARNING(Render, "gpl_spirv_cache.bin: write failed for {}", tmp_path.string());
            return false;
        }
        file.Close();
    }

    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        LOG_WARNING(Render, "gpl_spirv_cache.bin: atomic rename to {} failed: {}", path.string(),
                    ec.message());
        return false;
    }
    return true;
}

} // namespace Vulkan::ShaderV2
