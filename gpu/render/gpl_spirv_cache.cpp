// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `GplSpirvCache` over `BineGpuRenderApi`.

#include "render/gpl_spirv_cache.h"

#include <string>

#include "common/elf_info.h"
#include "common/path_util.h"
#include "render/render_abi_loader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan::ShaderV2 {

namespace {

[[nodiscard]] std::string PathToUtf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] BineGpuGplCacheKey ToAbiCacheKey(const GplStateCacheKey& key) noexcept {
    BineGpuGplCacheKey abi{};
    bine_gpu_gpl_cache_key_init(&abi);
    abi.v2_module_version = key.v2_module_version;
    abi.header_flags = BbToggle::GplFsDynamicSpec() ? BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC : 0u;
    abi.translator_hash = key.translator_hash;
    abi.ready_flags = key.ready_flags;
    abi.game_scan_fingerprint = key.game_scan_fingerprint;
    return abi;
}

[[nodiscard]] BineGpuGplSpirvEntry ToAbiSpirvEntry(const GplSpirvCacheEntry& e) noexcept {
    BineGpuGplSpirvEntry out{};
    bine_gpu_gpl_spirv_entry_init(&out);
    const bool use_spec =
        e.has_spec_constants &&
        !(e.stage == GplSpirvCacheEntry::StageFragment && BbToggle::GplFsDynamicSpec());
    out.stage = e.stage;
    out.sample_shading_enable = e.sample_shading_enable ? 1u : 0u;
    out.has_spec_constants = use_spec ? 1u : 0u;
    out.subgroup_size = e.subgroup_size;
    out.pgm_hash = e.pgm_hash;
    out.stage_state_hash = e.stage_state_hash;
    if (use_spec) {
        for (u32 i = 0; i < GplMaxSpecConstants; ++i) {
            out.spec_values[i] = e.spec_values[i];
        }
    }
    out.spirv_word_count = static_cast<uint32_t>(e.spirv.size());
    out.spirv_words = e.spirv.empty() ? nullptr : e.spirv.data();
    return out;
}

void VisitSpirvEntryTrampoline(void* user_data, const BineGpuGplSpirvEntry* entry) noexcept {
    try {
        auto* out_vec = static_cast<std::vector<GplSpirvCacheEntry>*>(user_data);
        if (out_vec == nullptr || entry == nullptr) {
            return;
        }
        const bool use_spec =
            (entry->has_spec_constants != 0u) &&
            !(entry->stage == GplSpirvCacheEntry::StageFragment && BbToggle::GplFsDynamicSpec());
        GplSpirvCacheEntry item{};
        item.stage = entry->stage;
        item.sample_shading_enable = entry->sample_shading_enable != 0u;
        item.has_spec_constants = use_spec;
        item.pgm_hash = entry->pgm_hash;
        item.stage_state_hash = entry->stage_state_hash;
        item.subgroup_size = entry->subgroup_size;
        if (use_spec) {
            for (u32 i = 0; i < GplMaxSpecConstants; ++i) {
                item.spec_values[i] = entry->spec_values[i];
            }
        }
        if (entry->spirv_words != nullptr && entry->spirv_word_count != 0u) {
            item.spirv.assign(entry->spirv_words, entry->spirv_words + entry->spirv_word_count);
        }
        out_vec->push_back(std::move(item));
    } catch (...) {
    }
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

void GplSpirvCache::RecordRuntimeEntry(GplSpirvCacheEntry entry) {
    const BineGpuGplSpirvEntry abi_entry = ToAbiSpirvEntry(entry);
    RenderAbi::RequireRenderApi()->gpl_spirv_cache_record_runtime(&abi_entry);
}

bool GplSpirvCache::RuntimeDirty() {
    return RenderAbi::RequireRenderApi()->gpl_spirv_cache_runtime_dirty() != 0;
}

bool GplSpirvCache::SaveRuntimeIfDirty(const std::filesystem::path& path,
                                       const GplStateCacheKey& key) {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(key);
    return RenderAbi::RequireRenderApi()->gpl_spirv_cache_save_runtime_if_dirty(u8.c_str(),
                                                                                &abi_key) != 0;
}

size_t GplSpirvCache::RuntimeCount() {
    return static_cast<size_t>(RenderAbi::RequireRenderApi()->gpl_spirv_cache_runtime_count());
}

bool GplSpirvCache::IsHeaderValid(const std::filesystem::path& path,
                                  const GplStateCacheKey& expected_key) {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(expected_key);
    return RenderAbi::RequireRenderApi()->gpl_spirv_cache_is_header_valid(u8.c_str(), &abi_key) !=
           0;
}

bool GplSpirvCache::Load(const std::filesystem::path& path, const GplStateCacheKey& expected_key,
                         std::vector<GplSpirvCacheEntry>& out_entries) {
    out_entries.clear();
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(expected_key);
    if (RenderAbi::RequireRenderApi()->gpl_spirv_cache_load(
            u8.c_str(), &abi_key, &VisitSpirvEntryTrampoline, &out_entries) == 0) {
        out_entries.clear();
        return false;
    }
    return true;
}

bool GplSpirvCache::Save(const std::filesystem::path& path, const GplStateCacheKey& key,
                         const std::vector<GplSpirvCacheEntry>& entries) {
    const std::string u8 = PathToUtf8(path);
    const BineGpuGplCacheKey abi_key = ToAbiCacheKey(key);
    std::vector<BineGpuGplSpirvEntry> abi_entries;
    abi_entries.reserve(entries.size());
    for (const auto& e : entries) {
        abi_entries.push_back(ToAbiSpirvEntry(e));
    }
    return RenderAbi::RequireRenderApi()->gpl_spirv_cache_save(
               u8.c_str(), &abi_key, abi_entries.empty() ? nullptr : abi_entries.data(),
               static_cast<uint32_t>(abi_entries.size())) != 0;
}

} // namespace Vulkan::ShaderV2
