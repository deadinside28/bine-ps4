// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: offset-indexed / mmap reader for `gpl_spirv_cache.bin`.

#include "render/gpl_spirv_cache.h"

#include <cstring>
#include <fstream>
#include <mutex>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "shim/bbport_toggles.h"

namespace Vulkan::ShaderV2 {

namespace {

constexpr u32 GplSpirvMagic = 0x56505347u; // "GSPV"
constexpr u32 GplSpirvFormatVersion = 1u;

#pragma pack(push, 1)
struct SpirvDiskHeader {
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

struct SpirvDiskRecordHeader {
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
static_assert(sizeof(SpirvDiskHeader) == 48);
static_assert(sizeof(SpirvDiskRecordHeader) == 32);

bool DiskHeaderMatches(const SpirvDiskHeader& header, const GplStateCacheKey& key) noexcept {
    if (header.magic != GplSpirvMagic || header.version != GplSpirvFormatVersion) {
        return false;
    }
    const u64 expected_ready_flags =
        key.ready_flags | (BbToggle::GplFsDynamicSpec() ? (1ull << 62) : 0ull);
    if (header.v2_module_version != key.v2_module_version ||
        header.translator_hash != key.translator_hash ||
        header.ready_flags != expected_ready_flags) {
        return false;
    }
    if (key.game_scan_fingerprint != 0 && header.game_dir_stamp != key.game_scan_fingerprint) {
        return false;
    }
    return true;
}

} // namespace

GplSpirvIndexedCache::~GplSpirvIndexedCache() {
    Close();
}

GplSpirvIndexedCache& GplSpirvIndexedCache::Global() {
    static GplSpirvIndexedCache instance;
    return instance;
}

void GplSpirvIndexedCache::CloseFile(MappedFile& file) noexcept {
#ifndef _WIN32
    if (file.mapped_ptr != nullptr && file.mapped_size > 0) {
        ::munmap(const_cast<u8*>(file.mapped_ptr), file.mapped_size);
    }
    if (file.fd >= 0) {
        ::close(file.fd);
    }
#endif
    file.mapped_ptr = nullptr;
    file.mapped_size = 0;
    file.fd = -1;
    file.file_size = 0;
    file.path.clear();
}

void GplSpirvIndexedCache::Close() noexcept {
    std::unique_lock lock{mutex_};
    for (auto& f : files_) {
        CloseFile(f);
    }
    files_.clear();
    records_.clear();
    index_.clear();
    open_ = false;
    driver_warmed_ = false;
}

bool GplSpirvIndexedCache::IsOpen() const noexcept {
    std::shared_lock lock{mutex_};
    return open_;
}

bool GplSpirvIndexedCache::IsMapped() const noexcept {
    std::shared_lock lock{mutex_};
    return !files_.empty() && files_[0].mapped_ptr != nullptr;
}

size_t GplSpirvIndexedCache::EntryCount() const noexcept {
    std::shared_lock lock{mutex_};
    return records_.size();
}

void GplSpirvIndexedCache::SetDriverWarmed(bool warmed) noexcept {
    std::unique_lock lock{mutex_};
    driver_warmed_ = open_ && warmed;
}

bool GplSpirvIndexedCache::IsDriverWarmed() const noexcept {
    std::shared_lock lock{mutex_};
    return open_ && driver_warmed_;
}

bool GplSpirvIndexedCache::ReadBytesAt(const MappedFile& file, u64 offset, void* dst,
                                       size_t size) noexcept {
    if (size == 0) {
        return true;
    }
    if (file.mapped_ptr != nullptr) {
        if (offset + size > file.mapped_size) {
            return false;
        }
        std::memcpy(dst, file.mapped_ptr + offset, size);
        return true;
    }
#ifndef _WIN32
    if (file.fd >= 0) {
        auto* out = static_cast<u8*>(dst);
        size_t remaining = size;
        u64 cur_off = offset;
        while (remaining > 0) {
            const ssize_t n = ::pread(file.fd, out, remaining, static_cast<off_t>(cur_off));
            if (n <= 0) {
                return false;
            }
            out += n;
            cur_off += static_cast<u64>(n);
            remaining -= static_cast<size_t>(n);
        }
        return true;
    }
#endif
    std::ifstream in{file.path, std::ios::binary};
    if (!in || !in.seekg(static_cast<std::streamoff>(offset))) {
        return false;
    }
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
    return in.gcount() == static_cast<std::streamsize>(size);
}

bool GplSpirvIndexedCache::Open(const std::filesystem::path& path,
                                const GplStateCacheKey& expected_key, bool use_mmap) {
    std::unique_lock lock{mutex_};
    for (auto& f : files_) {
        CloseFile(f);
    }
    files_.clear();
    records_.clear();
    index_.clear();
    open_ = false;
    driver_warmed_ = false;
    if (!AppendFileLocked(path, expected_key, use_mmap)) {
        return false;
    }
    open_ = true;
    return true;
}

bool GplSpirvIndexedCache::AppendFile(const std::filesystem::path& path,
                                      const GplStateCacheKey& expected_key, bool use_mmap) {
    std::unique_lock lock{mutex_};
    if (!open_) {
        return false;
    }
    return AppendFileLocked(path, expected_key, use_mmap);
}

bool GplSpirvIndexedCache::AppendFileLocked(const std::filesystem::path& path,
                                            const GplStateCacheKey& expected_key, bool use_mmap) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) {
        return false;
    }
    MappedFile mf{};
    mf.path = path;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SpirvDiskHeader))) {
        ::close(fd);
        return false;
    }
    mf.file_size = static_cast<u64>(st.st_size);
    if (mf.file_size > (2048ull << 20)) {
        ::close(fd);
        return false;
    }
    mf.fd = fd;
    if (use_mmap) {
        void* mapped = ::mmap(nullptr, static_cast<size_t>(mf.file_size), PROT_READ, MAP_PRIVATE,
                              fd, 0);
        if (mapped != MAP_FAILED) {
            mf.mapped_ptr = static_cast<const u8*>(mapped);
            mf.mapped_size = static_cast<size_t>(mf.file_size);
        }
    }
#else
    (void)use_mmap;
    std::ifstream sz_in{path, std::ios::binary | std::ios::ate};
    if (!sz_in) {
        return false;
    }
    const auto sz = sz_in.tellg();
    if (sz < static_cast<std::streamoff>(sizeof(SpirvDiskHeader))) {
        return false;
    }
    mf.file_size = static_cast<u64>(sz);
    if (mf.file_size > (2048ull << 20)) {
        return false;
    }
#endif

    SpirvDiskHeader header{};
    if (!ReadBytesAt(mf, 0, &header, sizeof(header)) || !DiskHeaderMatches(header, expected_key)) {
        CloseFile(mf);
        return false;
    }

    const u16 file_idx = static_cast<u16>(files_.size());
    const size_t base_records = records_.size();
    records_.reserve(base_records + header.entry_count);
    index_.reserve(base_records + header.entry_count);

    u64 offset = sizeof(SpirvDiskHeader);
    for (u32 i = 0; i < header.entry_count; ++i) {
        if (offset + sizeof(SpirvDiskRecordHeader) > mf.file_size) {
            records_.resize(base_records);
            CloseFile(mf);
            return false;
        }
        SpirvDiskRecordHeader rec{};
        if (!ReadBytesAt(mf, offset, &rec, sizeof(rec))) {
            records_.resize(base_records);
            CloseFile(mf);
            return false;
        }
        offset += sizeof(SpirvDiskRecordHeader);

        if ((rec.stage != GplSpirvCacheEntry::StageFragment &&
             rec.stage != GplSpirvCacheEntry::StageVertex &&
             rec.stage != GplSpirvCacheEntry::StageCompute) ||
            rec.spirv_bytes == 0 || (rec.spirv_bytes % sizeof(u32)) != 0 ||
            rec.spec_count > GplMaxSpecConstants) {
            records_.resize(base_records);
            CloseFile(mf);
            return false;
        }
        const u64 spec_bytes = static_cast<u64>(rec.spec_count) * sizeof(u32);
        if (offset + spec_bytes + rec.spirv_bytes > mf.file_size) {
            records_.resize(base_records);
            CloseFile(mf);
            return false;
        }

        IndexedRecord idx_rec{};
        idx_rec.pgm_hash = rec.pgm_hash;
        idx_rec.stage_state_hash = rec.stage_state_hash;
        idx_rec.subgroup_size = rec.subgroup_size;
        idx_rec.file_index = file_idx;
        idx_rec.stage = rec.stage;
        idx_rec.sample_shading_enable = rec.sample_shading_enable;
        idx_rec.has_spec_constants = rec.has_spec_constants;
        idx_rec.spec_count = static_cast<u8>(rec.spec_count);
        if (rec.spec_count > 0) {
            if (!ReadBytesAt(mf, offset, idx_rec.spec_values.data(),
                             static_cast<size_t>(spec_bytes))) {
                records_.resize(base_records);
                CloseFile(mf);
                return false;
            }
            offset += spec_bytes;
        }
        idx_rec.spirv_offset = offset;
        idx_rec.spirv_bytes = rec.spirv_bytes;
        offset += rec.spirv_bytes;

        records_.push_back(idx_rec);
    }

    for (size_t rec_idx = base_records; rec_idx < records_.size(); ++rec_idx) {
        const IndexedRecord& rec = records_[rec_idx];
        const auto [it, inserted] = index_.try_emplace(
            LookupKey{rec.pgm_hash, rec.stage_state_hash, rec.subgroup_size, rec.stage}, rec_idx);
        if (!inserted) {
            records_[rec_idx].next_same_key = records_[it->second].next_same_key;
            records_[it->second].next_same_key = static_cast<u32>(rec_idx);
        }
    }

    files_.push_back(std::move(mf));
    return true;
}

bool GplSpirvIndexedCache::ReadAtLocked(size_t index, GplSpirvEntryRef& out_ref,
                                        std::vector<u32>& scratch_spirv) const {
    if (!open_ || index >= records_.size()) {
        return false;
    }
    const IndexedRecord& rec = records_[index];
    if (rec.file_index >= files_.size()) {
        return false;
    }
    const MappedFile& file = files_[rec.file_index];
    const bool use_spec = (rec.has_spec_constants != 0u);

    out_ref.stage = rec.stage;
    out_ref.sample_shading_enable = rec.sample_shading_enable != 0u;
    out_ref.has_spec_constants = use_spec;
    out_ref.pgm_hash = rec.pgm_hash;
    out_ref.stage_state_hash = rec.stage_state_hash;
    out_ref.subgroup_size = rec.subgroup_size;
    if (use_spec) {
        out_ref.spec_values = rec.spec_values;
    } else {
        out_ref.spec_values.fill(0u);
    }

    const size_t word_count = rec.spirv_bytes / sizeof(u32);
    if (file.mapped_ptr != nullptr) {
        if (rec.spirv_offset + rec.spirv_bytes > file.mapped_size) {
            return false;
        }
        out_ref.spirv = std::span<const u32>{
            reinterpret_cast<const u32*>(file.mapped_ptr + rec.spirv_offset), word_count};
        return true;
    }
    scratch_spirv.resize(word_count);
    if (!ReadBytesAt(file, rec.spirv_offset, scratch_spirv.data(), rec.spirv_bytes)) {
        scratch_spirv.clear();
        return false;
    }
    out_ref.spirv = std::span<const u32>{scratch_spirv.data(), word_count};
    return true;
}

bool GplSpirvIndexedCache::ReadAt(size_t index, GplSpirvEntryRef& out_ref,
                                  std::vector<u32>& scratch_spirv) const {
    std::shared_lock lock{mutex_};
    return ReadAtLocked(index, out_ref, scratch_spirv);
}

bool GplSpirvIndexedCache::Lookup(u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                                  GplSpirvEntryRef& out_ref,
                                  std::vector<u32>& scratch_spirv) const {
    std::shared_lock lock{mutex_};
    if (!open_) {
        return false;
    }
    const auto it = index_.find(LookupKey{pgm_hash, stage_state_hash, subgroup_size, stage});
    if (it == index_.end()) {
        return false;
    }
    return ReadAtLocked(it->second, out_ref, scratch_spirv);
}

bool GplSpirvIndexedCache::HasWarmedPreRaster(u64 pgm_hash, u64 stage_state_hash,
                                              u32 subgroup_size) const noexcept {
    std::shared_lock lock{mutex_};
    if (!open_ || !driver_warmed_) {
        return false;
    }
    return index_.find(LookupKey{pgm_hash, stage_state_hash, subgroup_size,
                                 GplSpirvCacheEntry::StageVertex}) != index_.end();
}

bool GplSpirvIndexedCache::HasWarmedFragmentShader(
    u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size, bool sample_shading_enable,
    bool has_spec_constants,
    const std::array<u32, GplMaxSpecConstants>* spec_values) const noexcept {
    std::shared_lock lock{mutex_};
    if (!open_ || !driver_warmed_) {
        return false;
    }
    const auto it = index_.find(
        LookupKey{pgm_hash, stage_state_hash, subgroup_size, GplSpirvCacheEntry::StageFragment});
    if (it == index_.end()) {
        return false;
    }
    const u8 want_ss = sample_shading_enable ? 1u : 0u;
    const u8 want_spec = has_spec_constants ? 1u : 0u;
    for (u32 idx = static_cast<u32>(it->second); idx != kNoNext && idx < records_.size();
         idx = records_[idx].next_same_key) {
        const IndexedRecord& rec = records_[idx];
        if (rec.sample_shading_enable != want_ss || rec.has_spec_constants != want_spec) {
            continue;
        }
        if (!has_spec_constants) {
            return true;
        }
        if (spec_values != nullptr && rec.spec_values == *spec_values) {
            return true;
        }
    }
    return false;
}

} // namespace Vulkan::ShaderV2
