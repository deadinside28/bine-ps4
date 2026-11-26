// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_recipe_pack.h"

#include <array>
#include <cstring>
#include <fstream>
#include <miniz.h>

namespace BbShaderRebuild {
namespace {
constexpr std::array<u32, 2> Magic{0x52534242u, 2}; // BBSR, input recipe envelope v2
constexpr u32 MaxEntry = 4u << 20;
constexpr u32 MaxEntries = 100000;
constexpr u64 MaxPack = 512u << 20;
}

bool ReadRecipeEntries(const std::filesystem::path& path, std::vector<RecipeEntry>& entries) {
    entries.clear();
    std::ifstream file{path, std::ios::binary | std::ios::ate};
    if (!file || file.tellg() < 12 || u64(file.tellg()) > MaxPack) {
        return false;
    }
    file.seekg(0);
    std::array<u32, 3> head{};
    file.read(reinterpret_cast<char*>(head.data()), sizeof(head));
    if (head[0] == Magic[0] && head[1] == 1) {
        // Legacy BBSR: its global cache versions describe payloads, not the envelope. Extract
        // every framed record so an obsolete pipeline version cannot reject other entries.
        file.seekg(0);
        std::array<u32, 6> legacy{};
        u64 raw_size = 0;
        file.read(reinterpret_cast<char*>(legacy.data()), sizeof(legacy));
        file.read(reinterpret_cast<char*>(&raw_size), sizeof(raw_size));
        if (!file || raw_size > MaxPack) return false;
        const std::vector<u8> packed{std::istreambuf_iterator<char>{file}, {}};
        std::vector<u8> raw(raw_size);
        mz_ulong size = raw_size;
        if (mz_uncompress(raw.data(), &size, packed.data(), packed.size()) != MZ_OK ||
            size != raw_size) return false;
        size_t at = 0;
        const auto get = [&]<typename T>(T& value) {
            if (sizeof(T) > raw.size() - at) return false;
            std::memcpy(&value, raw.data() + at, sizeof(T));
            at += sizeof(T);
            return true;
        };
        const auto blob = [&](std::vector<u8>& value) {
            u32 n = 0;
            if (!get(n) || n > MaxEntry || n > raw.size() - at) return false;
            value.assign(raw.begin() + at, raw.begin() + at + n);
            at += n;
            return true;
        };
        u32 programs = 0;
        if (!get(programs) || programs > MaxEntries) return false;
        for (u32 p = 0; p < programs; ++p) {
            u64 hash = 0;
            u32 perms = 0;
            if (!get(hash) || !get(perms) || perms > MaxEntries - entries.size()) return false;
            for (u32 i = 0; i < perms; ++i) {
                RecipeEntry entry{10, legacy[2], hash, {}}; // legacy v1 translator input
                std::vector<u8> meta;
                u32 refs = 0;
                if (!blob(entry.bytes) || !blob(meta) || !get(refs) ||
                    refs > (raw.size() - at) / 20) return false;
                at += size_t(refs) * 20;
                entries.push_back(std::move(entry));
            }
        }
        u32 keys = 0;
        if (!get(keys) || keys > MaxEntries - entries.size()) return false;
        for (u32 i = 0; i < keys; ++i) {
            std::vector<u8> name;
            RecipeEntry entry{RecipeEntry::Pipeline, legacy[5], 0, {}};
            if (!blob(name) || !blob(entry.bytes)) return false;
            entries.push_back(std::move(entry));
        }
        if (at != raw.size()) { entries.clear(); return false; }
        return true;
    }
    if (head[0] != Magic[0] || head[1] != Magic[1] || head[2] > MaxEntries) {
        return false;
    }
    u64 total = 0;
    for (u32 i = 0; i < head[2]; ++i) {
        // Sizes frame each record, including unknown kinds and input schemas.
        std::array<u32, 4> frame{};
        u64 id = 0;
        file.read(reinterpret_cast<char*>(frame.data()), sizeof(frame));
        file.read(reinterpret_cast<char*>(&id), sizeof(id));
        if (!file || frame[2] > MaxEntry || frame[3] > MaxEntry ||
            (total += frame[2]) > MaxPack) {
            entries.clear();
            return false;
        }
        std::vector<u8> packed(frame[3]);
        file.read(reinterpret_cast<char*>(packed.data()), packed.size());
        if (!file) {
            entries.clear();
            return false;
        }
        RecipeEntry entry{frame[0], frame[1], id, std::vector<u8>(frame[2])};
        mz_ulong size = frame[2];
        if (mz_uncompress(entry.bytes.data(), &size, packed.data(), packed.size()) == MZ_OK &&
            size == frame[2]) {
            entries.push_back(std::move(entry));
        }
    }
    if (file.peek() != std::char_traits<char>::eof()) {
        entries.clear();
        return false;
    }
    return true;
}

size_t WriteRecipeEntries(const std::filesystem::path& path,
                          const std::vector<RecipeEntry>& entries) {
    if (entries.size() > MaxEntries) {
        return 0;
    }
    const std::filesystem::path temp{path.string() + ".tmp"};
    std::ofstream file{temp, std::ios::binary | std::ios::trunc};
    const std::array<u32, 3> head{Magic[0], Magic[1], u32(entries.size())};
    file.write(reinterpret_cast<const char*>(head.data()), sizeof(head));
    u64 total = 0;
    for (const auto& entry : entries) {
        if (entry.bytes.size() > MaxEntry || (total += entry.bytes.size()) > MaxPack) {
            return 0;
        }
        mz_ulong size = mz_compressBound(entry.bytes.size());
        std::vector<u8> packed(size);
        if (mz_compress2(packed.data(), &size, entry.bytes.data(), entry.bytes.size(),
                         MZ_BEST_COMPRESSION) != MZ_OK || size > MaxEntry) {
            return 0;
        }
        const std::array<u32, 4> frame{entry.kind, entry.version, u32(entry.bytes.size()), u32(size)};
        file.write(reinterpret_cast<const char*>(frame.data()), sizeof(frame));
        file.write(reinterpret_cast<const char*>(&entry.id), sizeof(entry.id));
        file.write(reinterpret_cast<const char*>(packed.data()), size);
    }
    const auto size = file.tellp();
    file.close();
    if (!file || size < 0 || u64(size) > MaxPack) {
        return 0;
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    return ec ? 0 : size_t(size);
}
} // namespace BbShaderRebuild
