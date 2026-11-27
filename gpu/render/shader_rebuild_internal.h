// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: what shader_rebuild.cpp and shader_predict.cpp share: the recipe pack's types,
// the game's shader bundles, the guest memory a translation maps, and the file helpers
// (defined in shader_rebuild.cpp). Only those two files include it.
#pragma once

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <string>
#include <span>
#include <optional>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <chrono>

#include <miniz.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <csetjmp>
#include <dlfcn.h>
#include <ucontext.h>
#include <csignal>
#include <unistd.h>
#endif

#include "common/hash.h"
#include "common/path_util.h"
#include "common/serdes.h"
#include "render/pipeline.h"
#include "render/pipeline_store.h"
#include "render/shader_capture.h"
#include "render/shader_scan.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/specialization.h"

namespace BbShaderRebuild {


namespace fs = std::filesystem;

constexpr size_t HeaderWords = 4;

std::vector<u8> ReadFile(const fs::path& path);

std::string HexName(u64 value);

// (all of it on Windows too since 2026-10-24: GuestMemory maps with VirtualAlloc there)
/// The guest memory one record read, mapped back at its addresses for the translation.
class GuestMemory {
public:
    bool Map(const std::vector<BbShaderCapture::Input::Region>& regions) {
        std::vector<std::pair<u64, u64>> raw_spans;
        raw_spans.reserve(regions.size());
        for (const auto& reg : regions) {
            const u64 page_lo = reg.address & ~(Granule - 1);
            const u64 page_hi = (reg.address + reg.bytes.size() + Granule - 1) & ~(Granule - 1);
            raw_spans.emplace_back(page_lo, page_hi);
        }
        std::sort(raw_spans.begin(), raw_spans.end());
        std::vector<std::pair<u64, u64>> coalesced;
        for (const auto& [page_lo, page_hi] : raw_spans) {
            if (!coalesced.empty() && page_lo <= coalesced.back().second) {
                coalesced.back().second = std::max(coalesced.back().second, page_hi);
            } else {
                coalesced.emplace_back(page_lo, page_hi);
            }
        }
        for (const auto& [page_lo, page_hi] : coalesced) {
            const u64 len = page_hi - page_lo;
            if (!ReserveSpan(page_lo, len)) {
                return false;
            }
            mapped.emplace_back(page_lo, len);
        }
        for (const auto& reg : regions) {
            std::memcpy(reinterpret_cast<void*>(reg.address), reg.bytes.data(), reg.bytes.size());
        }
        return true;
    }
    ~GuestMemory() {
        for (const auto& [addr, len] : mapped) {
            ReleaseSpan(addr, len);
        }
    }

private:
    static bool ReserveSpan(u64 addr, u64 len) {
        void* target = reinterpret_cast<void*>(addr);
#ifdef _WIN32
        void* got = VirtualAlloc(target, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (got == target) {
            return true;
        }
        if (got != nullptr) {
            VirtualFree(got, 0, MEM_RELEASE);
        }
        return false;
#else
        void* got = mmap(target, len, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (got == target) {
            return true;
        }
        if (got != MAP_FAILED) {
            munmap(got, len);
        }
        return false;
#endif
    }

    static void ReleaseSpan(u64 addr, u64 len) {
        void* target = reinterpret_cast<void*>(addr);
#ifdef _WIN32
        VirtualFree(target, 0, MEM_RELEASE);
#else
        munmap(target, len);
#endif
    }
#ifdef _WIN32
    static constexpr u64 Granule = 0x10000;
#else
    static constexpr u64 Granule = 0x1000;
#endif
    std::vector<std::pair<u64, u64>> mapped;
};

// ---- Shader recipes (shader_rebuild.h): the cache's compilations without the game's code ----

/// The game's shader programs by hash, from the player's dump: the shader archives
/// (dvdroot_ps4/shader/*.dcx, zlib) and eboot.bin. Each program ends in an "OrbShdr" block with
/// its code length and the hash the recompiler keys programs by (Gcn::BinaryInfo).
/// bine: other games keep them in their own files (inFAMOUS Second Son: 415 of 1618 art/cache
/// files, 23 GB): ScanAll reads every file once (exporting recipes) and WriteIndex records where
/// each program is; Load with that index reads only those bytes.
class GameShaders {
public:
    /// `wanted`: only these programs are kept (every one when null). `index`: a WriteIndex file,
    /// the programs in the game's other files.
    /// A dump passed instead of the game's folder is found too: shader archives in
    /// dvdroot_ps4/shader, shader/ or the folder itself, eboot.bin there or up to two levels up.
    /// Based on SrShadowy/bloodborne_pc@49250fe by SrShadowy (GPL-2.0-or-later).
    void Load(const fs::path& game_dir, const std::unordered_set<u64>* wanted,
              const fs::path& index = {}) {
        std::error_code ec;
        if (!index.empty()) {
            LoadIndexed(game_dir, index, wanted);
        }
        fs::path shader_dir = game_dir / "dvdroot_ps4" / "shader";
        if (!fs::is_directory(shader_dir, ec)) {
            shader_dir = game_dir / "shader";
        }
        if (!fs::is_directory(shader_dir, ec)) {
            shader_dir = game_dir;
        }
        for (const auto& entry : fs::directory_iterator{shader_dir, ec}) {
            if (entry.path().extension() == ".dcx") {
                source = entry.path().filename().string();
                Scan(Inflate(ReadFile(entry.path())), wanted);
            }
        }
        fs::path eboot_path = game_dir / "eboot.bin";
        if (!fs::is_regular_file(eboot_path, ec)) {
            if (fs::is_regular_file(game_dir / ".." / "eboot.bin", ec)) {
                eboot_path = game_dir / ".." / "eboot.bin";
            } else if (fs::is_regular_file(game_dir / ".." / ".." / "eboot.bin", ec)) {
                eboot_path = game_dir / ".." / ".." / "eboot.bin";
            }
        }
        if (fs::is_regular_file(eboot_path, ec)) {
            source = "eboot.bin";
            Scan(ReadFile(eboot_path), wanted);
        }
    }
    const std::vector<u32>* Code(u64 hash) const {
        const auto it = programs.find(hash);
        return it != programs.end() ? &it->second : nullptr;
    }
    /// The program whose code starts with `bytes`, when one does (programs the compiler read
    /// through guest memory: fetch and copy shaders).
    std::optional<u64> Find(std::span<const u8> bytes) const {
        if (bytes.size() < 8) {
            return std::nullopt;
        }
        u64 head;
        std::memcpy(&head, bytes.data(), sizeof(head));
        const auto [first, last] = by_head.equal_range(head);
        for (auto it = first; it != last; ++it) {
            const auto& code = programs.at(it->second);
            if (bytes.size() <= code.size() * sizeof(u32) &&
                std::memcmp(code.data(), bytes.data(), bytes.size()) == 0) {
                return it->second;
            }
        }
        return std::nullopt;
    }
    [[nodiscard]] size_t Count() const noexcept {
        return programs.size();
    }

private:
    /// DCX: "DCX\0", "DCS\0" with the sizes (big endian), "DCP\0DFLT", "DCA\0" and a zlib stream.
    static std::vector<u8> Inflate(const std::vector<u8>& dcx) {
        std::vector<u8> out;
        return BbShaderScan::InflateDcx(dcx, out, 0) ? std::move(out) : std::vector<u8>{};
    }
    void Scan(const std::vector<u8>& data, const std::unordered_set<u64>* wanted) {
        std::vector<BbShaderScan::Program> found;
        BbShaderScan::ScanBuffer(data, found);
        for (const auto& program : found) {
            if (programs.contains(program.hash) || (wanted && !wanted->contains(program.hash))) {
                continue;
            }
            const u8* start = data.data() + program.code_offset;
            std::vector<u32> code(program.length / sizeof(u32));
            std::memcpy(code.data(), start, program.length);
            u64 head;
            std::memcpy(&head, start, sizeof(head));
            by_head.emplace(head, program.hash);
            locations.emplace(program.hash, std::pair{source, base + program.header_offset});
            starts.emplace(program.hash, base + program.code_offset);
            programs.emplace(program.hash, std::move(code));
        }
    }

    std::unordered_map<u64, std::vector<u32>> programs;
    std::unordered_multimap<u64, u64> by_head; ///< first 8 code bytes -> program hash

    /// Load's part for WriteIndex's file: the listed bytes of each wanted program.
    void LoadIndexed(const fs::path& game_dir, const fs::path& index,
                     const std::unordered_set<u64>* wanted) {
        std::ifstream in{index};
        std::string line;
        while (std::getline(in, line)) {
            // The file name may hold spaces: the hash first, the two offsets last.
            const size_t first = line.find(' '), last = line.rfind(' ');
            const size_t middle = last == std::string::npos ? last : line.rfind(' ', last - 1);
            if (first == std::string::npos || middle == std::string::npos || middle <= first) {
                continue;
            }
            const u64 hash = std::strtoull(line.c_str(), nullptr, 16);
            const size_t start = std::strtoull(line.c_str() + middle + 1, nullptr, 16);
            const size_t end = std::strtoull(line.c_str() + last + 1, nullptr, 16);
            if ((wanted && !wanted->contains(hash)) || programs.contains(hash) || end <= start ||
                end - start > (4u << 20)) {
                continue;
            }
            source = line.substr(first + 1, middle - first - 1);
            std::ifstream file{game_dir / source, std::ios::binary};
            std::vector<u8> data(end - start);
            file.seekg(std::streamoff(start));
            if (file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()))) {
                base = start;
                Scan(data, wanted);
                base = 0;
            }
        }
    }

public:
    std::string source; ///< the file being scanned
    size_t base = 0;    ///< where the scanned bytes are in it
    std::unordered_map<u64, std::pair<std::string, size_t>> locations; ///< hash -> file, offset
    std::unordered_map<u64, size_t> starts; ///< hash -> where its code starts in that file

    /// Every file of the game besides Load's (any other engine's archives, read raw), in 64 MiB
    /// pieces overlapping by 2 MiB (a program and its block fit in that).
    void ScanAll(const fs::path& game_dir) {
        Load(game_dir, nullptr);
        constexpr size_t Piece = 64u << 20, Overlap = 2u << 20;
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator{game_dir, ec};
             it != fs::recursive_directory_iterator{}; it.increment(ec)) {
            if (ec || !it->is_regular_file(ec)) {
                continue;
            }
            const auto& path = it->path();
            if (path.filename() == "eboot.bin" || path.extension() == ".dcx") {
                continue;
            }
            std::ifstream file{path, std::ios::binary};
            const size_t size = size_t(it->file_size(ec));
            source = fs::relative(path, game_dir, ec).generic_string();
            for (size_t at = 0; file && at < size; at += Piece) {
                const size_t length = std::min(size - at, Piece + Overlap);
                std::vector<u8> data(length);
                file.seekg(std::streamoff(at));
                file.read(reinterpret_cast<char*>(data.data()), std::streamsize(length));
                base = at;
                Scan(data, nullptr);
            }
            base = 0;
        }
    }

    /// Writes where `hashes` are, for the files ScanAll read (Load's own ones are not listed):
    /// lines "hash file start end" (hex, end = after the program's block).
    size_t WriteIndex(const fs::path& path, const std::unordered_set<u64>& hashes) const {
        std::ofstream out{path};
        size_t written = 0;
        for (const auto& [hash, where] : locations) {
            const auto start = starts.find(hash);
            if (!hashes.contains(hash) || start == starts.end() || where.first == "eboot.bin" ||
                where.first.ends_with(".dcx")) {
                continue;
            }
            out << std::hex << hash << ' ' << where.first << ' ' << start->second << ' '
                << where.second + 28 << '\n';
            ++written;
        }
        return out ? written : 0;
    }
};

struct RecipePerm {
    std::vector<u8> input; ///< BBSI without the program's code
    std::vector<u8> meta;
    struct Ref {
        u64 address; ///< ~0: the geometry stage's copy shader
        u64 hash;
        u32 size;
    };
    std::vector<Ref> refs;
};

struct RecipeProgram {
    u64 hash = 0;
    std::vector<RecipePerm> perms;
};

struct RecipeKey {
    std::string name;
    std::vector<u8> bytes;
};

bool ReadPack(const fs::path& path, std::vector<RecipeProgram>& programs,
              std::vector<RecipeKey>& keys);

/// Writes a recipe pack (ReadPack's layout); its size in bytes, 0 when it could not be written.
size_t WritePack(const std::vector<RecipeProgram>& programs, const std::vector<RecipeKey>& keys,
                 const fs::path& path);

} // namespace BbShaderRebuild
