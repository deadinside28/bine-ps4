// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/blob_store.h"

#include <cstring>
#include <fmt/format.h>

#include "common/elf_info.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/thread.h"

namespace BbCache {

namespace {

const char* Extension(BlobType type) {
    switch (type) {
    case BlobType::ShaderMeta:
        return ".meta";
    case BlobType::ShaderBinary:
        return ".spv";
    case BlobType::PipelineKey:
        return ".key";
    case BlobType::ShaderProfile:
        return ".bin";
    case BlobType::ShaderInput:
        return ".in";
    case BlobType::ShaderV2Module:
        return ".v2";
    case BlobType::ShaderV2Input:
        return ".v2in";
    }
    return ".blob";
}

} // namespace

BlobStore& BlobStore::Instance() {
    static BlobStore store;
    return store;
}

void BlobStore::Open() {
    if (opened) {
        return;
    }
    dir = Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
          Common::ElfInfo::Instance().GameSerial();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    writer = std::jthread([this](std::stop_token stop) { Writer(stop); });
    opened = true;
}

void BlobStore::Close() {
    if (!opened) {
        return;
    }
    writer.request_stop();
    cv.notify_all();
    writer.join();
    opened = false;
    LOG_INFO(Render, "Pipeline cache written");
}

std::filesystem::path BlobStore::PathOf(BlobType kind, const std::string& key) const {
    return dir / (key + Extension(kind));
}

bool BlobStore::Save(BlobType kind, const std::string& key, std::vector<u8>&& payload) {
    return opened && Queue(PathOf(kind, key), {}, &payload);
}

bool BlobStore::Save(BlobType kind, const std::string& key, std::vector<u32>&& payload) {
    const std::span<const u8> raw_bytes{reinterpret_cast<const u8*>(payload.data()),
                                        payload.size() * sizeof(u32)};
    return opened && Queue(PathOf(kind, key), raw_bytes, nullptr);
}

bool BlobStore::Queue(std::filesystem::path path, std::span<const u8> bytes,
                      std::vector<u8>* owned) {
    Write entry{
        owned ? std::move(*owned) : std::vector<u8>(bytes.begin(), bytes.end()),
        std::move(path),
    };
    {
        std::scoped_lock guard{mutex};
        queue.push_back(std::move(entry));
    }
    cv.notify_one();
    return true;
}

void BlobStore::Writer(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:PipeCacheIO");
    std::unique_lock guard{mutex};
    while (true) {
        cv.wait(guard, [&] { return stop.stop_requested() || !queue.empty(); });
        if (queue.empty()) {
            return;
        }
        Write next = std::move(queue.front());
        queue.pop_front();
        guard.unlock();
        WriteFile(next);
        guard.lock();
    }
}

void BlobStore::WriteFile(const Write& write) {
    auto tmp_path = write.path;
    tmp_path += ".tmp";
    bool ok = false;
    {
        const Common::FS::IOFile out{tmp_path, Common::FS::FileAccessMode::Create};
        ok = out.IsOpen() && out.Write(write.bytes) == write.bytes.size();
    }
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp_path, write.path, ec);
    }
    if (!ok || ec) {
        LOG_ERROR(Render, "Failed to write {}", write.path.string());
        std::filesystem::remove(tmp_path, ec);
    }
}

template <typename T>
void BlobStore::LoadInto(BlobType type, const std::string& name, std::vector<T>& data) {
    if (!opened) {
        return;
    }
    const Common::FS::IOFile in{PathOf(type, name), Common::FS::FileAccessMode::Read};
    if (!in.IsOpen()) {
        data.clear();
        return;
    }
    data.resize(in.GetSize() / sizeof(T));
    in.Read(data);
}

void BlobStore::Load(BlobType type, const std::string& name, std::vector<u8>& data) {
    LoadInto(type, name, data);
}

void BlobStore::Load(BlobType type, const std::string& name, std::vector<u32>& data) {
    LoadInto(type, name, data);
}

void BlobStore::ForEachBlob(BlobType type,
                            const std::function<void(std::vector<u8>&& data)>& func) {
    const std::string target_ext = Extension(type);
    std::error_code ec;
    for (const auto& item : std::filesystem::directory_iterator{dir, ec}) {
        if (item.path().extension() != target_ext) {
            continue;
        }
        const Common::FS::IOFile in{item.path(), Common::FS::FileAccessMode::Read};
        if (!in.IsOpen()) {
            continue;
        }
        std::vector<u8> buf(in.GetSize());
        in.Read(buf);
        func(std::move(buf));
    }
}

void BlobStore::Clear() {
    if (!opened) {
        return;
    }
    std::error_code ec;
    u64 removed = 0, kept = 0;
    // The old build's metadata and pipeline keys are kept in previous/: the next shader recipe
    // import rebuilds what it can of them for this build (ImportRecipes, MergeMetas). A cache of
    // another version used to be lost whole (2026-10-27: 1531 files of a player's own cache, the
    // pipelines the recipes lacked compiled again while they played).
    const auto previous = dir / "previous";
    std::filesystem::remove_all(previous, ec);
    std::filesystem::create_directories(previous, ec);
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        const auto ext = entry.path().extension();
        if (ext == ".in" || ext == ".v2in") {
            continue; // the inputs translate again for this build (shader_rebuild.h)
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        if (ext == ".meta" || ext == ".key" || ext == ".v2") {
            std::filesystem::rename(entry.path(), previous / entry.path().filename(), ec);
            if (!ec) {
                ++kept;
                continue;
            }
        }
        if (std::filesystem::remove(entry.path(), ec)) {
            ++removed;
        }
    }
    if (kept == 0) {
        std::filesystem::remove_all(previous, ec);
    }
    // Shader recipes translated for the old profile (shader_rebuild.h): translated again.
    std::filesystem::remove_all(dir / "import", ec);
    std::filesystem::remove_all(dir / "import.tmp", ec);
    LOG_WARNING(Render, "Pipeline cache cleared ({} files): it is rebuilt for this build{}", removed,
                kept ? fmt::format(" ({} metadata and pipeline files kept in previous/ for the "
                                   "shader recipe import)",
                                   kept)
                     : std::string{});
}

} // namespace BbCache
