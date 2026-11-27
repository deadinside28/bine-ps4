// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the pipeline cache on disk, one file per blob in the user's cache directory
// under the game's serial (name.meta: shader metadata, name.spv: SPIR-V, name.key: pipeline keys,
// profile.bin: the build that wrote them). Writes go to a writer thread, each to a temporary
// file renamed into place, so a crash leaves the old file or none, never a cut-short one.
#pragma once

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "common/types.h"

namespace BbCache {

enum class BlobType : u32 {
    ShaderMeta,
    ShaderBinary,
    PipelineKey,
    ShaderProfile,
    /// A compilation's inputs (shader_capture.h TakeInput): kept when the cache is cleared.
    ShaderInput,
    /// A BB_SHADER_V2=on module: its Plan descriptors and SPIR-V, keyed by the stage hash the
    /// pipeline key names (pipeline_store.h ShaderV2ModuleKey).
    ShaderV2Module,
    /// A v2 module's inputs (shader_v2_input.h): kept when the cache is cleared, like a shader
    /// input, so the module is translated again for this build without the game.
    ShaderV2Input,
};

class BlobStore {
public:
    static BlobStore& Instance();

    void Open();
    /// Writes what is queued, then stops the writer.
    void Close();
    [[nodiscard]] bool IsOpened() const {
        return opened;
    }
    /// The game's cache directory (after Open).
    [[nodiscard]] const std::filesystem::path& Directory() const {
        return dir;
    }
    /// Loading at start is done (kept for the callers' order; files need no switch).
    void FinishPreload() {}
    /// Removes every blob: an incompatible cache is rebuilt, not ignored.
    void Clear();

    bool Save(BlobType kind, const std::string& key, std::vector<u8>&& payload);
    bool Save(BlobType kind, const std::string& key, std::vector<u32>&& payload);
    void Load(BlobType kind, const std::string& key, std::vector<u8>& payload);
    void Load(BlobType kind, const std::string& key, std::vector<u32>& payload);
    void ForEachBlob(BlobType kind, const std::function<void(std::vector<u8>&& payload)>& callback);

private:
    struct Write {
        std::vector<u8> bytes;
        std::filesystem::path path;
    };

    template <typename T>
    void LoadInto(BlobType kind, const std::string& key, std::vector<T>& payload);
    static void WriteFile(const Write& entry);
    std::filesystem::path PathOf(BlobType kind, const std::string& key) const;
    bool Queue(std::filesystem::path dst_path, std::span<const u8> bytes, std::vector<u8>* owned);
    void Writer(std::stop_token stop_tok);

    std::filesystem::path dir{};
    bool opened{false};
    std::mutex mutex;
    std::condition_variable_any cv;
    std::deque<Write> queue;
    std::jthread writer;
};

} // namespace BbCache
