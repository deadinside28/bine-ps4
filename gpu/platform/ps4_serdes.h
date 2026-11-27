// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
// Minimal binary archive and file I/O helpers for bine-ps4 (`serialization.cpp`, `shader_capture.cpp`,
// `gpl_state_cache.cpp`) matching `Serialization::Archive` without depending on `gpu/common/*`.
#pragma once

#include <concepts>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "platform/ps4_core_api.h"

namespace BinePs4::FS {

enum class FileAccessMode {
    Read,
    Write,
    ReadWrite,
};

class IOFile {
public:
    IOFile() = default;
    explicit IOFile(const std::filesystem::path& path, FileAccessMode mode) {
        const char* modes = "rb";
        if (mode == FileAccessMode::Write) {
            modes = "wb";
        } else if (mode == FileAccessMode::ReadWrite) {
            modes = "r+b";
        }
        file = std::fopen(path.string().c_str(), modes);
    }
    IOFile(const IOFile&) = delete;
    IOFile& operator=(const IOFile&) = delete;
    ~IOFile() {
        Close();
    }

    [[nodiscard]] bool IsOpen() const noexcept {
        return file != nullptr;
    }

    void Close() noexcept {
        if (file) {
            std::fclose(file);
            file = nullptr;
        }
    }

    [[nodiscard]] u64 GetSize() const noexcept {
        if (!file) return 0;
        const long cur = std::ftell(file);
        std::fseek(file, 0, SEEK_END);
        const long end = std::ftell(file);
        if (cur >= 0) std::fseek(file, cur, SEEK_SET);
        return end > 0 ? static_cast<u64>(end) : 0;
    }

    template <typename T>
    std::size_t ReadRaw(T* data, std::size_t count) const noexcept {
        if (!file || !data || count == 0) return 0;
        return std::fread(data, sizeof(T), count, file);
    }

    template <typename T>
    std::size_t WriteRaw(const T* data, std::size_t count) noexcept {
        if (!file || !data || count == 0) return 0;
        return std::fwrite(data, sizeof(T), count, file);
    }

    template <typename T>
    std::size_t Read(std::vector<T>& out) const noexcept {
        if (!file || out.empty()) return 0;
        return std::fread(out.data(), sizeof(T), out.size(), file) * sizeof(T);
    }

    template <typename T>
    std::size_t Write(const std::vector<T>& in) noexcept {
        if (!file || in.empty()) return 0;
        return std::fwrite(in.data(), sizeof(T), in.size(), file) * sizeof(T);
    }

private:
    std::FILE* file = nullptr;
};

} // namespace BinePs4::FS

namespace Serialization {

struct Archive {
    Archive() = default;
    explicit Archive(std::vector<u8>&& bytes_) : bytes{std::move(bytes_)} {}

    [[nodiscard]] std::size_t SizeBytes() const noexcept {
        return bytes.size();
    }
    [[nodiscard]] bool IsEoS() const noexcept {
        return offset >= bytes.size();
    }
    std::vector<u8>&& TakeOff() noexcept {
        offset = 0;
        return std::move(bytes);
    }
    void Grow(std::size_t size) {
        bytes.reserve(bytes.size() + size);
    }
    [[nodiscard]] u8* CurrPtr() noexcept {
        return bytes.data() + offset;
    }
    void Advance(std::size_t size) {
        if (size > bytes.size() - offset) {
            throw std::runtime_error{"Corrupted archive: unexpected end of buffer"};
        }
        offset += size;
    }

    // Keep field order identical to Serialization::Archive in gpu/common/serdes.h (buffer, cursor).
    std::vector<u8> bytes;
    std::size_t offset = 0;
};

struct Writer {
    explicit Writer(Archive& ar_) : ar{ar_} {}

    void Write(const void* data, std::size_t size) {
        if (size == 0) return;
        if (ar.offset + size > ar.bytes.size()) {
            ar.bytes.resize(ar.offset + size);
        }
        std::memcpy(ar.bytes.data() + ar.offset, data, size);
        ar.offset += size;
    }

    void Write(const std::string& str) {
        const std::size_t len = str.size();
        Write(&len, sizeof(len));
        Write(str.data(), len);
    }

    template <typename C>
    static constexpr bool is_container_v = requires(C c) {
        typename C::value_type;
        c.begin();
        c.end();
        c.size();
        c.data();
        c.resize(std::size_t{0});
    } && !std::is_same_v<std::decay_t<C>, std::string>;

    template <typename C>
        requires(is_container_v<C>)
    void Write(const C& vec) {
        using T = typename C::value_type;
        const std::size_t count = vec.size();
        Write(&count, sizeof(count));
        if constexpr (std::is_trivially_copyable_v<T>) {
            Write(vec.data(), count * sizeof(T));
        } else {
            for (const auto& elem : vec) {
                Write(elem);
            }
        }
    }

    template <typename T>
        requires(std::is_trivially_copyable_v<T> && !is_container_v<T>)
    void Write(const T& value) {
        Write(&value, sizeof(T));
    }

    Archive& ar;
};

struct Reader {
    explicit Reader(Archive& ar_) : ar{ar_} {}

    void Read(void* data, std::size_t size) {
        if (size == 0) return;
        if (size > ar.bytes.size() - ar.offset) {
            throw std::runtime_error{"Corrupted archive: truncated read"};
        }
        std::memcpy(data, ar.bytes.data() + ar.offset, size);
        ar.offset += size;
    }

    void Read(std::string& str) {
        std::size_t len = 0;
        Read(&len, sizeof(len));
        if (len > ar.bytes.size() - ar.offset) {
            throw std::runtime_error{"Corrupted archive: truncated string"};
        }
        str.resize(len);
        Read(str.data(), len);
    }

    template <typename C>
        requires(Writer::is_container_v<C>)
    void Read(C& vec) {
        using T = typename C::value_type;
        std::size_t count = 0;
        Read(&count, sizeof(count));
        if (count > (ar.bytes.size() - ar.offset)) {
            throw std::runtime_error{"Corrupted archive: truncated container"};
        }
        vec.resize(count);
        if constexpr (std::is_trivially_copyable_v<T>) {
            Read(vec.data(), count * sizeof(T));
        } else {
            for (auto& elem : vec) {
                Read(elem);
            }
        }
    }

    template <typename T>
        requires(std::is_trivially_copyable_v<T> && !Writer::is_container_v<T>)
    void Read(T& value) {
        Read(&value, sizeof(T));
    }

    Archive& ar;
};

} // namespace Serialization
