// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: RAII stdio file stream wrapper for cache artifacts and shader dumps.
#pragma once

#include <cstdio>
#include <filesystem>
#include <ranges>
#include <span>
#include <string_view>
#include <sys/stat.h>
#include <type_traits>
#include <utility>

#include "common/types.h"

namespace Common::FS {

enum class FileType : u8 {
    TextFile = 0,
    BinaryFile = 1,
};

enum class FileAccessMode : u8 {
    Read = 0x1,
    Write = 0x2,
    ReadWrite = 0x3,
    Append = 0x4,
    ReadAppend = 0x5,
    Create = 0x8,
};

class IOFile final {
public:
    IOFile() noexcept = default;
    IOFile(const std::filesystem::path& file_path, FileAccessMode access,
           FileType kind = FileType::BinaryFile) {
        Open(file_path, access, kind);
    }
    ~IOFile() {
        Close();
    }

    IOFile(const IOFile&) = delete;
    IOFile& operator=(const IOFile&) = delete;

    IOFile(IOFile&& rhs) noexcept : stream_{std::exchange(rhs.stream_, nullptr)} {}
    IOFile& operator=(IOFile&& rhs) noexcept {
        if (this != &rhs) {
            Close();
            stream_ = std::exchange(rhs.stream_, nullptr);
        }
        return *this;
    }

    void Open(const std::filesystem::path& file_path, FileAccessMode access,
              FileType kind = FileType::BinaryFile) {
        Close();
        const char* mode_cstr = ResolveOpenMode(access, kind);
#ifdef _WIN32
        wchar_t wide_mode[8]{};
        for (std::size_t idx = 0; idx + 1 < std::size(wide_mode) && mode_cstr[idx] != '\0'; ++idx) {
            wide_mode[idx] = static_cast<wchar_t>(mode_cstr[idx]);
        }
        stream_ = _wfopen(file_path.c_str(), wide_mode);
#else
        stream_ = std::fopen(file_path.c_str(), mode_cstr);
#endif
    }

    void Close() noexcept {
        if (stream_ != nullptr) {
            std::fclose(stream_);
            stream_ = nullptr;
        }
    }

    [[nodiscard]] bool IsOpen() const noexcept {
        return stream_ != nullptr;
    }

    [[nodiscard]] u64 GetSize() const noexcept {
        if (stream_ == nullptr) {
            return 0;
        }
        struct stat st {};
        return ::fstat(::fileno(stream_), &st) == 0 ? static_cast<u64>(st.st_size) : 0;
    }

    template <typename T>
    std::size_t ReadRaw(void* dst, std::size_t elem_count) const {
        return stream_ != nullptr ? std::fread(dst, sizeof(T), elem_count, stream_) : 0;
    }

    template <typename T>
    std::size_t WriteRaw(const void* src, std::size_t elem_count) const {
        if (stream_ == nullptr) {
            return 0;
        }
        const std::size_t count = std::fwrite(src, sizeof(T), elem_count, stream_);
        return std::fflush(stream_) == 0 ? count : 0;
    }

    template <typename T>
    std::size_t Read(T& target) const {
        if constexpr (std::ranges::contiguous_range<T> && std::ranges::sized_range<T>) {
            const auto view = std::span{target};
            return ReadRaw<typename decltype(view)::value_type>(view.data(), view.size());
        } else {
            static_assert(std::is_trivially_copyable_v<T>);
            return ReadRaw<T>(&target, 1);
        }
    }

    template <typename T>
    std::size_t Write(const T& source) const {
        if constexpr (std::ranges::contiguous_range<const T> && std::ranges::sized_range<const T>) {
            const auto view = std::span{source};
            return WriteRaw<typename decltype(view)::element_type>(view.data(), view.size());
        } else {
            static_assert(std::is_trivially_copyable_v<T>);
            return WriteRaw<T>(&source, 1);
        }
    }

    template <typename T>
    std::size_t WriteSpan(std::span<const T> view) const {
        return WriteRaw<T>(view.data(), view.size());
    }

    std::size_t WriteString(std::string_view sv) const {
        return WriteRaw<char>(sv.data(), sv.size());
    }

private:
    static constexpr const char* ResolveOpenMode(FileAccessMode access, FileType kind) noexcept {
        const bool is_text = (kind == FileType::TextFile);
        switch (access) {
        case FileAccessMode::Write:
        case FileAccessMode::Create:
            return is_text ? "w" : "wb";
        case FileAccessMode::ReadWrite:
            return is_text ? "r+" : "r+b";
        case FileAccessMode::Append:
            return is_text ? "a" : "ab";
        case FileAccessMode::ReadAppend:
            return is_text ? "a+" : "a+b";
        case FileAccessMode::Read:
        default:
            return is_text ? "r" : "rb";
        }
    }

    std::FILE* stream_ = nullptr;
};

} // namespace Common::FS
