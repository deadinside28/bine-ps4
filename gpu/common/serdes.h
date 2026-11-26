// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: binary serializer/deserializer for persistent pipeline cache entries.
#pragma once

#include <concepts>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Serialization {

struct CorruptData : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <typename C>
concept Container = requires(C c) {
    typename C::iterator;
    { c.begin() } -> std::same_as<typename C::iterator>;
    { c.end() } -> std::same_as<typename C::iterator>;
    { c.size() } -> std::convertible_to<std::size_t>;
};

struct Archive {
    Archive() = default;
    explicit Archive(std::vector<u8>&& payload) noexcept : buffer{std::move(payload)} {}

    [[nodiscard]] std::size_t SizeBytes() const noexcept {
        return buffer.size();
    }
    [[nodiscard]] bool IsEoS() const noexcept {
        return cursor >= buffer.size();
    }
    [[nodiscard]] u8* CurrPtr() noexcept {
        return buffer.data() + cursor;
    }

    void Grow(std::size_t extra_bytes) {
        buffer.reserve(buffer.size() + extra_bytes);
    }

    void Advance(std::size_t step) {
        if (step > Remaining()) {
            FailCorrupt();
        }
        cursor += step;
    }

    std::vector<u8>&& TakeOff() noexcept {
        cursor = 0;
        return std::move(buffer);
    }

private:
    [[noreturn]] static void FailCorrupt() {
        throw CorruptData{"Truncated or malformed binary archive"};
    }

    [[nodiscard]] std::size_t Remaining() const noexcept {
        return buffer.size() - cursor;
    }

    std::vector<u8> buffer;
    std::size_t cursor = 0;

    friend struct Writer;
    friend struct Reader;
};

struct Writer {
    explicit Writer(Archive& target) noexcept : ar{target} {}

    template <typename T>
    void Write(const T* src, std::size_t byte_count) {
        const std::size_t required = ar.cursor + byte_count;
        if (required > ar.buffer.size()) {
            ar.buffer.resize(required);
        }
        std::memcpy(ar.buffer.data() + ar.cursor, src, byte_count);
        ar.cursor = required;
    }

    template <typename T>
    void Write(const T& item) {
        if constexpr (std::is_same_v<T, std::string>) {
            const std::size_t len = item.size();
            Write(len);
            Write(item.data(), len);
        } else if constexpr (Container<T>) {
            const std::size_t count = item.size();
            Write(count);
            for (const auto& elem : item) {
                Write(elem);
            }
        } else {
            Write(&item, sizeof(item));
        }
    }

    Archive& ar;
};

struct Reader {
    explicit Reader(Archive& source) noexcept : ar{source} {}

    template <typename T>
    void Read(T* dst, std::size_t byte_count) {
        if (byte_count > ar.Remaining()) {
            Archive::FailCorrupt();
        }
        std::memcpy(dst, ar.buffer.data() + ar.cursor, byte_count);
        ar.cursor += byte_count;
    }

    template <typename T>
    void Read(T& item) {
        if constexpr (std::is_same_v<T, std::string>) {
            std::size_t len = 0;
            Read(len);
            if (len > ar.Remaining()) {
                Archive::FailCorrupt();
            }
            item.resize(len);
            Read(item.data(), len);
        } else if constexpr (Container<T>) {
            std::size_t count = 0;
            Read(count);
            if (count > ar.Remaining()) {
                Archive::FailCorrupt();
            }
            for (std::size_t idx = 0; idx < count; ++idx) {
                Read(item.emplace_back());
            }
        } else {
            Read(&item, sizeof(item));
        }
    }

    Archive& ar;
};

} // namespace Serialization
