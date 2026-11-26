// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: GPU library diagnostic logger (stderr output controlled by BB_GPU_LOG).
#pragma once

#include "common/logging/classes.h"
#include "common/logging/formatter.h"
#include "common/thread.h"
#include "common/path_util.h"

#include <fmt/std.h>
#include <fmt/ranges.h>
#include <fmt/format.h>

#include <utility>
#include <string_view>
#include <string>
#include <mutex>
#include <vector>
#include <unordered_map>
#include <memory>
#include <cstring>
#include <array>
#include <algorithm>

namespace Common::Log {

enum class Level : int {
    off = 6,
    critical = 5,
    err = 4,
    warn = 3,
    info = 2,
    debug = 1,
    trace = 0,
};

struct SourceLocation {
    const char* file_name;
    int line_number;
};

[[nodiscard]] bool ShouldLog(Level severity);
void Write(std::string_view category, Level severity, const char* source_file, int source_line,
           std::string&& text);
inline void Flush() {}

template <typename... Args>
void DispatchFormatted(Level severity, std::string_view category, SourceLocation loc,
                       fmt::format_string<Args...> pattern, Args&&... args) {
    Write(category, severity, loc.file_name, loc.line_number,
          fmt::format(pattern, std::forward<Args>(args)...));
}

inline void DispatchLiteral(Level severity, std::string_view category, SourceLocation loc,
                            const char* literal_msg) {
    Write(category, severity, loc.file_name, loc.line_number, std::string{literal_msg});
}

template <typename... Args>
void DispatchAny(Level severity, std::string_view category, SourceLocation loc,
                 fmt::format_string<Args...> pattern, Args&&... args) {
    DispatchFormatted(severity, category, loc, pattern, std::forward<Args>(args)...);
}

inline void DispatchAny(Level severity, std::string_view category, SourceLocation loc,
                        const char* literal_msg) {
    DispatchLiteral(severity, category, loc, literal_msg);
}

} // namespace Common::Log

namespace spdlog {
using level = Common::Log::Level;
}

#ifndef BINE_LOG_MACROS_DEFINED
#define BINE_LOG_MACROS_DEFINED

#define LOG_GENERIC(cat_val, lvl_val, ...)                                                         \
    do {                                                                                           \
        if (::Common::Log::ShouldLog(lvl_val)) [[unlikely]] {                                      \
            ::Common::Log::DispatchAny((lvl_val), (cat_val),                                       \
                                       ::Common::Log::SourceLocation{__FILE__, __LINE__},          \
                                       __VA_ARGS__);                                               \
        }                                                                                          \
    } while (false)

#define BINE_LOG_EMIT(lvl_id, cat_id, ...)                                                         \
    LOG_GENERIC(::Common::Log::Class::cat_id, ::Common::Log::Level::lvl_id, __VA_ARGS__)

#define LOG_TRACE(cat_id, ...) BINE_LOG_EMIT(trace, cat_id, __VA_ARGS__)
#define LOG_INFO(cat_id, ...) BINE_LOG_EMIT(info, cat_id, __VA_ARGS__)
#define LOG_ERROR(cat_id, ...) BINE_LOG_EMIT(err, cat_id, __VA_ARGS__)
#define LOG_DEBUG(cat_id, ...) BINE_LOG_EMIT(debug, cat_id, __VA_ARGS__)
#define LOG_WARNING(cat_id, ...) BINE_LOG_EMIT(warn, cat_id, __VA_ARGS__)
#define LOG_CRITICAL(cat_id, ...) BINE_LOG_EMIT(critical, cat_id, __VA_ARGS__)

#endif // BINE_LOG_MACROS_DEFINED
