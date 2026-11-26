// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: fatal runtime invariant checks for the GPU library.
#pragma once

#include <string>
#include <utility>

#include "common/logging/log.h"

extern bool g_bb_assert_throws;

void assert_fail_impl();
[[noreturn]] void unreachable_impl();

namespace Common::Detail {

inline void FailAssertion(const char* src_file, int src_line, std::string&& detail) {
    ::Common::Log::Write(::Common::Log::Class::Debug, ::Common::Log::Level::critical, src_file,
                         src_line, std::move(detail));
    assert_fail_impl();
}

[[noreturn]] inline void HaltUnreachable(const char* src_file, int src_line, std::string&& detail) {
    ::Common::Log::Write(::Common::Log::Class::Debug, ::Common::Log::Level::critical, src_file,
                         src_line, std::move(detail));
    unreachable_impl();
}

} // namespace Common::Detail

#ifndef BINE_ASSERT_MACROS_DEFINED
#define BINE_ASSERT_MACROS_DEFINED

#define DEBUG_ASSERT(expr) static_cast<void>(0)
#define DEBUG_ASSERT_MSG(expr, ...) static_cast<void>(0)

#define UNREACHABLE()                                                                              \
    ::Common::Detail::HaltUnreachable(__FILE__, __LINE__, std::string{"Unreachable code!"})
#define UNREACHABLE_MSG(...)                                                                       \
    ::Common::Detail::HaltUnreachable(__FILE__, __LINE__,                                          \
                                      fmt::format("Unreachable code!\n" __VA_ARGS__))

#define ASSERT(expr)                                                                               \
    do {                                                                                           \
        if (expr) [[likely]] {                                                                     \
            break;                                                                                 \
        }                                                                                          \
        ::Common::Detail::FailAssertion(__FILE__, __LINE__,                                        \
                                        fmt::format("Assertion Failed! ({})", #expr));             \
    } while (0)

#define ASSERT_MSG(expr, ...)                                                                      \
    do {                                                                                           \
        if (expr) [[likely]] {                                                                     \
            break;                                                                                 \
        }                                                                                          \
        ::Common::Detail::FailAssertion(__FILE__, __LINE__,                                        \
                                        fmt::format("Assertion Failed!\n" __VA_ARGS__));           \
    } while (0)

#define ASSERT_OR_EXECUTE(expr, fallback)                                                          \
    do {                                                                                           \
        ASSERT(expr);                                                                              \
        if (!(expr)) [[unlikely]] {                                                                \
            fallback                                                                               \
        }                                                                                          \
    } while (0)

#define ASSERT_OR_EXECUTE_MSG(expr, fallback, ...)                                                 \
    do {                                                                                           \
        ASSERT_MSG(expr, __VA_ARGS__);                                                             \
        if (!(expr)) [[unlikely]] {                                                                \
            fallback                                                                               \
        }                                                                                          \
    } while (0)

#define BINE_FAIL_WITH(...)                                                                        \
    ::Common::Detail::FailAssertion(__FILE__, __LINE__,                                            \
                                    fmt::format("Assertion Failed!\n" __VA_ARGS__))

#define UNIMPLEMENTED() BINE_FAIL_WITH("Unimplemented code!")
#define UNIMPLEMENTED_MSG(...) BINE_FAIL_WITH(__VA_ARGS__)
#define UNIMPLEMENTED_IF(cond)                                                                     \
    do {                                                                                           \
        if (cond) [[unlikely]] {                                                                   \
            BINE_FAIL_WITH("Unimplemented code!");                                                 \
        }                                                                                          \
    } while (0)
#define UNIMPLEMENTED_IF_MSG(cond, ...)                                                            \
    do {                                                                                           \
        if (cond) [[unlikely]] {                                                                   \
            BINE_FAIL_WITH(__VA_ARGS__);                                                           \
        }                                                                                          \
    } while (0)

#endif // BINE_ASSERT_MACROS_DEFINED
