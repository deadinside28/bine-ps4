// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: assertion failure handler (halts with exit code 23 or throws when configured).
#include "common/assert.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <stdexcept>
#include <unistd.h>

#include "common/logging/log.h"
#include "shim/bine_host_bridge.h"

bool g_bb_assert_throws = false;

namespace {

constexpr int kExitAssertionFailed = 23;

[[noreturn]] void AbortAfterBacktrace() {
    std::fflush(stdout);
    std::array<void*, 48> frames{};
    const int depth = backtrace(frames.data(), static_cast<int>(frames.size()));
    std::fputs("Assertion call stack:\n", stderr);
    backtrace_symbols_fd(frames.data(), depth, STDERR_FILENO);
    std::fputs("STOP: GPU library assertion failed (see GPU log above)\n", stderr);
    BineHost::FaultWait("GPU library assertion");
    std::_Exit(kExitAssertionFailed);
}

} // namespace

void assert_fail_impl() {
    if (g_bb_assert_throws) {
        throw std::runtime_error{"assertion failed"};
    }
    for (; BineHost::IsRestarting();) {
        pause();
    }
    AbortAfterBacktrace();
}

[[noreturn]] void unreachable_impl() {
    assert_fail_impl();
    std::_Exit(kExitAssertionFailed);
}

void assert_fail_debug_msg(const char* detail) {
    ::Common::Detail::FailAssertion(__FILE__, __LINE__, std::string{"Assertion Failed!\n"} + detail);
}
