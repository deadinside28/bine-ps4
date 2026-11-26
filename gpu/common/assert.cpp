// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: GPU-side check failures stop the port with exit code 23.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "common/assert.h"
#include "common/logging/log.h"
#include "shim/bine_host_bridge.h"
#include <execinfo.h>
#include <unistd.h>

bool g_bb_assert_throws = false;

void assert_fail_impl() {
    if (g_bb_assert_throws) {
        throw std::runtime_error("assertion failed");
    }
    if (BineHost::IsRestarting()) {
        for (;;) {
            pause();
        }
    }
    std::fflush(stdout);
    // The calls that led here (module+offset: addr2line -e out/gpu/libbbgpu.so).
    void* frames[48];
    const int depth = backtrace(frames, 48);
    std::fputs("Assertion call stack:\n", stderr);
    backtrace_symbols_fd(frames, depth, STDERR_FILENO);
    std::fputs("STOP: GPU library assertion failed (see GPU log above)\n", stderr);
    BineHost::FaultWait("GPU library assertion");
    std::_Exit(23);
}

[[noreturn]] void unreachable_impl() {
    assert_fail_impl();
    throw std::runtime_error("Unreachable code");
}

void assert_fail_debug_msg(const char* msg) {
    LOG_CRITICAL(Debug, "Assertion Failed!\n{}", msg);
    assert_fail_impl();
}
