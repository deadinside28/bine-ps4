// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: every thread's stack on a GPU watchdog.

#include "render/thread_stacks.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#if !defined(_WIN32)
#include <csignal>
#include <filesystem>
#include <system_error>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#endif

namespace Vulkan {

void DumpAllThreadStacks(const char* bine_reason) {
#if defined(_WIN32) || defined(__APPLE__)
    // macOS: every thread is reached through /proc and tgkill here, which it does not have.
    (void)bine_reason;
#else
    // The handler is the loader's (src/probe.c). Without it SIGUSR2 terminates the process: a
    // watchdog report must not kill the run it is diagnosing (a test or a standalone tool links
    // the GPU library without the loader).
    struct sigaction current {};
    if (sigaction(SIGUSR2, nullptr, &current) != 0 ||
        ((current.sa_flags & SA_SIGINFO) == 0 &&
         (current.sa_handler == SIG_DFL || current.sa_handler == SIG_IGN))) {
        std::printf("  %s: no SIGUSR2 handler (the loader installs it); thread stacks skipped\n",
                    bine_reason);
        std::fflush(stdout);
        return;
    }
    std::printf("  %s: all threads follow (frames: image-relative, then registers and stack):\n",
                bine_reason);
    std::fflush(stdout);
    std::error_code ec;
    const pid_t self = getpid();
    const pid_t self_tid = pid_t(gettid());
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        const long tid = std::strtol(entry.path().filename().c_str(), nullptr, 10);
        if (tid > 0 && tid != long(self_tid)) {
            syscall(SYS_tgkill, self, tid, SIGUSR2);
            // One at a time: the handler writes several KiB per thread.
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    }
#endif
}

} // namespace Vulkan
