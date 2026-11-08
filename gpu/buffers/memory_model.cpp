// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "buffers/memory_model.h"
#include "shim/bb_env.h"

#include <cstdio>
#include <cstdlib>

#include "bbport_toggles.h"

namespace VideoCore {

void GuestMemoryUnusable(const char* why) {
    std::printf("STOP: the GPU driver cannot use the game's memory in place: %s. The port needs "
                "dma-buf export of system memory or VK_EXT_external_memory_host (a current Mesa, "
                "NVIDIA or Windows driver); please report the GPU and driver with this log.\n",
                why);
    std::fflush(stdout);
    std::exit(23);
}

bool WriteVerify() {
    static const bool on = bb_env_on("BB_WRITE_VERIFY");
    return on;
}

bool ConstantsInPlace() {
    static const bool on = bb_env_on("BB_CONSTANTS_IN_PLACE");
    return on != BbToggle::Experiment(1);
}

bool SmallReadsInPlace(bool integrated_gpu) {
    static const int forced = [] {
        const char* env = bb_env("BB_SMALL_READS_IN_PLACE");
        return env && *env ? (env[0] == '1' ? 1 : 0) : -1;
    }();
    return forced >= 0 ? forced == 1 : integrated_gpu;
}

} // namespace VideoCore
