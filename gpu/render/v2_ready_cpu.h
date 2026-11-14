// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <atomic>
#include <ctime>
#include "common/types.h"
#include "bbport_sections.h"

namespace Vulkan::V2Ready {
enum CpuPart { CpuA, CpuPost, CpuB, CpuCount };
inline std::array<std::atomic<u64>, CpuCount> cpu_ns{}, cpu_samples{};

/// Sample thread CPU time only under BB_SECTIONS. Blocking waits are excluded and the two
/// clock reads are paid once in 64 calls; ordinary FPS runs perform no clock reads.
struct CpuScope {
    CpuPart part;
    bool keep;
    u64 start = 0;
    CpuScope(CpuPart part_, bool wanted, bool keep_ = true) : part{part_}, keep{keep_} {
#ifndef _WIN32
        static thread_local std::array<u32, CpuCount> serial{};
        if (wanted && BbSections::Enabled() && (++serial[part] & 63u) == 0) start = Now();
#endif
    }
    ~CpuScope() {
        if (start && keep) {
            cpu_ns[part].fetch_add(Now() - start, std::memory_order_relaxed);
            cpu_samples[part].fetch_add(1, std::memory_order_relaxed);
        }
    }
    static u64 Now() {
#ifndef _WIN32
        timespec ts;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        return u64(ts.tv_sec) * 1000000000u + u64(ts.tv_nsec);
#else
        return 0;
#endif
    }
};
void PrintCpuSummary();
}
