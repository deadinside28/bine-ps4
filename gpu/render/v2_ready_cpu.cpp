// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_cpu.h"
#include <cstdio>

namespace Vulkan::V2Ready {
void PrintCpuSummary() {
    if (!BbSections::Enabled()) return;
    std::array<double, CpuCount> us{};
    std::array<u64, CpuCount> samples{};
    for (u32 p = 0; p < CpuCount; ++p) {
        const auto ns = cpu_ns[p].exchange(0, std::memory_order_relaxed);
        samples[p] = cpu_samples[p].exchange(0, std::memory_order_relaxed);
        us[p] = samples[p] ? double(ns) / samples[p] / 1000 : 0;
    }
    std::printf("Ready CPU us/draw: A %.3f post %.3f B %.3f sum %.3f; sampled %llu/%llu/%llu (1/64)\n",
        us[CpuA], us[CpuPost], us[CpuB], us[CpuA] + us[CpuPost] + us[CpuB],
        (unsigned long long)samples[CpuA], (unsigned long long)samples[CpuPost],
        (unsigned long long)samples[CpuB]);
}
}
