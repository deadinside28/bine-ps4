// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the CPU's time stamp counter, read in order with the code around it.
#pragma once

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/types.h"

namespace Common {

inline u64 FencedRDTSC() {
    _mm_lfence();
    const u64 tsc = __rdtsc();
    _mm_lfence();
    return tsc;
}

} // namespace Common
