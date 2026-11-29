// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the S# side of the Ready by-value registry shadow.
#include "resources/ready_value_shadow.h"

#include <cstdio>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#include "resources/ready_sampler_values.h"
#include "resources/ready_value_registry.h"
#include "resources/ready_value_shadow_stats.h"

namespace BbResources::ReadyValues {

namespace {
constexpr u64 kMismatchLines = 16;
}

void ShadowSamplerDerived(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                          bool direct_ok, u32 spec_key, bool is_null,
                          bool apply_scene_mip_bias) noexcept {
    if (!ShadowEnabled()) {
        return;
    }
    const u64 start = __rdtsc();
    const SamplerLookup lookup = LookupSampler(words, usage, sampler_edits, apply_scene_mip_bias);
    const u64 cycles = __rdtsc() - start;

    ShadowCounters& counters = Shadow();
    counters.sampler_lookups.fetch_add(1, std::memory_order_relaxed);
    counters.sampler_cycles.fetch_add(cycles, std::memory_order_relaxed);
    NoteMin(counters.sampler_min_cycles, cycles);
    if (lookup.hit) {
        counters.sampler_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (lookup.memo_valid) {
        counters.sampler_memo_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        NoteMemoMiss(counters.sampler_memo_miss,
                     MemoMissMask(lookup.value.memo, CaptureValueEpoch()));
    }

    bool mismatch = lookup.value.matched != direct_ok;
    if (!mismatch && direct_ok) {
        mismatch = lookup.value.spec_key != spec_key || lookup.value.is_null != is_null;
    }
    if (mismatch) {
        counters.sampler_mismatches.fetch_add(1, std::memory_order_relaxed);
        if (counters.mismatch_lines.fetch_add(1, std::memory_order_relaxed) < kMismatchLines) {
            std::printf("RVR smp mismatch: w0=%#x w1=%#x w2=%#x w3=%#x usage=%#x edits=%#x "
                        "direct=%d/%#x/%d registry=%d/%#x/%d\n",
                        words[0], words[1], words[2], words[3], usage, sampler_edits,
                        direct_ok ? 1 : 0, spec_key, is_null ? 1 : 0,
                        lookup.value.matched ? 1 : 0, lookup.value.spec_key,
                        lookup.value.is_null ? 1 : 0);
        }
    }
    ReportShadow();
}

void ShadowSamplerMemo(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                       const MemoFill& fill, bool apply_scene_mip_bias) noexcept {
    if (!ShadowEnabled()) {
        return;
    }
    if (NoteSamplerMemo(words, usage, sampler_edits, fill, apply_scene_mip_bias)) {
        Shadow().sampler_memo_notes.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace BbResources::ReadyValues
