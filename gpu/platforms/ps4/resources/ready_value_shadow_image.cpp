// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the T# side of the Ready by-value registry shadow.
#include "resources/ready_value_shadow.h"

#include <cstdio>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#include "resources/ready_image_values.h"
#include "resources/ready_value_registry.h"
#include "resources/ready_value_shadow_stats.h"

namespace BbResources::ReadyValues {

namespace {
constexpr u64 kMismatchLines = 16;
}

void ShadowImageDerived(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                        bool direct_ok, u32 spec_key, u8 bindless_kind, bool is_null) noexcept {
    if (!ShadowEnabled()) {
        return;
    }
    const u64 start = __rdtsc();
    const ImageLookup lookup = LookupImage(words, usage, force_degamma);
    const u64 cycles = __rdtsc() - start;

    ShadowCounters& counters = Shadow();
    counters.image_lookups.fetch_add(1, std::memory_order_relaxed);
    counters.image_cycles.fetch_add(cycles, std::memory_order_relaxed);
    NoteMin(counters.image_min_cycles, cycles);
    if (lookup.hit) {
        counters.image_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (lookup.memo_valid) {
        counters.image_memo_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        NoteMemoMiss(counters.image_memo_miss,
                     MemoMissMask(lookup.value.memo, CaptureValueEpoch()));
    }

    bool mismatch = lookup.value.matched != direct_ok;
    if (!mismatch && direct_ok) {
        mismatch = lookup.value.spec_key != spec_key ||
                   lookup.value.bindless_kind != bindless_kind ||
                   lookup.value.is_null != is_null;
    }
    if (mismatch) {
        counters.image_mismatches.fetch_add(1, std::memory_order_relaxed);
        if (counters.mismatch_lines.fetch_add(1, std::memory_order_relaxed) < kMismatchLines) {
            std::printf("RVR img mismatch: w0=%#x w1=%#x w2=%#x w3=%#x w4=%#x usage=%#x degamma=%u "
                        "direct=%d/%#x/%u/%d registry=%d/%#x/%u/%d\n",
                        words[0], words[1], words[2], words[3], words[4], usage,
                        force_degamma ? 1u : 0u, direct_ok ? 1 : 0, spec_key,
                        u32(bindless_kind), is_null ? 1 : 0, lookup.value.matched ? 1 : 0,
                        lookup.value.spec_key, u32(lookup.value.bindless_kind),
                        lookup.value.is_null ? 1 : 0);
        }
    }
    ReportShadow();
}

void ShadowImageMemo(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                     const MemoFill& fill) noexcept {
    if (!ShadowEnabled()) {
        return;
    }
    if (NoteImageMemo(words, usage, force_degamma, fill)) {
        Shadow().image_memo_notes.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace BbResources::ReadyValues
