// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_SETTLED (settled_census.h).

#include "render/settled_census.h"

#include <array>
#include <chrono>
#include <cstdio>

#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"

namespace SettledCensus {
namespace {

// The recording thread's own; pass workers each keep theirs.
thread_local std::uint32_t flushes = 0, transits = 0, full_begins = 0;

enum Reason : std::uint32_t { Settled, Begin, Transit, Flush, ImageUpload, BufferUpload, Count };
thread_local std::array<std::uint64_t, Count> reasons{};

void Report() {
    thread_local std::uint64_t printed = 0;
    const std::uint64_t now = std::uint64_t(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (now - printed < 5) {
        return;
    }
    std::uint64_t total = 0;
    for (const std::uint64_t n : reasons) {
        total += n;
    }
    if (printed != 0 && total != 0) {
        const auto pct = [&](Reason r) { return 100.0 * double(reasons[r]) / double(total); };
        std::printf("Settled draws (5 s): %llu draws, settled %.1f%%; not: pass begun the slow way "
                    "%.1f%%, image transition %.1f%%, barrier flush %.1f%%, image upload %.1f%%, "
                    "buffer upload %.1f%%\n",
                    (unsigned long long)total, pct(Settled), pct(Begin), pct(Transit), pct(Flush),
                    pct(ImageUpload), pct(BufferUpload));
    }
    printed = now;
    reasons = {};
}

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_EXP_SETTLED") != 0;
    return on;
}

void OnFlush() {
    ++flushes;
}

void OnTransit() {
    ++transits;
}

void OnFullBegin() {
    ++full_begins;
}

Draw::Draw() {
    flushes = transits = full_begins = 0;
    image_bytes = BbStats::image_upload_bytes.load(std::memory_order_relaxed);
    buffer_bytes = BbStats::buffer_upload_bytes.load(std::memory_order_relaxed);
}

Draw::~Draw() {
    // The upload counters are global: another thread's upload in the same window counts here
    // too (an upper bound on the unsettled share).
    Reason reason = Settled;
    if (full_begins != 0) {
        reason = Begin;
    } else if (transits != 0) {
        reason = Transit;
    } else if (flushes != 0) {
        reason = Flush;
    } else if (BbStats::image_upload_bytes.load(std::memory_order_relaxed) != image_bytes) {
        reason = ImageUpload;
    } else if (BbStats::buffer_upload_bytes.load(std::memory_order_relaxed) != buffer_bytes) {
        reason = BufferUpload;
    }
    ++reasons[reason];
    Report();
}

} // namespace SettledCensus
