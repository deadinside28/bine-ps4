// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_STAGE_SIG (stage_sig_census.h).

#include "render/stage_sig_census.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <memory>

#include <xxhash.h>

#include "shim/bb_env.h"

namespace StageSigCensus {
namespace {

struct Last {
    std::uint64_t pgm = 0;
    std::uint64_t ud = 0;
    std::uint64_t generation = 0;
};

// Stage A is one thread; the counters are its own.
struct Counters {
    std::uint64_t stages = 0, bindings = 0, same_ud = 0, same_ud_gen = 0;
    std::uint64_t bindings_same = 0, bindings_same_gen = 0, seen = 0;
};

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_EXP_STAGE_SIG") != 0;
    return on;
}

void Note(std::uint64_t pgm_hash, std::span<const std::uint32_t> user_data,
          std::uint64_t generation, std::uint32_t bindings) {
    thread_local auto last = std::make_unique<std::array<Last, 4096>>();
    thread_local Counters c;
    thread_local std::uint64_t printed = 0;
    const std::uint64_t ud = XXH3_64bits(user_data.data(), user_data.size_bytes());
    Last& slot = (*last)[(pgm_hash * 0x9E3779B97F4A7C15ull) >> 52];
    ++c.stages;
    c.bindings += bindings;
    if (slot.pgm == pgm_hash) {
        ++c.seen;
        if (slot.ud == ud) {
            ++c.same_ud;
            c.bindings_same += bindings;
            if (slot.generation == generation) {
                ++c.same_ud_gen;
                c.bindings_same_gen += bindings;
            }
        }
    }
    slot = {pgm_hash, ud, generation};
    const std::uint64_t now = std::uint64_t(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (now - printed < 5) {
        return;
    }
    if (printed != 0 && c.stages != 0) {
        const auto pct = [](std::uint64_t a, std::uint64_t b) {
            return b ? 100.0 * double(a) / double(b) : 0.0;
        };
        std::printf("Stage sig (5 s): %llu stages, %.1f ring bindings each; program seen before "
                    "%.1f%%; same user data %.1f%% of stages (%.1f%% of bindings), and same "
                    "generation %.1f%% (%.1f%% of bindings)\n",
                    (unsigned long long)c.stages, double(c.bindings) / double(c.stages),
                    pct(c.seen, c.stages), pct(c.same_ud, c.stages),
                    pct(c.bindings_same, c.bindings), pct(c.same_ud_gen, c.stages),
                    pct(c.bindings_same_gen, c.bindings));
    }
    printed = now;
    c = {};
}

} // namespace StageSigCensus
