// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_journal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include "shim/bb_env.h"

namespace Vulkan::PassJournal {
namespace {
std::mutex mutex;
History history;
Summary totals;
auto last_report = std::chrono::steady_clock::now();
} // namespace

thread_local std::uint64_t current = 0;

bool Enabled() {
    static const bool enabled = bb_env_on("BB_EXP_PASS_JOURNAL") != 0;
    return enabled;
}

void Open(std::uint64_t order) {
    std::scoped_lock lk{mutex};
    history.Open(order);
}

void Record(std::uint64_t order, Kind kind, std::uint64_t address, std::uint64_t size,
            std::uintptr_t backing) {
    std::scoped_lock lk{mutex};
    history.Note(order, kind, address, size, backing);
}

void Stitch(std::uint64_t order) {
    std::scoped_lock lk{mutex};
    const Summary result = history.Stitch(order);
    totals.passes += result.passes;
    totals.reads += result.reads;
    totals.uploads += result.uploads;
    totals.writes += result.writes;
    totals.stale_uploads += result.stale_uploads;
    totals.unpublished_uploads += result.unpublished_uploads;
    totals.future_writes += result.future_writes;
    totals.aliases += result.aliases;
    for (const auto& example : result.examples) {
        if (std::ranges::count(totals.examples, example.hazard, &Example::hazard) < 2) {
            totals.examples.push_back(example);
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_report < std::chrono::seconds(5)) { return; }
    std::printf("Pass journal (observe only): %llu passes, %llu reads, %llu uploads, %llu writes; "
                "stale uploads %llu, unpublished uploads %llu, future writes %llu, aliases %llu\n",
                (unsigned long long)totals.passes, (unsigned long long)totals.reads,
                (unsigned long long)totals.uploads, (unsigned long long)totals.writes,
                (unsigned long long)totals.stale_uploads,
                (unsigned long long)totals.unpublished_uploads,
                (unsigned long long)totals.future_writes, (unsigned long long)totals.aliases);
    for (const auto& e : totals.examples) {
        std::printf("  pass %llu vs %llu: hazard %u at %#llx + %#llx, same backing %d\n",
                    (unsigned long long)e.pass, (unsigned long long)e.other, unsigned(e.hazard),
                    (unsigned long long)e.address, (unsigned long long)e.size, int(e.same_backing));
    }
    totals = {};
    last_report = now;
}

void Clear() {
    std::scoped_lock lk{mutex};
    history.Clear();
}
} // namespace Vulkan::PassJournal
