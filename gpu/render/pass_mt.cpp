// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_PASS_MT=1, pass-aligned recording segments and the pass preflight (docs/PASS_MT.md).

#include "render/pass_mt.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

#include "gnm_lib/bbport_gnm_consts.h"
#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

namespace Vulkan::PassMt {
namespace {
/// Called by stage B only (the scheduler's producer and the draw recording thread are the
/// same thread), so plain counters are enough.
struct Counters {
    std::uint64_t passes = 0, draws = 0;
    std::uint64_t cuts = 0, cut_bytes = 0;
    std::uint64_t shown_passes = 0, shown_draws = 0, shown_cuts = 0;
    std::uint64_t preflights = 0, preflight_slices = 0, preflight_failed = 0;
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
};
Counters counters;

/// The slices of the pass being recorded, for the next NotePass. The producer is one thread, but
/// a guarded record costs nothing while BB_PASS_MT=0 (NoteSlice is not called then) and keeps a
/// future pass worker safe.
std::mutex pending_mutex;
PassSlices pending;
bool pending_generation_moved = false;
u64 current_generation = 0; ///< NoteGeneration: what the next pass boundary sees
bool have_generation = false;

void Report() {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - counters.window).count();
    if (seconds < 10.0) {
        return;
    }
    const std::uint64_t passes = counters.passes - counters.shown_passes;
    const std::uint64_t draws = counters.draws - counters.shown_draws;
    std::printf("Pass MT: %.0f passes/s, %.2f draws a pass, %.1f KiB a cut (%.0f cuts/s), "
                "preflight %llu passes/%llu slices, %llu stale\n",
                static_cast<double>(passes) / seconds,
                passes ? static_cast<double>(draws) / static_cast<double>(passes) : 0.0,
                counters.cuts ? static_cast<double>(counters.cut_bytes) / 1024.0 /
                                    static_cast<double>(counters.cuts)
                              : 0.0,
                static_cast<double>(counters.cuts - counters.shown_cuts) / seconds,
                static_cast<unsigned long long>(counters.preflights),
                static_cast<unsigned long long>(counters.preflight_slices),
                static_cast<unsigned long long>(counters.preflight_failed));
    counters.shown_passes = counters.passes;
    counters.shown_draws = counters.draws;
    counters.shown_cuts = counters.cuts;
    counters.window = now;
}

Check CheckRange(const PassSlices& pass, u32 begin, u32 end) {
    for (u32 i = begin; i < end; ++i) {
        const Slice& slice = pass.slices[i];
        if (slice.size == 0) {
            return {SliceFault::Empty, i};
        }
        if (slice.address >= BbMem::ChunkEpoch::Limit ||
            slice.size > BbMem::ChunkEpoch::Limit - slice.address) {
            return {SliceFault::OutOfRange, i};
        }
        if (!BbMem::ChunkEpoch::StampHolds(slice.stamp, slice.address, slice.size)) {
            return {SliceFault::StampMoved, i};
        }
    }
    return {SliceFault::None, end};
}
} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_PASS_MT");
    return on;
}

void NoteCut(std::uint64_t bytes) {
    ++counters.cuts;
    counters.cut_bytes += bytes;
    Report();
}

void NotePass() {
    ++counters.passes;
    PassSlices record;
    bool generation_moved = false;
    u64 boundary_generation = 0;
    bool have_boundary_generation = false;
    {
        std::scoped_lock lock{pending_mutex};
        record = pending;
        generation_moved = pending_generation_moved;
        pending = {};
        pending_generation_moved = false;
        boundary_generation = current_generation;
        have_boundary_generation = have_generation;
    }
    if (record.num_slices != 0) {
        ++counters.preflights;
        counters.preflight_slices += record.num_slices;
        Check check;
        if (generation_moved) {
            check.fault = SliceFault::GenerationMoved;
        } else {
            // Threads only for one pass in 32: the diagnostic mode must not create them for
            // every (small) pass. The unit test always asks for several workers.
            const u32 workers = record.num_slices >= 16 && (counters.passes & 31) == 0 ? 2 : 1;
            const u64 generation = have_boundary_generation ? boundary_generation : record.generation;
            check = CheckPass(record, generation, workers);
        }
        if (!check.Ok()) {
            ++counters.preflight_failed;
        }
    }
    Report();
}

void NoteDraw() {
    ++counters.draws;
}

u64 CaptureStamp(VAddr address, u64 size) {
    return BbMem::ChunkEpoch::StampNow(address, size);
}

u64 GenerationNow(u64 unmaps_queued, u64 layer_generation, u64 source_version) {
    return BbGnmConsts::MakeChunkCacheGeneration(unmaps_queued, layer_generation, source_version);
}

Check CheckPass(const PassSlices& pass, u64 current_generation, u32 workers) {
    if (pass.num_slices > MaxSlices) {
        return {SliceFault::InvalidCount, MaxSlices};
    }
    if (pass.generation != current_generation) {
        return {SliceFault::GenerationMoved, 0};
    }
    if (pass.num_slices == 0) {
        return {SliceFault::None, 0};
    }
    const u32 threads = std::min<u32>(std::clamp<u32>(workers, 1, 8), pass.num_slices);
    if (threads == 1) {
        return CheckRange(pass, 0, pass.num_slices);
    }
    std::vector<Check> results(threads, Check{SliceFault::None, pass.num_slices});
    const auto work = [&](u32 index) {
        const u32 begin = index * pass.num_slices / threads;
        const u32 end = (index + 1) * pass.num_slices / threads;
        results[index] = CheckRange(pass, begin, end);
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (u32 i = 1; i < threads; ++i) {
        pool.emplace_back(work, i);
    }
    work(0);
    for (auto& thread : pool) {
        thread.join();
    }
    Check merged{SliceFault::None, pass.num_slices};
    for (const Check& result : results) {
        if (!result.Ok() && result.slice < merged.slice) {
            merged = result;
        }
    }
    return merged;
}

void NoteSlice(VAddr address, u64 size, u64 generation) {
    if (size == 0 || address >= BbMem::ChunkEpoch::Limit ||
        size > BbMem::ChunkEpoch::Limit - address) {
        return;
    }
    std::scoped_lock lock{pending_mutex};
    // Before the duplicate check: a generation move is a property of the pass even when the only
    // ranges seen after it were already recorded.
    if (pending.num_slices == 0) {
        pending.generation = generation;
    } else if (pending.generation != generation) {
        pending_generation_moved = true;
    }
    for (u32 i = 0; i < pending.num_slices; ++i) {
        if (pending.slices[i].address == address && pending.slices[i].size == size) {
            return; // the first stamp is the one to check
        }
    }
    if (pending.num_slices >= MaxSlices) {
        return;
    }
    Slice& slice = pending.slices[pending.num_slices++];
    slice.address = address;
    slice.size = size;
    slice.stamp = CaptureStamp(address, size);
}

void NoteGeneration(u64 generation) {
    std::scoped_lock lock{pending_mutex};
    current_generation = generation;
    have_generation = true;
}

Stats GetStats() {
    return {counters.preflights, counters.preflight_slices, counters.preflight_failed};
}

} // namespace Vulkan::PassMt
