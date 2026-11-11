// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_PASS_MT=1, pass-aligned recording segments and the pass preflight (docs/PASS_MT.md).

#include "render/pass_mt.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "gnm_lib/bbport_gnm_consts.h"
#include "memory/chunk_epoch.h"
#include "render/pass_worker_pool.h"
#include "shim/bb_env.h"

namespace Vulkan::PassMt {
namespace {
/// Called by stage B only (the scheduler's producer and the draw recording thread are the
/// same thread), so plain counters are enough.
struct Counters {
    std::uint64_t passes = 0, draws = 0;
    std::uint64_t cuts = 0, cut_bytes = 0;
    std::uint64_t shown_passes = 0, shown_draws = 0, shown_cuts = 0;
    std::uint64_t preflights = 0, preflight_slices = 0;
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
};
Counters counters;
/// Written by pool tasks too.
std::atomic<std::uint64_t> preflight_failed{0};
std::atomic<std::uint64_t> fast_lookups{0}, fast_hits{0};

/// The slices of the pass being recorded, for the next NotePass. The producer is one thread, but
/// a guarded record costs nothing while BB_PASS_MT=0 (NoteSlice is not called then) and keeps a
/// future pass worker safe.
std::mutex pending_mutex;
PassSlices pending;
bool pending_generation_moved = false;
bool pending_has_start = false; ///< pending.generation came from NotePassStart (pre-bind)
std::atomic<u64> draw_start_generation{0};
std::atomic<bool> have_draw_start{false};
/// The last two passes' stamps, stage B's to consult (BB_PASS_WORKERS only). Owned by the
/// producer thread; a pool task keeps its own reference while it validates.
std::shared_ptr<PassPreflightStamp> recent[2];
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
                "preflight %llu passes/%llu slices, %llu stale, hit %llu/%llu\n",
                static_cast<double>(passes) / seconds,
                passes ? static_cast<double>(draws) / static_cast<double>(passes) : 0.0,
                counters.cuts ? static_cast<double>(counters.cut_bytes) / 1024.0 /
                                    static_cast<double>(counters.cuts)
                              : 0.0,
                static_cast<double>(counters.cuts - counters.shown_cuts) / seconds,
                static_cast<unsigned long long>(counters.preflights),
                static_cast<unsigned long long>(counters.preflight_slices),
                static_cast<unsigned long long>(preflight_failed.load()),
                static_cast<unsigned long long>(fast_hits.load()),
                static_cast<unsigned long long>(fast_lookups.load()));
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
    // Default on: a segment always ends at a render-pass boundary, never inside an open pass.
    // BB_PASS_WORKERS keeps its own default of 0 (the pool is opt-in), so this adds no thread.
    static const bool on = !bb_env_off("BB_PASS_MT");
    return on;
}

void NoteCut(std::uint64_t bytes) {
    ++counters.cuts;
    counters.cut_bytes += bytes;
    Report();
}

namespace {
/// Validates a closed pass's record; with a pool it becomes a stamp checked on a worker.
void CloseRecord(const PassSlices& record, bool generation_moved, u64 boundary_generation,
                 bool have_boundary_generation) {
    if (record.num_slices == 0) {
        return;
    }
    ++counters.preflights;
    counters.preflight_slices += record.num_slices;
    const u64 generation = have_boundary_generation ? boundary_generation : record.generation;
    if (Pool() == nullptr) {
        const Check check = generation_moved ? Check{SliceFault::GenerationMoved, 0}
                                             : CheckPass(record, generation, 1);
        if (!check.Ok()) {
            NotePreflightStale();
        }
        return;
    }
    auto stamp = std::make_shared<PassPreflightStamp>(record);
    if (generation_moved) {
        stamp->check = {SliceFault::GenerationMoved, 0};
        NotePreflightStale();
        stamp->state.store(PassPreflightStamp::Stale, std::memory_order_release);
    } else {
        SubmitPreflight(stamp, generation);
    }
    recent[1] = std::move(recent[0]);
    recent[0] = std::move(stamp);
}

/// Takes the pending record out under the lock. `next_start`: the generation the pass that begins
/// now started from (NotePass), or none (FinishSubmission).
void CloseOpenPass(bool begins_pass) {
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
        pending_has_start = false;
        boundary_generation = current_generation;
        have_boundary_generation = have_generation;
        if (begins_pass && have_draw_start.load(std::memory_order_relaxed)) {
            // Before the first BindResources of the pass's first draw, not after it.
            pending.generation = draw_start_generation.load(std::memory_order_relaxed);
            pending_has_start = true;
        }
    }
    CloseRecord(record, generation_moved, boundary_generation, have_boundary_generation);
}
} // namespace

void NotePass() {
    ++counters.passes;
    CloseOpenPass(true);
    Report();
}

void NotePassStart(u64 generation) {
    draw_start_generation.store(generation, std::memory_order_relaxed);
    have_draw_start.store(true, std::memory_order_relaxed);
}

void FinishSubmission() {
    if (have_draw_start.load(std::memory_order_relaxed)) {
        NoteGeneration(draw_start_generation.load(std::memory_order_relaxed));
    }
    CloseOpenPass(false);
    Report();
}

void NotePreflightStale() {
    preflight_failed.fetch_add(1, std::memory_order_relaxed);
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
    u32 threads = std::min<u32>(std::clamp<u32>(workers, 1, 8), pass.num_slices);
    PassWorkerPool* const pool = Pool();
    // Without the pool (BB_PASS_WORKERS=0), or from inside it, the ranges run on this thread:
    // no thread is created for a check, and a pool task never waits on its own pool.
    if (threads == 1 || pool == nullptr || pool->OnWorkerThread()) {
        return CheckRange(pass, 0, pass.num_slices);
    }
    std::vector<Check> results(threads, Check{SliceFault::None, pass.num_slices});
    const auto work = [&](u32 index) {
        const u32 begin = index * pass.num_slices / threads;
        const u32 end = (index + 1) * pass.num_slices / threads;
        results[index] = CheckRange(pass, begin, end);
    };
    std::mutex done_mutex;
    std::condition_variable done_cv;
    u32 remaining = threads - 1;
    for (u32 i = 1; i < threads; ++i) {
        pool->Submit([&, i] {
            work(i);
            std::scoped_lock lock{done_mutex};
            if (--remaining == 0) {
                done_cv.notify_one();
            }
        });
    }
    work(0);
    {
        std::unique_lock lock{done_mutex};
        done_cv.wait(lock, [&] { return remaining == 0; });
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
    if (!pending_has_start && pending.num_slices == 0) {
        pending.generation = generation; // no draw start was noted (first pass, tests)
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

bool PreflightActive() {
    return recent[0] != nullptr;
}

bool PreflightHolds(u64 stored, VAddr address, u64 size, u64 generation) {
    if (!recent[0] || BbMem::ChunkEpoch::GetMode() != BbMem::ChunkEpoch::Mode::On) {
        return false;
    }
    for (const auto& stamp : recent) {
        if (!stamp || stamp->state.load(std::memory_order_acquire) != PassPreflightStamp::Holds ||
            stamp->pass.generation != generation) {
            continue;
        }
        const Slice* slice = stamp->Find(address, size);
        if (!slice || slice->stamp != stored) {
            continue;
        }
        fast_lookups.fetch_add(1, std::memory_order_relaxed);
        // The worker saw the slice's stamp hold with its range write-trapped (Covers and Trapped),
        // and a lifted trap bumps its chunks: comparing the digest alone is what is left to do.
        const bool holds = (stored & BbMem::ChunkEpoch::GlobalFlag)
                               ? stored == (BbMem::cpu_change_epoch.load(std::memory_order_acquire) |
                                            BbMem::ChunkEpoch::GlobalFlag)
                               : BbMem::ChunkEpoch::Digest(address, size) == stored;
        if (holds) {
            fast_hits.fetch_add(1, std::memory_order_relaxed);
        }
        return holds;
    }
    return false;
}

void WaitPreflights() {
    if (PassWorkerPool* pool = Pool()) {
        pool->WaitIdle();
    }
}

Stats GetStats() {
    return {counters.preflights,    counters.preflight_slices,       preflight_failed.load(),
            fast_lookups.load(),    fast_hits.load()};
}

} // namespace Vulkan::PassMt
