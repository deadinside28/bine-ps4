// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_reads.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>
#include <x86intrin.h>

#include "render/vk_draw_pipe.h"
#include "render/pass_pool.h"
#include "render/pipeline.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/v2_vertex_pull.h"
#include "shader/info.h"
#include "shim/bb_env.h"

namespace Vulkan::V2ReadyReads {
namespace {

/// One logged Ready draw. The pipeline outlives its queued draws (the cache never frees one while
/// the port runs); the user data is the raw register copy the push block carries.
struct Entry {
    u64 tick = 0;
    const Pipeline* pipeline = nullptr;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
};

/// The read ranges of resolved draws, hashed per granule: 256 bytes for ranges up to 64 KiB (SRT
/// roots are at most 4 KiB, raw constant buffers small), 64 KiB above. A slot holds the newest
/// tick noted over it; old ticks are simply free, so nothing is ever cleared. A collision only
/// makes a store wait longer.
///
/// A range above MaxRangeBytes is not tabled: a 64 KiB granule per step would resolve a 256 MiB
/// storage buffer into 4096 inserts on the first write after the draw, so the cost of one write
/// would follow the size of a buffer, not the number of draws. Such a draw counts as unbounded
/// instead (any write waits for it whole); the limit and the granules inserted are logged.
constexpr u64 MaxRangeBytes = 16_MB;

struct Ranges {
    static constexpr u32 SmallShift = 8;
    static constexpr u32 LargeShift = 16;
    static constexpr u64 SmallLimit = 64_KB;
    static constexpr u32 SmallBits = 18;
    static constexpr u32 LargeBits = 16;
    std::vector<u64> small = std::vector<u64>(1u << SmallBits);
    std::vector<u64> small_summary = std::vector<u64>(1u << LargeBits); ///< per 64 KiB granule
    std::vector<u64> large = std::vector<u64>(1u << LargeBits);
    std::atomic<u64> granules{0}; ///< inserted, the CPU cost of resolving a write's range

    static u64 Slot(u64 granule, u32 bits) {
        return (granule * 0x9E3779B97F4A7C15ull) >> (64 - bits);
    }
    static void Raise(u64& slot, u64 tick) {
        slot = std::max(slot, tick);
    }
    void Note(VAddr address, u64 size, u64 tick) {
        const VAddr end = address + size;
        u64 count = 0;
        if (size <= SmallLimit) {
            for (u64 g = address >> SmallShift; g <= (end - 1) >> SmallShift; ++g) {
                Raise(small[Slot(g, SmallBits)], tick);
                ++count;
            }
            for (u64 g = address >> LargeShift; g <= (end - 1) >> LargeShift; ++g) {
                Raise(small_summary[Slot(g, LargeBits)], tick);
                ++count;
            }
        } else {
            for (u64 g = address >> LargeShift; g <= (end - 1) >> LargeShift; ++g) {
                Raise(large[Slot(g, LargeBits)], tick);
                ++count;
            }
        }
        granules.fetch_add(count, std::memory_order_relaxed);
    }
    /// The newest tick above `done` noted over the range (0 when none).
    u64 Newest(VAddr address, u64 size, u64 done) const {
        const VAddr end = address + size;
        u64 newest = 0;
        for (u64 c = address >> LargeShift; c <= (end - 1) >> LargeShift; ++c) {
            const u64 slot = Slot(c, LargeBits);
            if (large[slot] > done) {
                newest = std::max(newest, large[slot]);
            }
            if (small_summary[slot] <= done) {
                continue;
            }
            const VAddr lo = std::max(address, c << LargeShift);
            const VAddr hi = std::min(end, (c + 1) << LargeShift);
            for (u64 g = lo >> SmallShift; g <= (hi - 1) >> SmallShift; ++g) {
                const u64 tick = small[Slot(g, SmallBits)];
                if (tick > done) {
                    newest = std::max(newest, tick);
                }
            }
        }
        return newest;
    }
};

constexpr u64 RingSize = 1u << 15;

struct State {
    std::unique_ptr<Entry[]> ring = std::make_unique<Entry[]>(RingSize);
    std::atomic<u64> head{0};          ///< written by the recording thread only
    /// The newest tick handed to NoteDraw (before `head` becomes visible): a ring overflow raises
    /// `unknown_tick` to it, so a draw lost from the ring is never under-waited even if the ticks
    /// of the ring are not monotonic (the ring producer is one thread, but a second one would
    /// break the "oldest kept bounds the lost" rule).
    std::atomic<u64> max_noted{0};
    /// Writer side; the mutex only orders stage A (drained) and stage B handing it over.
    std::mutex mutex;
    u64 cursor = 0;
    Ranges ranges;
    /// The newest tick of a draw whose reads are unknown (unresolvable descriptor, a draw
    /// recorded off the sequencer, an entry overwritten before it was resolved): any write waits.
    std::atomic<u64> unknown_tick{0};
    // Statistics (per frame line).
    std::atomic<u64> checks{0}, waits{0}, wait_cycles{0}, resolved{0}, skipped{0}, unknown{0},
        lost{0}, vsharp{0}, worker{0}, probe_ok{0}, probe_bad{0};
    u32 logged = 0;
};

State& GetState() {
    static State* state = new State;
    return *state;
}

void RaiseUnknown(State& s, u64 tick) {
    u64 seen = s.unknown_tick.load(std::memory_order_relaxed);
    while (seen < tick && !s.unknown_tick.compare_exchange_weak(seen, tick, std::memory_order_relaxed)) {
    }
}

/// Notes one draw's reads: the SRT roots its S_LOADs read (bounded by V2Ready::RootSpans at
/// compile time) and the raw V# buffers of its plan, resolved from the same user data and tables
/// the GPU will read. False when a read cannot be bounded. `probe` is the last range noted (the
/// self-check looks it up again), `sharp` says a V# buffer was among them.
bool NoteEntry(Ranges& ranges, const Entry& e, VAddr& probe, bool& sharp) {
    for (const auto* stage : e.pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        const bool vertex = stage->sw_stage == Shader::SwStage::Vertex;
        if (!vertex && stage->sw_stage != Shader::SwStage::Fragment) {
            return false;
        }
        const std::span<const u32> ud = vertex ? std::span<const u32>(e.vs_ud) : std::span<const u32>(e.ps_ud);
        const u32 st = u32(stage->sw_stage);
        const auto& summary = e.pipeline->GetV2StageSummary(st);
        const u32 mask = u32(e.pipeline->ReadyRootMask(st)) | summary.pending_read_mask;
        const auto root_bytes = e.pipeline->ReadyRootBytes(st);
        for (u32 root = 0; root < 16; ++root) {
            if ((mask & (1u << root)) == 0) {
                continue;
            }
            const u32 bytes = std::max(root < root_bytes.size() ? root_bytes[root] : 0u,
                                       root < summary.pending_read_bytes.size()
                                           ? summary.pending_read_bytes[root] : 0u);
            if (root + 1 >= ud.size() || bytes == 0) {
                return false;
            }
            const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
            if (address != 0) {
                ranges.Note(address, bytes, e.tick);
                probe = address;
            }
        }
        for (const auto& desc : e.pipeline->V2Descriptors(st)) {
            if (desc.kind == ShaderV2::DescriptorKind::Constants) {
                const u32 root = desc.source[0];
                if (root + 1 >= ud.size()) {
                    return false;
                }
                const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
                const u64 bytes = u64(desc.immediate[0]) + u64(desc.dwords) * 4;
                if (address != 0 && bytes != 0) {
                    ranges.Note(address, bytes, e.tick);
                    probe = address;
                }
                continue;
            }
            if (desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                continue; // images and samplers are read from the texture cache's copies
            }
            std::array<u32, 8> words{};
            if (desc.dwords < 3 || !V2BindTables::Resolve(desc, ud, words)) {
                return false;
            }
            // As the module computes it (ReadyLoad): a 40-bit base, Gcn::Buffer::GetSize.
            const VAddr base = u64(words[0]) | (u64(words[1] & 0xFFu) << 32);
            const u32 stride = (words[1] >> 16) & 0x3FFFu;
            const u64 size = stride == 0 ? u64(words[2]) : u64(u32(words[2] * stride));
            if (base == 0 || size == 0) {
                continue;
            }
            if (size > MaxRangeBytes) {
                return false;
            }
            ranges.Note(base, size, e.tick);
            probe = base;
            sharp = true;
        }
        // BB_V2_READY_VERTEX_PULL: the vertex data the module loads itself (its V# tables are
        // roots above).
        if (vertex && !V2VertexPull::NoteReads(*e.pipeline, ud, [&](VAddr address, u64 bytes) {
                ranges.Note(address, bytes, e.tick);
            })) {
            return false;
        }
    }
    return true;
}

} // namespace

bool RangesWanted() {
    // BB_PASS_POOL=stream records into segments submitted later: the tick a draw is noted with
    // is not proven to be the one that carries it, so that mode keeps Finish().
    static const bool on = !bb_env_off("BB_V2_READY_WRITE_WAIT") && !PassPool::StreamEnabled();
    return on;
}

void NoteDraw(const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
              const std::array<u32, 16>& ps_ud, u64 tick) {
    if (!RangesWanted()) {
        return;
    }
    State& s = GetState();
    if (DrawPipe::InPassWorker()) {
        // The ring has one producer, the sequencer; a pass worker's draw is waited for whole.
        RaiseUnknown(s, tick);
        return;
    }
    const u64 head = s.head.load(std::memory_order_relaxed);
    Entry& e = s.ring[head & (RingSize - 1)];
    e.tick = tick;
    e.pipeline = &pipeline;
    e.vs_ud = vs_ud;
    e.ps_ud = ps_ud;
    // Before the entry is published: a ring overflow raises `unknown` to the newest tick noted,
    // which must cover every entry it may have lost.
    u64 max = s.max_noted.load(std::memory_order_relaxed);
    while (max < tick && !s.max_noted.compare_exchange_weak(max, tick, std::memory_order_relaxed)) {
    }
    s.head.store(head + 1, std::memory_order_release);
}

u64 NewestOver(Scheduler& scheduler, VAddr address, u64 size) {
    State& s = GetState();
    // The driver ioctl (throttled) and the tick stay out of the lock over the range table: a
    // `done` read a moment early only makes the lookup more conservative.
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    const u64 done = semaphore->KnownGpuTick();
    std::scoped_lock lock{s.mutex};
    s.checks.fetch_add(1, std::memory_order_relaxed);
    const u64 head = s.head.load(std::memory_order_acquire);
    if (head - s.cursor > RingSize) {
        // Entries overwritten before a write resolved them: the oldest one kept does not bound
        // them (a second producer would break the monotonic order), the newest tick ever noted
        // does.
        s.lost.fetch_add(head - RingSize - s.cursor, std::memory_order_relaxed);
        s.cursor = head - RingSize;
        RaiseUnknown(s, s.max_noted.load(std::memory_order_relaxed));
    }
    VAddr probe = 0;
    u64 probe_tick = 0;
    for (; s.cursor < head; ++s.cursor) {
        const Entry& e = s.ring[s.cursor & (RingSize - 1)];
        if (e.tick <= done) {
            s.skipped.fetch_add(1, std::memory_order_relaxed);
            continue; // the GPU has run it: its reads are over
        }
        s.resolved.fetch_add(1, std::memory_order_relaxed);
        VAddr last = 0;
        bool sharp = false;
        if (!NoteEntry(s.ranges, e, last, sharp)) {
            s.unknown.fetch_add(1, std::memory_order_relaxed);
            RaiseUnknown(s, e.tick);
        } else {
            if (sharp) {
                s.vsharp.fetch_add(1, std::memory_order_relaxed);
            }
            if (last != 0) {
                probe = last;
                probe_tick = e.tick;
            }
        }
    }
    u64 newest = s.ranges.Newest(address, size, done);
    if (const u64 unknown = s.unknown_tick.load(std::memory_order_relaxed); unknown > done) {
        newest = std::max(newest, unknown);
    }
    if (ShaderV2::ReadyLog()) {
        // Self-check of the live table: a range just noted (a root or a V# buffer) must be found
        // again at its tick. It only proves Note and Newest agree, not that every read is tabled.
        if (probe != 0) {
            (s.ranges.Newest(probe, 4, done) >= probe_tick ? s.probe_ok : s.probe_bad)
                .fetch_add(1, std::memory_order_relaxed);
        }
        if (s.logged < 24) {
            ++s.logged;
            std::printf("Ready CPU-write check: %#llx+%llu, done tick %llu, queued Ready draws up "
                        "to tick %llu, overlap tick %llu\n",
                        (unsigned long long)address, (unsigned long long)size,
                        (unsigned long long)done,
                        (unsigned long long)(head ? s.ring[(head - 1) & (RingSize - 1)].tick : 0),
                        (unsigned long long)newest);
        }
    }
    return newest > done ? newest : 0;
}

namespace {

/// BB_V2_READY_WRITE_WAIT_TEST=<addr>|<size>: a diagnostic range resolved in addition to the
/// write's own, so the wait branch runs in a scene whose command writes miss every Ready read.
/// `0|0` takes the newest queued Ready draw whatever it reads.
struct WaitTest {
    bool active = false;
    bool newest = false;
    VAddr address = 0;
    u64 size = 0;
};

const WaitTest& GetWaitTest() {
    static const WaitTest test = [] {
        WaitTest t;
        const char* env = bb_env("BB_V2_READY_WRITE_WAIT_TEST");
        if (env == nullptr || *env == '\0') {
            return t;
        }
        char* end = nullptr;
        t.address = VAddr(std::strtoull(env, &end, 16)); // guest addresses are logged in hex
        if (end == env || (*end != '|' && *end != '/')) {
            // Only <address hex>|<size>: a typo must not silently become `0|0`. The document
            // shows it as `<address hex>/<size>` (its table cannot hold a pipe), so both work.
            std::printf("BB_V2_READY_WRITE_WAIT_TEST=%s: not <address hex>|<size>, off\n", env);
            return t;
        }
        char* size_end = nullptr;
        t.size = std::strtoull(end + 1, &size_end, 0);
        if (size_end == end + 1) {
            std::printf("BB_V2_READY_WRITE_WAIT_TEST=%s: no size, off\n", env);
            return t;
        }
        t.newest = t.address == 0 && t.size == 0;
        t.active = t.newest || t.size != 0;
        return t;
    }();
    return test;
}

} // namespace

u64 TestTick(Scheduler& scheduler) {
    const WaitTest& test = GetWaitTest();
    if (!test.active) {
        return 0;
    }
    if (!test.newest) {
        return NewestOver(scheduler, test.address, test.size);
    }
    // The newest queued draw, resolved or not: the write waits for the whole tail of the ring.
    State& s = GetState();
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    const u64 done = semaphore->KnownGpuTick();
    std::scoped_lock lock{s.mutex};
    const u64 head = s.head.load(std::memory_order_acquire);
    u64 newest = s.unknown_tick.load(std::memory_order_relaxed);
    for (u64 c = std::max(s.cursor, head > RingSize ? head - RingSize : 0); c < head; ++c) {
        newest = std::max(newest, s.ring[c & (RingSize - 1)].tick);
    }
    return newest > done ? newest : 0;
}

void NoteWorkerStore(VAddr address, u64 size) {
    State& s = GetState();
    s.worker.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::printf("Ready CPU-write: %#llx+%llu on a pass worker, not waited (the command tasks "
                    "store it after the GPU)\n",
                    (unsigned long long)address, (unsigned long long)size);
    }
}

void NoteWait(u64 cycles) {
    State& s = GetState();
    s.waits.fetch_add(1, std::memory_order_relaxed);
    s.wait_cycles.fetch_add(cycles, std::memory_order_relaxed);
}

void PrintSummary() {
    if (!V2Ready::Available()) {
        return;
    }
    State& s = GetState();
    const u64 checks = s.checks.exchange(0, std::memory_order_relaxed);
    const u64 waits = s.waits.exchange(0, std::memory_order_relaxed);
    const u64 cycles = s.wait_cycles.exchange(0, std::memory_order_relaxed);
    const u64 resolved = s.resolved.exchange(0, std::memory_order_relaxed);
    const u64 skipped = s.skipped.exchange(0, std::memory_order_relaxed);
    const u64 unknown = s.unknown.exchange(0, std::memory_order_relaxed);
    const u64 lost = s.lost.exchange(0, std::memory_order_relaxed);
    const u64 vsharp = s.vsharp.exchange(0, std::memory_order_relaxed);
    const u64 worker = s.worker.exchange(0, std::memory_order_relaxed);
    const u64 granules = s.ranges.granules.exchange(0, std::memory_order_relaxed);
    const u64 probe_ok = s.probe_ok.exchange(0, std::memory_order_relaxed);
    const u64 probe_bad = s.probe_bad.exchange(0, std::memory_order_relaxed);
    std::printf("Ready CPU-write waits (%s): %llu checks, %llu waits (%.1f Mcycles, %llu on "
                "workers); draws resolved %llu, already run %llu, unbounded %llu, lost %llu, "
                "with V# %llu (%llu granules); self-check %llu ok %llu bad\n",
                RangesWanted() ? "ranges" : "finish", (unsigned long long)checks,
                (unsigned long long)waits, double(cycles) / 1e6, (unsigned long long)worker,
                (unsigned long long)resolved, (unsigned long long)skipped,
                (unsigned long long)unknown, (unsigned long long)lost, (unsigned long long)vsharp,
                (unsigned long long)granules, (unsigned long long)probe_ok,
                (unsigned long long)probe_bad);
}

} // namespace Vulkan::V2ReadyReads

namespace Vulkan {

void Rasterizer::WaitForReadyReadsOf(VAddr address, u64 size) {
    if (!V2Ready::Available() || size == 0) {
        return;
    }
    if (DrawPipe::InPassWorker()) {
        // Waiting here would hold the worker's segment (and its own unsubmitted pass). The
        // command tasks store a CPU fallback after the GPU instead; count a store that still
        // gets here so a regression shows. The Finish() of BB_V2_READY_WRITE_WAIT=0 is skipped
        // too: on a worker it would wait for a GPU that is waiting for this pass.
        V2ReadyReads::NoteWorkerStore(address, size);
        return;
    }
    if (!V2ReadyReads::RangesWanted()) {
        // BB_V2_READY_WRITE_WAIT=0: the coarse rule (eb04e8c).
        const u64 start = __rdtsc();
        Finish();
        V2ReadyReads::NoteWait(__rdtsc() - start);
        return;
    }
    const bool on_b = DrawPipe::OnStageB();
    if (draw_pipe && !on_b) {
        // Every Ready draw before this write must be logged: stage B records them.
        DrainDrawPipe();
    }
    // The test range first: NewestOver resolves the queued draws and moves the ring cursor, so
    // `0|0` (the newest queued draw) would find its tail empty after it.
    u64 tick = V2ReadyReads::TestTick(scheduler);
    tick = std::max(tick, V2ReadyReads::NewestOver(scheduler, address, size));
    if (tick == 0 || scheduler.IsFree(tick)) {
        return;
    }
    const u64 start = __rdtsc();
    // Rasterizer::Finish published on both stages, so does this; the function no-ops elsewhere.
    PublishSignals();
    scheduler.Wait(tick); // submits the tick first when it is still being recorded
    V2ReadyReads::NoteWait(__rdtsc() - start);
}

} // namespace Vulkan
