// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport pass pool (docs/PASS_POOL.ru.md): the thread that runs a pass's packets. Stage B (the
// sequencer) opens a pass, appends its packets as they arrive and closes it; the worker runs them
// in order into the pass's reserved command segment, seals it and releases the packets' ring hold.
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/multi_draw.h"
#include "render/rasterizer.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/image.h"

namespace Vulkan {

class DrawPipe;

/// A memory barrier between everything recorded before it in the stream and everything after.
void RecordFullBarrier(Scheduler& scheduler);

/// One pass handed to the worker.
struct PassJob {
    u64 order = 0; ///< the sequencer's count of passes opened (PassDeps)
    u64 epoch = 0; ///< the guest submission it belongs to (BB_EXP_SUBMIT_NO_WAIT)
    Scheduler::RecordStream prologue; ///< the stitcher's transitions and barrier before the pass
    Scheduler::RecordStream stream;
    VideoCore::Image::LayoutShadows shadows; ///< the image layouts the pass saw
    VideoCore::ImageContent::Transaction content; ///< private content until ordered publication
    u64 tick = 0; ///< the submission its segment is in (its signals wait for it)
    std::vector<PassTasks::Signal> signals; ///< made by its worker, queued at its stitch
    std::vector<u64> held; ///< DrawPipe holds of the packets that made them, released at the stitch
    bool sealed = false; ///< its body is sealed (stitch_mutex)
    Runtime::BarrierStream barriers; ///< accesses and transitions since the pass's first barrier
    struct Packet {
        const u8* data;
        u32 size;
        u64 number;
        u64 hold; ///< DrawPipe::Hold of this packet, released once it ran
    };
    std::vector<Packet> packets; ///< guarded by PassRunner::mutex
    size_t next = 0;             ///< worker only
    bool entered = false;        ///< worker only: it recorded into the stream
    bool closed = false;         ///< guarded by PassRunner::mutex
    u32 lane = 0;                ///< the worker thread that runs it
    // The registers at the pass's start: the blocks written since the last CLEAR_STATE (all of
    // them before the first one).
    bool snap_all = false;
    std::vector<u16> snap_blocks;
    std::vector<u32> snap_words;
};

class PassRunner {
public:
    PassRunner(Rasterizer& rasterizer, Scheduler& scheduler, DrawPipe& pipe);
    ~PassRunner();

    /// Sequencer: a new pass starting with the registers `regs` (`touched` since the last
    /// CLEAR_STATE). Reserves its command segment; null (nothing changed) when no segment is free,
    /// and the packets then run on the sequencer.
    /// `ordered` (BB_EXP_POOL_ORDERED_LANE): the pass goes to the first lane, which runs the frame's
    /// in-order passes one after another (the upscaler follows them there); the others take the
    /// rest round-robin.
    PassJob* Open(const Gcn::Regs& regs, const Gcn::RegTouched& touched, bool ordered = false);
    /// Sequencer, inside the packet's handler: a packet of the open pass, `number` its DrawPipe
    /// packet number. The ring holds its bytes (and counts it as not run) until the worker ran it.
    void Append(PassJob* pass, const u8* data, u32 size, u64 number);
    /// Sequencer: no more packets for the pass.
    void Close(PassJob* pass);
    /// Sequencer, BB_EXP_SUBMIT_NO_WAIT: a guest submission ended without waiting for the workers.
    /// A pass of a later one starts recording once every pass of the earlier ones is stitched
    /// (the wait moves from the sequencer to the workers, before their segments are entered).
    void NextSubmission() {
        ++submission_epoch;
    }
    /// Sequencer: waits until every pass handed over is run and sealed.
    void WaitIdle();

private:
    struct Lane;
    void Run(std::stop_token stop, Lane& lane);
    void LoadRegisters(Lane& lane, const PassJob& pass);
    /// The pass's body is sealed: it and every sealed pass after it in order are stitched.
    void Finished(PassJob& pass);
    void Stitch(PassJob& pass);
    [[nodiscard]] bool LanesIdle() const;

    Rasterizer& rasterizer;
    Scheduler& scheduler;
    DrawPipe& pipe;
    std::mutex mutex;
    std::condition_variable_any idle_cv; ///< a pass finished
    std::vector<std::unique_ptr<PassJob>> free_passes; ///< mutex
    /// One worker thread: its passes (oldest first, mutex), its own packet state, registers and
    /// memos (Rasterizer::tls_worker on its thread).
    struct Lane {
        u32 index = 0; ///< 1.. (0 is stage B): the image binding marks it uses
        std::condition_variable_any cv; ///< new packets or passes
        std::deque<PassJob*> queue;
        std::unique_ptr<Rasterizer::DrawWorker> worker;
        std::jthread thread;
    };
    std::vector<std::unique_ptr<Lane>> lanes;
    u32 next_lane = 0; ///< sequencer
    u64 opened = 0; ///< passes opened (PassJob::order)
    u64 submission_epoch = 0; ///< sequencer only (NextSubmission)
    bool epoch_order = false;  ///< BB_EXP_SUBMIT_NO_WAIT
    bool ordered_lane = false; ///< BB_EXP_POOL_ORDERED_LANE: the first lane takes only in-order passes
    /// BB_PASS_POOL_LOCK (default on): the draw path's shared owners (caches, barrier tracking)
    /// are not thread-safe yet; the workers run their packets one at a time.
    /// Passes in the segments' order not stitched yet (stitch_mutex).
    std::mutex stitch_mutex;
    std::deque<PassJob*> order;
    std::condition_variable_any stitched_cv; ///< a pass was stitched (stitch_mutex)
    bool ordered = false; ///< BB_PASS_POOL_ORDERED
    bool content_transactions = false; ///< BB_EXP_PASS_CONTENT, ordered reference mode initially
    u64 content_passes = 0, content_cells = 0; ///< stitch_mutex, experimental publication counts
    bool content_observe = false; ///< BB_EXP_PASS_CONTENT=2
    struct { u64 passes = 0, cells = 0, uploads = 0, over_writes = 0, dirty_skipped = 0; } content_conflicts; ///< stitch_mutex
    std::mutex owners_mutex;
    bool owners_lock = true;
    bool lock_per_call = false; ///< BB_PASS_POOL_LOCK=calls
};

} // namespace Vulkan
