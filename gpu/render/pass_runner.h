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
#include "render/multi_draw.h"
#include "render/scheduler.h"

namespace Vulkan {

class Rasterizer;
class DrawPipe;

class PassRunner {
public:
    PassRunner(Rasterizer& rasterizer, Scheduler& scheduler, DrawPipe& pipe);
    ~PassRunner();

    struct Pass;
    /// Sequencer: a new pass. Reserves its command segment; null (nothing changed) when no
    /// segment is free, and the packets then run on the sequencer.
    Pass* Open();
    /// Sequencer, inside the packet's handler: a packet of the open pass, `number` its DrawPipe
    /// packet number. The ring holds its bytes (and counts it as not run) until the worker ran it.
    void Append(Pass* pass, const u8* data, u32 size, u64 number);
    /// Sequencer: no more packets for the pass.
    void Close(Pass* pass);
    /// Sequencer: waits until every pass handed over is run and sealed.
    void WaitIdle();

    struct Pass {
        Scheduler::RecordStream stream;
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
    };

private:
    void Run(std::stop_token stop);

    Rasterizer& rasterizer;
    Scheduler& scheduler;
    DrawPipe& pipe;
    std::mutex mutex;
    std::condition_variable_any cv;      ///< new packets or passes for the worker
    std::condition_variable_any idle_cv; ///< a pass finished
    std::deque<Pass*> queue;             ///< passes not finished, oldest first (mutex)
    std::vector<std::unique_ptr<Pass>> free_passes; ///< mutex
    std::jthread thread;
};

} // namespace Vulkan
