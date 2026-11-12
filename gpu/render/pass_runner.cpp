// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_runner.h"

#include <cstring>

#include "common/thread.h"
#include "render/rasterizer.h"
#include "render/vk_draw_pipe.h"

namespace Vulkan {

PassRunner::PassRunner(Rasterizer& rasterizer_, Scheduler& scheduler_, DrawPipe& pipe_)
    : rasterizer{rasterizer_}, scheduler{scheduler_}, pipe{pipe_},
      worker{std::make_unique<Rasterizer::DrawWorker>()} {
    thread = std::jthread{[this](std::stop_token stop) { Run(stop); }};
}

PassRunner::~PassRunner() {
    thread.request_stop();
    cv.notify_all();
}

PassJob* PassRunner::Open(const Gcn::Regs& regs, const Gcn::RegTouched& touched) {
    std::unique_ptr<PassJob> pass;
    {
        std::scoped_lock lk{mutex};
        if (!free_passes.empty()) {
            pass = std::move(free_passes.back());
            free_passes.pop_back();
        }
    }
    if (!pass) {
        pass = std::make_unique<PassJob>();
    }
    if (!scheduler.ReservePassSegment(pass->stream)) {
        std::scoped_lock lk{mutex};
        free_passes.push_back(std::move(pass));
        return nullptr;
    }
    pass->packets.clear();
    pass->next = 0;
    pass->entered = false;
    pass->closed = false;
    pass->snap_all = touched.all;
    pass->snap_blocks.clear();
    pass->snap_words.clear();
    if (touched.all) {
        pass->snap_words.assign(regs.reg_array.begin(), regs.reg_array.end());
    } else {
        touched.marks.ForEachBlock([&](size_t block) {
            pass->snap_blocks.push_back(u16(block));
            const u32* from = regs.reg_array.data() + block * Gcn::RegDirty::BlockWords;
            pass->snap_words.insert(pass->snap_words.end(), from,
                                    from + Gcn::RegDirty::BlockWords);
        });
    }
    PassJob* const raw = pass.release();
    {
        std::scoped_lock lk{mutex};
        queue.push_back(raw);
    }
    cv.notify_one();
    return raw;
}

void PassRunner::Append(PassJob* pass, const u8* data, u32 size, u64 number) {
    {
        std::scoped_lock lk{mutex};
        pass->packets.push_back({data, size, number, pipe.Hold()});
    }
    cv.notify_one();
}

void PassRunner::Close(PassJob* pass) {
    {
        std::scoped_lock lk{mutex};
        pass->closed = true;
    }
    cv.notify_one();
}

void PassRunner::WaitIdle() {
    std::unique_lock lk{mutex};
    idle_cv.wait(lk, [this] { return queue.empty(); });
}

void PassRunner::LoadRegisters(const PassJob& pass) {
    auto& w = *worker;
    if (pass.snap_all) {
        std::memcpy(w.pipe_regs.reg_array.data(), pass.snap_words.data(),
                    pass.snap_words.size() * sizeof(u32));
        w.pipe_touched.all = true;
        return;
    }
    Gcn::ResetRegs(w.pipe_regs, w.pipe_touched);
    for (size_t i = 0; i < pass.snap_blocks.size(); ++i) {
        std::memcpy(w.pipe_regs.reg_array.data() + pass.snap_blocks[i] * Gcn::RegDirty::BlockWords,
                    pass.snap_words.data() + i * Gcn::RegDirty::BlockWords,
                    Gcn::RegDirty::BlockWords * sizeof(u32));
        w.pipe_touched.marks.blocks.set(pass.snap_blocks[i]);
    }
}

void PassRunner::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:PassWorker");
    DrawPipe::EnterPassWorker();
    Rasterizer::tls_worker = worker.get();
    std::unique_lock lk{mutex};
    while (!stop.stop_requested()) {
        cv.wait(lk, stop, [this] {
            if (queue.empty()) {
                return false;
            }
            PassJob& front = *queue.front();
            return front.next < front.packets.size() || front.closed;
        });
        if (stop.stop_requested()) {
            break;
        }
        PassJob& pass = *queue.front();
        if (pass.next < pass.packets.size()) {
            const PassJob::Packet packet = pass.packets[pass.next++];
            lk.unlock();
            if (!pass.entered) {
                LoadRegisters(pass);
                scheduler.EnterStream(pass.stream);
                pass.entered = true;
            }
            DrawPipe::SetWorkerPacket(packet.number);
            Rasterizer::RunPassPacket(&rasterizer, packet.data, packet.size);
            DrawPipe::SetWorkerPacket(0);
            pipe.Release(packet.hold);
            lk.lock();
            continue;
        }
        // Closed and run: the segment may be recorded and submitted, the packets released.
        lk.unlock();
        if (scheduler.InStream()) {
            scheduler.SealStream();
        } else if (!pass.entered) {
            // No packets: the reserved segment still has to be ended and released. (A stream a
            // submission inside the pass sealed already is not sealed again.)
            scheduler.EnterStream(pass.stream);
            scheduler.SealStream();
        }
        lk.lock();
        queue.pop_front();
        free_passes.emplace_back(&pass);
        idle_cv.notify_all();
    }
}

} // namespace Vulkan
