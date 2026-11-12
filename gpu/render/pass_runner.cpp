// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_runner.h"

#include <algorithm>
#include <cstring>

#include "common/thread.h"
#include "render/rasterizer.h"
#include "render/vk_draw_pipe.h"
#include "shim/bb_env.h"

namespace Vulkan {

void RecordFullBarrier(Scheduler& scheduler) {
    scheduler.EndRendering();
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    });
}

PassRunner::PassRunner(Rasterizer& rasterizer_, Scheduler& scheduler_, DrawPipe& pipe_)
    : rasterizer{rasterizer_}, scheduler{scheduler_}, pipe{pipe_} {
    // BB_PASS_POOL_WORKERS=N (1-4, default 1): worker threads, each running whole passes.
    const u32 count = u32(std::clamp<long long>(bb_env_int("BB_PASS_POOL_WORKERS", 1), 1, 4));
    owners_lock = !bb_env_off("BB_PASS_POOL_LOCK");
    for (u32 i = 0; i < count; ++i) {
        auto lane = std::make_unique<Lane>();
        lane->worker = std::make_unique<Rasterizer::DrawWorker>();
        lanes.push_back(std::move(lane));
    }
    for (auto& lane : lanes) {
        Lane* const raw = lane.get();
        raw->thread = std::jthread{[this, raw](std::stop_token stop) { Run(stop, *raw); }};
    }
}

PassRunner::~PassRunner() {
    for (auto& lane : lanes) {
        lane->thread.request_stop();
        lane->cv.notify_all();
    }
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
    pass->lane = next_lane++ % u32(lanes.size());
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
    Lane& lane = *lanes[raw->lane];
    {
        std::scoped_lock lk{mutex};
        lane.queue.push_back(raw);
    }
    lane.cv.notify_one();
    return raw;
}

void PassRunner::Append(PassJob* pass, const u8* data, u32 size, u64 number) {
    {
        std::scoped_lock lk{mutex};
        pass->packets.push_back({data, size, number, pipe.Hold()});
    }
    lanes[pass->lane]->cv.notify_one();
}

void PassRunner::Close(PassJob* pass) {
    {
        std::scoped_lock lk{mutex};
        pass->closed = true;
    }
    lanes[pass->lane]->cv.notify_one();
}

bool PassRunner::LanesIdle() const {
    return std::ranges::all_of(lanes, [](const auto& lane) { return lane->queue.empty(); });
}

void PassRunner::WaitIdle() {
    std::unique_lock lk{mutex};
    idle_cv.wait(lk, [this] { return LanesIdle(); });
}

void PassRunner::LoadRegisters(Lane& lane, const PassJob& pass) {
    auto& w = *lane.worker;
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

void PassRunner::Run(std::stop_token stop, Lane& lane) {
    Common::SetCurrentThreadName("bb:PassWorker");
    DrawPipe::EnterPassWorker();
    Rasterizer::tls_worker = lane.worker.get();
    std::unique_lock lk{mutex};
    while (!stop.stop_requested()) {
        lane.cv.wait(lk, stop, [&lane] {
            if (lane.queue.empty()) {
                return false;
            }
            PassJob& front = *lane.queue.front();
            return front.next < front.packets.size() || front.closed;
        });
        if (stop.stop_requested()) {
            break;
        }
        PassJob& pass = *lane.queue.front();
        if (pass.next < pass.packets.size()) {
            const PassJob::Packet packet = pass.packets[pass.next++];
            lk.unlock();
            {
                std::unique_lock owners{owners_mutex, std::defer_lock};
                if (owners_lock) {
                    owners.lock();
                }
                if (!pass.entered) {
                    LoadRegisters(lane, pass);
                    scheduler.EnterStream(pass.stream);
                    pass.barriers = {};
                    Runtime::tls_barriers = &pass.barriers;
                    // The pass starts after everything before it in the queue: earlier passes may
                    // have been recorded later on other workers, with their own barrier state.
                    RecordFullBarrier(scheduler);
                    pass.entered = true;
                }
                DrawPipe::SetWorkerPacket(packet.number);
                Rasterizer::RunPassPacket(&rasterizer, packet.data, packet.size);
                DrawPipe::SetWorkerPacket(0);
            }
            pipe.Release(packet.hold);
            lk.lock();
            continue;
        }
        // Closed and run: the segment may be recorded and submitted.
        lk.unlock();
        {
            std::unique_lock owners{owners_mutex, std::defer_lock};
            if (owners_lock) {
                owners.lock();
            }
            Runtime::tls_barriers = nullptr;
            if (scheduler.InStream()) {
                scheduler.SealStream();
            } else if (!pass.entered) {
                // No packets: the reserved segment still has to be ended and released. (A
                // stream a submission inside the pass sealed already is not sealed again.)
                scheduler.EnterStream(pass.stream);
                scheduler.SealStream();
            }
        }
        lk.lock();
        lane.queue.pop_front();
        free_passes.emplace_back(&pass);
        idle_cv.notify_all();
    }
}

} // namespace Vulkan
