// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_runner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <execinfo.h>
#include <filesystem>
#include <sys/syscall.h>
#include <pthread.h>
#include <unistd.h>
#include <cstring>

#include "common/thread.h"
#include "render/pass_deps.h"
#include "render/pass_journal.h"
#include "render/pass_pool_caches_lock.h"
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
    // BB_PASS_POOL_LOCK=calls: the owners lock only for each call into the shared caches
    // (PassPoolCaches::CallScope), not for a worker's whole packet: the workers run in parallel.
    if (const char* lock = bb_env("BB_PASS_POOL_LOCK"); lock && std::strcmp(lock, "calls") == 0) {
        lock_per_call = true;
    }
    epoch_order = bb_env_on("BB_EXP_SUBMIT_NO_WAIT") != 0;
    ordered = bb_env_on("BB_PASS_POOL_ORDERED");
    // Several workers recording out of pass order inside a guest submission that went out
    // without waiting for them broke Bloodborne's frames (2026-11-13 PC, interleaved series: a
    // static mesh lost from the load on in 2-3 runs of 6; with the passes started in order 6 of 6
    // right, same FPS: the per-packet owners lock runs the workers one at a time anyway). Until
    // the workers run in parallel (BB_PASS_POOL_LOCK=calls), they start their passes in order.
    if (epoch_order && count > 1 && !ordered) {
        ordered = true;
        std::printf("Pass pool: submissions without waiting, %u workers: passes start in order\n", count);
    }
    ordered_lane = bb_env_on("BB_EXP_POOL_ORDERED_LANE") && count > 1;
    content_transactions = VideoCore::ImageContent::Enabled();
    if (content_transactions) {
        // The image-state transaction is real; speculative GPU body replay is the next step.
        // Until that is wired, use the same publication protocol in a strict reference order;
        // =2 (observe) leaves the order to BB_PASS_POOL_ORDERED and counts the conflicts.
        content_observe = VideoCore::ImageContent::Observe();
        ordered = ordered || !content_observe;
        ordered_lane = false;
        owners_lock = true; // per packet, or per call with BB_PASS_POOL_LOCK=calls
        std::printf("Pass content: private image state, %s\n",
                    content_observe ? (ordered ? "observe, ordered" : "observe, unordered (frame may be wrong)")
                                    : "ordered reference mode");
    }
    VideoCore::Image::backing_state_locking = true;
    PassPoolCaches::Install(owners_lock ? &owners_mutex : nullptr);
    if (owners_lock) {
        std::printf("Pass pool: owners lock %s\n", lock_per_call ? "per call into the shared caches" : "per packet");
    }
    for (u32 i = 0; i < count; ++i) {
        auto lane = std::make_unique<Lane>();
        lane->worker = std::make_unique<Rasterizer::DrawWorker>();
        lane->index = i + 1;
        lanes.push_back(std::move(lane));
    }
    for (auto& lane : lanes) {
        Lane* const raw = lane.get();
        raw->thread = std::jthread{[this, raw](std::stop_token stop) { Run(stop, *raw); }};
    }
    // BB_EXP_DUMP_WORKERS_AT=seconds (diagnostics): then the stacks of stage B and the workers.
    if (const int at = int(bb_env_int("BB_EXP_DUMP_WORKERS_AT", 0)); at > 0) {
        static const int signal_number = SIGRTMIN + 9;
        struct sigaction action{};
        action.sa_handler = [](int) {
            void* frames[32];
            const int depth = ::backtrace(frames, 32);
            char name[16]{};
            ::pthread_getname_np(::pthread_self(), name, sizeof(name));
            ::write(1, "== stack of ", 12);
            ::write(1, name, std::strlen(name));
            ::write(1, "\n", 1);
            ::backtrace_symbols_fd(frames, depth, 1);
        };
        ::sigaction(signal_number, &action, nullptr);
        auto& texture_cache = rasterizer.texture_cache;
        std::thread([at, &texture_cache] {
            std::this_thread::sleep_for(std::chrono::seconds(at));
            const int owner_mutex = texture_cache.mutex.native_handle()->__data.__owner;
            std::printf("Pass pool dump: texture cache mutex owner %d\n", owner_mutex);
            for (const int tid : {owner_mutex}) {
                if (tid != 0) {
                    ::syscall(SYS_tgkill, ::getpid(), tid, signal_number);
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            }
            // Every bb:* thread of the process.
            for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
                char comm[32]{};
                if (FILE* f = std::fopen((entry.path() / "comm").c_str(), "r")) {
                    std::fgets(comm, sizeof(comm), f);
                    std::fclose(f);
                }
                if (std::strncmp(comm, "bb:", 3) != 0) {
                    continue;
                }
                ::syscall(SYS_tgkill, ::getpid(), std::stoi(entry.path().filename().string()),
                          signal_number);
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }).detach();
    }
}

PassRunner::~PassRunner() {
    PassPoolCaches::Install(nullptr);
    for (auto& lane : lanes) {
        lane->thread.request_stop();
        lane->cv.notify_all();
    }
}

PassJob* PassRunner::Open(const Gcn::Regs& regs, const Gcn::RegTouched& touched, bool ordered) {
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
    if (!scheduler.ReservePassSegment(pass->stream, &pass->prologue)) {
        std::scoped_lock lk{mutex};
        free_passes.push_back(std::move(pass));
        return nullptr;
    }
    pass->packets.clear();
    pass->next = 0;
    pass->entered = false;
    pass->closed = false;
    const u32 count = u32(lanes.size());
    if (ordered || count == 1) {
        pass->lane = 0;
    } else if (ordered_lane) {
        pass->lane = 1 + next_lane++ % (count - 1); // the first lane is kept for in-order passes
    } else {
        pass->lane = next_lane++ % count;
    }
    pass->shadows.Clear();
    pass->content.Clear();
    pass->tick = scheduler.CurrentTick(); // the submission its reserved segment is in
    pass->signals.clear();
    pass->held.clear();
    pass->order = ++opened;
    pass->epoch = submission_epoch;
    PassPoolCaches::NoteOpened();
    if (PassJournal::Enabled()) {
        PassJournal::Open(pass->order);
    }
    if (PassDeps::Enabled()) {
        // Its render targets: a later pass looking them up waits until this one is recorded.
        std::array<PassDeps::Range, Gcn::NUM_COLOR_BUFFERS + 1> targets;
        u32 count = 0;
        for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            if (const auto& buffer = regs.color_buffers[cb]; buffer) {
                const VAddr start = buffer.Address();
                targets[count++] = {start, start + u64(buffer.GetColorSliceSize()) * buffer.NumSlices()};
            }
        }
        if (regs.depth_buffer.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid) {
            const VAddr start = regs.depth_buffer.DepthAddress();
            targets[count++] = {start, start + u64(regs.depth_buffer.GetDepthSliceSize()) *
                                                   regs.depth_view.NumSlices()};
        }
        PassDeps::Open(pass->order, {targets.data(), count});
    }
    {
        std::scoped_lock lk{stitch_mutex};
        pass->sealed = false;
        order.push_back(pass.get());
    }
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
    if (PassDeps::Enabled()) {
        PassDeps::Closed(pass->order);
    }
    lanes[pass->lane]->cv.notify_one();
}

bool PassRunner::LanesIdle() const {
    return std::ranges::all_of(lanes, [](const auto& lane) { return lane->queue.empty(); });
}

void PassRunner::WaitIdle() {
    std::unique_lock lk{mutex};
    idle_cv.wait(lk, [this] { return LanesIdle(); });
    if (PassJournal::Enabled()) {
        PassJournal::Clear();
    }
}

void PassRunner::Finished(PassJob& pass) {
    std::scoped_lock lk{stitch_mutex};
    pass.sealed = true;
    while (!order.empty() && order.front()->sealed) {
        PassJob* const front = order.front();
        order.pop_front();
        Stitch(*front);
        stitched_cv.notify_all();
        std::scoped_lock free_lk{mutex};
        free_passes.emplace_back(front);
    }
}

void PassRunner::Stitch(PassJob& pass) {
    if (content_transactions) {
        // Do not publish a subset on failure. Keeping the prologue open also prevents an
        // unvalidated body from reaching the GPU; the retry/replay path must close it later.
        const bool committed = pass.content.Commit();
        if (!committed && content_observe) {
            // No replay yet: count what an ordered recording would have decided differently.
            const auto c = pass.content.Classify();
            ++content_conflicts.passes;
            content_conflicts.cells += c.cells;
            content_conflicts.uploads += c.uploads;
            content_conflicts.over_writes += c.over_writes;
            content_conflicts.dirty_skipped += c.dirty_skipped;
            pass.content.ForceCommit();
        } else {
            ASSERT_MSG(committed, "ordered image content transaction conflicted");
        }
        content_cells += pass.content.Size();
        if ((++content_passes & 16383) == 0) {
            std::printf("Pass content: committed %llu passes, %llu image states (%s); conflicts: "
                        "%llu passes, %llu images, %llu uploads, %llu over GPU writes, "
                        "%llu Dirty skipped\n",
                        (unsigned long long)content_passes, (unsigned long long)content_cells,
                        content_observe ? "observe" : "ordered reference",
                        (unsigned long long)content_conflicts.passes,
                        (unsigned long long)content_conflicts.cells,
                        (unsigned long long)content_conflicts.uploads,
                        (unsigned long long)content_conflicts.over_writes,
                        (unsigned long long)content_conflicts.dirty_skipped);
        }
        pass.content.Clear();
        VideoCore::BumpImageStateEpoch();
    }
    // In the segments' order, on whichever worker sealed the last pass before it: the images go
    // from the state the passes before left them in to what this pass assumed at its first use of
    // each, and then take the states it left them in.
    VideoCore::Image::Barriers images;
    std::unique_lock backing_lock{VideoCore::Image::backing_state_mutex};
    for (auto& entry : pass.shadows.entries) {
        if (entry.image->backing != entry.backing) {
            continue; // the image moved to another backing meanwhile
        }
        entry.image->GetBarriers(images, entry.need.layout, entry.need.access_mask,
                                 entry.need.pl_stage);
        static_cast<VideoCore::Image::LayoutState&>(
            *const_cast<VideoCore::Image::BackingImage*>(entry.backing)) = entry.state;
    }
    if (!pass.shadows.entries.empty()) {
        VideoCore::BumpImageStateEpoch();
    }
    backing_lock.unlock();
    scheduler.EnterStream(pass.prologue);
    std::vector<vk::ImageMemoryBarrier2> list(images.begin(), images.end());
    scheduler.Record([list = std::move(list)](vk::CommandBuffer cmdbuf) {
        // Everything before (other passes recorded later on other workers) is done first.
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        };
        cmdbuf.pipelineBarrier2({
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier,
            .imageMemoryBarrierCount = u32(list.size()),
            .pImageMemoryBarriers = list.data(),
        });
    });
    // Plan 2 inventory: validate recording order without changing commands or cache state.
    if (PassJournal::Enabled()) {
        PassJournal::Stitch(pass.order);
    }
    scheduler.SealStream();
    // Its labels and fences, in pass order (the passes before it are stitched), for the
    // submission its segment is in; then stage A may see the packets that made them as run.
    PassPoolCaches::NoteStitched();
    rasterizer.QueuePassSignals(pass.tick, pass.signals);
    for (const u64 hold : pass.held) {
        pipe.Release(hold);
    }
    pass.held.clear();
}

void PassRunner::LoadRegisters(Lane& lane, const PassJob& pass) {
    auto& w = *Rasterizer::tls_worker;
    (void)lane;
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
    Scheduler::tls_pass_worker = true;
    VideoCore::Image::binding_lane = lane.index;
    // BB_EXP_SHARED_WORKER (experiment): every lane on the first lane's state.
    static const bool shared_worker = bb_env("BB_EXP_SHARED_WORKER") != nullptr;
    Rasterizer::tls_worker = shared_worker ? lanes[0]->worker.get() : lane.worker.get();
    // The first lane follows the frame in order (the upscaler's hooks run there).
    Rasterizer::tls_in_order = ordered_lane && &lane == lanes[0].get();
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
            bool made_signals = false;
            if ((ordered || epoch_order) && !pass.entered) {
                // BB_PASS_POOL_ORDERED: a pass starts once every pass before it is stitched.
                // BB_EXP_SUBMIT_NO_WAIT: once every pass of the earlier guest submissions is (their
                // order was the sequencer's wait at the end of each; recording across it out of
                // order broke Bloodborne's frames). An earlier pass on this lane is ahead in its queue.
                std::unique_lock stitch{stitch_mutex};
                stitched_cv.wait(stitch, [&] {
                    return order.empty() || order.front() == &pass ||
                           (!ordered && order.front()->epoch >= pass.epoch);
                });
            }
            {
                std::unique_lock owners{owners_mutex, std::defer_lock};
                if (owners_lock && !lock_per_call) { // calls: CallScope in the caches instead
                    owners.lock();
                    PassPoolCaches::NoteHeld(true);
                }
                if (!pass.entered) {
                    if (PassDeps::Enabled()) {
                        PassDeps::Enter(pass.order); // after the earlier passes writing buffers
                    }
                    if (PassJournal::Enabled()) {
                        PassJournal::Enter(pass.order);
                    }
                    if (content_transactions) {
                        VideoCore::ImageContent::current = &pass.content;
                    }
                    LoadRegisters(lane, pass);
                    if (static const u32 reset = u32(bb_env_int("BB_EXP_RESET_MEMOS", 0)); reset != 0) {
                        auto& w = *Rasterizer::tls_worker;
                        if (reset & 1) { w.texture_sets.fill({}); w.texture_set_clock.fill(0); }
                        if (reset & 2) { w.image_desc_cache.fill({}); }
                        if (reset & 4) { w.begin_memo.valid = false; ++w.begin_memo_epoch; w.fast_pass_hit = false; }
                        if (reset & 8) { w.last_targets.fill({}); }
                        if (reset & 16) { w.dyn_state_cache.valid = false; }
                        if (reset & 32) { w.vertex_layout_memo.reset(); }
                        if (reset & 64) { w.pass_target_snap.reset(); }
                    }
                    scheduler.EnterStream(pass.stream);
                    pass.barriers = {};
                    Runtime::tls_barriers = &pass.barriers;
                    // Its prologue (the stitcher) brings the images in and puts a barrier first.
                    VideoCore::Image::tls_shadows = &pass.shadows;
                    PassTasks::tls_signals = &pass.signals;
                    pass.entered = true;
                }
                const std::size_t signals_before = pass.signals.size();
                DrawPipe::SetWorkerPacket(packet.number);
                Rasterizer::RunPassPacket(&rasterizer, packet.data, packet.size);
                DrawPipe::SetWorkerPacket(0);
                PassPoolCaches::NoteHeld(false);
                // A packet that made signals stays unreleased until they are queued at the stitch:
                // stage A must not see it run while they are not visible (SignalsPublished).
                made_signals = pass.signals.size() != signals_before;
            }
            if (made_signals) {
                pass.held.push_back(packet.hold); // worker only until sealed, then the stitcher
            } else {
                pipe.Release(packet.hold);
            }
            lk.lock();
            continue;
        }
        // Closed and run: the segment may be recorded and submitted.
        lk.unlock();
        {
            std::unique_lock owners{owners_mutex, std::defer_lock};
            if (owners_lock) {
                owners.lock();
                PassPoolCaches::NoteHeld(true);
            }
            // BB_EXP_CALLS_PHASES bit 64 (diagnostic): the closing (seal, stitch) under the cache lock too.
            // Bit 128: only the seal; bit 256: only Finished (the stitch).
            static const u32 close_bits = u32(bb_env_int("BB_EXP_CALLS_PHASES", 0));
            std::unique_lock<std::recursive_mutex> close_lock;
            if ((close_bits & (64 | 128)) != 0) {
                close_lock = rasterizer.GetBufferCache().PoolLock();
            }
            Runtime::tls_barriers = nullptr;
            VideoCore::Image::tls_shadows = nullptr;
            VideoCore::ImageContent::current = nullptr;
            PassTasks::tls_signals = nullptr;
            if (scheduler.InStream()) {
                scheduler.SealStream();
            } else if (!pass.entered) {
                // No packets: the reserved segment still has to be ended and released. (A
                // stream a submission inside the pass sealed already is not sealed again.)
                scheduler.EnterStream(pass.stream);
                scheduler.SealStream();
            }
            // Finished may recycle the job immediately; the sequencer can reuse it before
            // this lane has popped its old queue entry.
            const u64 finished_order = pass.order;
            if ((close_bits & 64) == 0) {
                close_lock = {};
                if ((close_bits & 256) != 0) {
                    close_lock = rasterizer.GetBufferCache().PoolLock();
                }
            }
            Finished(pass);
            if (PassDeps::Enabled()) {
                PassDeps::Done(finished_order);
                PassDeps::Leave();
            }
            PassJournal::Leave();
            PassPoolCaches::NoteHeld(false);
        }
        lk.lock();
        lane.queue.pop_front();
        idle_cv.notify_all();
    }
}

} // namespace Vulkan
