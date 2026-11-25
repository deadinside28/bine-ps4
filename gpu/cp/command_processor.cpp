// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include "shim/bb_env.h"
#include <chrono>
#include <filesystem>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

#include <immintrin.h>
#include <pthread.h>
#include <sys/resource.h>
#ifndef _WIN32
#include <sys/syscall.h>
#endif
#include <csignal>
#include <dlfcn.h>
#include <sys/uio.h>
#include <unistd.h>

#include <fmt/format.h>

#include "bbport_ce_stats.h"
#include "bbport_free_check.h"
#include "bbport_threads.h"
#include "cp_submit_profile.h"
#include "bbport_timeline.h"
#include "bbport_toggles.h"
#include "bbport_write_log.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "render/game_vk_idle_flush.h"
#include "render/game_vk_recorder.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_submit_sync.h"
#include "core/emulator_settings.h"
#include "bbport_sections.h"
#include "cp/command_processor.h"
#include "cp/cp_diagnostics.h"
#include "cp/cp_packets.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_fold_overlap.h"
#include "shim/gnm_state.h"
#include "cp/cp_tasks.h"
#include "cp/pm4_selftest.h"
#include "platform/interrupts.h"
#include "platform/videoout/videoout.h"
#include "render/vk_draw_pipe.h"
#include "render/vk_draw_prep.h"
#include "buffers/buffer_cache.h"
#include "render/rasterizer.h"

namespace BbCp {

std::array<u8, 48 * 1024> CommandProcessor::constant_ram;


namespace {

using Vulkan::DrawPipe;

constexpr u32 ComputeShOffset = 0x200; ///< COMPUTE_* in the SH bank
constexpr u32 ComputeWords = sizeof(ComputeProgram) / 4;

bool InComputeRange(u32 sh_offset) {
    return sh_offset >= ComputeShOffset && sh_offset <= ComputeShOffset + ComputeWords;
}

u32 BodyWords(u32 header) {
    return ((header >> 16) & 0x3FFF) + 1;
}

} // namespace

// ---- Registers -------------------------------------------------------------------------------

u64 CommandProcessor::HashRegisterPacket(u64 checksum, const u32* words, u32 count) {
    for (u32 i = 0; i < count; ++i) {
        checksum = (checksum ^ words[i]) * 0x9E3779B97F4A7C15ull;
        checksum ^= checksum >> 29;
    }
    return checksum;
}

void CommandProcessor::ApplyGraphicsRegisterPacket(Regs& regs, const u32* packet, u64& checksum,
                                                   RegDirty* dirty, Gcn::RegTouched* touched,
                                                   bool hash, u64 packet_guest) {
    const u32 header = packet[0];
    const u32 body_words = BodyWords(header);
    const u32* body = packet + 1;
    const auto mark = [&](u32 index, u32 count) {
        if (dirty) {
            dirty->Mark(index, count);
        }
        if (touched) {
            touched->Mark(index, count);
        }
    };
    const auto set = [&](u32 bank) {
        const u32 index = bank + (body[0] & 0xFFFF);
        const u32 count = body_words - 1;
        std::memcpy(&regs.reg_array[index], body + 1, count * sizeof(u32));
        mark(index, count);
        if (packet_guest != 0) {
            BbGnmShadow::NoteRegisterPacket(index, count, packet_guest);
            BbGnmVerify::OnRegisterPacket(index, body + 1, count, packet_guest);
        }
    };
    const auto write = [&](u32 index, u32 value) {
        regs.reg_array[index] = value;
        mark(index, 1);
        if (packet_guest != 0) {
            BbGnmShadow::NoteRegisterPacket(index, 1, packet_guest);
        }
    };
    switch (Header{header}.Opcode()) {
    case Op::ClearState:
        if (touched) {
            Gcn::ResetRegs(regs, *touched);
        } else {
            regs.SetDefaults();
        }
        if (dirty) {
            dirty->Clear();
            dirty->reset = true;
        }
        break;
    case Op::SetConfigReg:
        set(Bank::Config);
        break;
    case Op::SetContextReg:
        set(Bank::Context);
        break;
    case Op::SetShReg:
        // The compute program goes to the queue's compute state, not the file.
        if (InComputeRange(body[0] & 0xFFFF)) {
            return;
        }
        set(Bank::Sh);
        break;
    case Op::SetUconfigReg:
        set(Bank::Uconfig);
        break;
    case Op::IndexType:
        write(Reg::VgtDmaIndexType, body[0]);
        break;
    case Op::DrawIndex2:
        // max size, base low, base high, index count, draw initiator
        write(Reg::VgtDmaMaxSize, body[0]);
        write(Reg::VgtDmaBase, body[1]);
        write(Reg::VgtDmaBaseHi, (regs.reg_array[Reg::VgtDmaBaseHi] & ~0xFFu) | (body[2] & 0xFF));
        write(Reg::VgtNumIndices, body[3]);
        write(Reg::VgtDrawInitiator, body[4]);
        break;
    case Op::DrawIndexOffset2:
        // max size, index offset, index count, draw initiator
        write(Reg::VgtDmaMaxSize, body[0]);
        write(Reg::VgtNumIndices, body[2]);
        write(Reg::VgtDrawInitiator, body[3]);
        break;
    case Op::DrawIndexAuto:
        write(Reg::VgtNumIndices, body[0]);
        write(Reg::VgtDrawInitiator, body[1]);
        break;
    case Op::NumInstances:
        write(Reg::VgtNumInstances, body[0]);
        break;
    case Op::IndexBase:
        write(Reg::VgtDmaBase, body[0]);
        write(Reg::VgtDmaBaseHi, (regs.reg_array[Reg::VgtDmaBaseHi] & ~0xFFu) | (body[1] & 0xFF));
        break;
    case Op::IndexBufferSize:
        write(Reg::VgtNumIndices, body[0]);
        break;
    case Op::EventWrite:
        // A streamout flush: the offsets are updated at once (no streamout here).
        if ((body[0] & 0x3F) != EventWrite::SoVgtStreamoutFlush) {
            return;
        }
        write(Reg::CpStrmoutCntl, regs.reg_array[Reg::CpStrmoutCntl] | 1);
        break;
    default:
        return;
    }
    if (hash) {
        checksum = HashRegisterPacket(checksum, packet, body_words + 1);
    }
}

// ---- Thread ----------------------------------------------------------------------------------

CommandProcessor::CommandProcessor()
    : guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    thread = std::jthread{[this](std::stop_token stop) { Run(stop); }};
    if (!bb_env_off("BB_STALL_REPORT")) {
        stall_watch = std::jthread{[this](std::stop_token stop) { StallWatch(stop); }};
    }
}

CommandProcessor::~CommandProcessor() {
    if (stall_watch.joinable()) {
        stall_watch.request_stop();
        stall_watch.join();
    }
    thread.request_stop();
    {
        std::scoped_lock lock{submit_mutex};
        submit_cv.notify_all();
    }
    thread.join();
}

void CommandProcessor::SubmitDone(u64 frame) noexcept {
    std::scoped_lock lock{submit_mutex};
    if (frame != 0) {
        frame_ends.emplace_back(submissions_total, frame);
    }
    submit_done = true;
    submit_cv.notify_one();
}

void CommandProcessor::WaitGpuIdle() noexcept {
    std::unique_lock lock{submit_mutex};
    submit_cv.wait(lock, [this] { return num_submits == 0; });
}

bool CommandProcessor::IsGpuIdle() const {
    static const bool use_retired = !bb_env_off("BB_WORK_RETIRED");
    // BB_SUBMIT_LOCK=decode with honest labels: decoded is enough.
    return num_submits == 0 && (work_retired || !use_retired || BbGnm::SubmitLockOnDecode());
}

void CommandProcessor::RunCommands() {
    while (num_commands) {
        Common::UniqueFunction<void> command;
        {
            // Light commands (SendLightCommand) only queue ordered work: no drain.
            std::scoped_lock lock{submit_mutex};
            if (!light_commands.empty()) {
                command = std::move(light_commands.front());
                light_commands.pop_front();
                --num_commands;
            }
        }
        if (command) {
            // A light command (SendLightCommand) may render or wait for the GPU: a pending run of
            // recorded same-pass spans is GPU work ordered before it, so it executes first. The
            // call is a single bool check when nothing is pending.
            if (rasterizer) {
                rasterizer->FlushPendingGameVkSpans();
            }
            command();
            continue;
        }
        // Commands touch the caches and record into the scheduler: the draw recording thread
        // must be idle, for each one (one arriving between two checks ran beside it before).
        if (rasterizer) {
            rasterizer->DrainDrawPipe(DrawPipe::ReasonCommands);
        }
        {
            std::scoped_lock lock{submit_mutex};
            if (commands.empty()) {
                continue;
            }
            command = std::move(commands.front());
            commands.pop_front();
            --num_commands;
        }
        command();
    }
}

void CommandProcessor::WaitForWork(std::stop_token stop) {
    const auto has_work = [this] { return num_commands || num_submits || submit_done; };
    // Fences (and GPU idle) wait for work not submitted yet; it goes out once
    // this thread has had nothing to do for BB_HONEST_IDLE_US (0.2 ms): the guest may be waiting.
    if (rasterizer && (rasterizer->HasUnsubmittedSignals() || !rasterizer->DrawPipeIdle())) {
        static const auto idle_wait = std::chrono::microseconds([] {
            const char* env = bb_env("BB_HONEST_IDLE_US");
            return env ? std::strtoll(env, nullptr, 10) : 200ll;
        }());
        std::unique_lock lock{submit_mutex};
        if (!Common::WaitFor(submit_cv, lock, idle_wait, has_work)) {
            lock.unlock();
            if (rasterizer->PipeSignals()) {
                // The recording thread submits once it gets there (waiting for it to run dry,
                // tens of ms in heavy scenes, held up the guest's next submission).
                rasterizer->RequestSignalFlush();
            } else {
                rasterizer->Flush();
            }
        }
    }
    const auto idle_start = std::chrono::steady_clock::now();
    BbTimeline::Note(BbTimeline::DecoderIdleBegin);
    // A frame comes in ~20 submissions: waking from the condition variable for each took tens of
    // microseconds. Spin first, with cores to spare (BB_GPU_SPIN_US, default 200 with 12+
    // hardware threads, else 0).
    static const auto spin_time = std::chrono::microseconds([] {
        if (const char* env = bb_env("BB_GPU_SPIN_US")) {
            return std::max(0, std::atoi(env));
        }
        return BbThreads::Available() >= 12 ? 200 : 0;
    }());
    if (spin_time.count() > 0) {
        const auto spin_until = idle_start + spin_time;
        for (u32 spins = 1; !has_work() && !stop.stop_requested(); ++spins) {
            _mm_pause();
            if (!(spins & 255) && std::chrono::steady_clock::now() >= spin_until) {
                break;
            }
        }
    }
    {
        std::unique_lock lock{submit_mutex};
        Common::CondvarWait(submit_cv, lock, stop, has_work);
    }
    BbStats::gpu_idle_ns.fetch_add(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - idle_start)
                                           .count()),
                                   std::memory_order_relaxed);
    BbTimeline::Note(BbTimeline::DecoderIdleEnd);
}

void CommandProcessor::StallWatch(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:StallWatch");
    using Clock = std::chrono::steady_clock;
    constexpr auto Limit = std::chrono::seconds(5);
    u64 last_submitted = ~0ull, last_decoded = ~0ull;
    auto submitted_at = Clock::now(), decoded_at = Clock::now();
    bool reported = false;
    while (!stop.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        u64 submitted, decoded, pending;
        {
            std::scoped_lock lock{submit_mutex};
            submitted = submissions_total;
            decoded = decoded_total;
            pending = num_submits;
        }
        const auto now = Clock::now();
        if (submitted != last_submitted) {
            last_submitted = submitted;
            submitted_at = now;
            reported = false;
        }
        if (decoded != last_decoded || pending == 0) {
            last_decoded = decoded;
            decoded_at = now;
        }
        if (reported || submitted == 0) {
            continue;
        }
        if (now - decoded_at >= Limit) {
            reported = true;
            ReportStall("the queues have made no progress for 5 s");
        } else if (now - submitted_at >= Limit) {
            reported = true;
            ReportStall("the guest has submitted nothing for 5 s");
        }
    }
}

void CommandProcessor::ReportStall(const char* why) {
    std::string out;
    {
        std::scoped_lock lock{submit_mutex};
        out = fmt::format("GPU stall report: {} (submitted {}, decoded {}, waiting {}, commands "
                          "{})\n",
                          why, submissions_total, decoded_total, num_submits.load(),
                          num_commands.load());
    }
    // What each queue is at (read beside the command thread: a snapshot, maybe torn).
    for (u32 q = 0; q < num_mapped_queues && q < NumTotalQueues; ++q) {
        Queue& queue = queues[q];
        std::scoped_lock lock{queue.mutex};
        if (q != GfxQueueId && asc_queues.is_allocated(Common::SlotId{q - 1})) {
            const auto& ring = asc_queues[Common::SlotId{q - 1}];
            u32 read = 0;
            const bool readable = Diagnostics::ReadGuest(ring.rptr, &read, sizeof(read));
            out += fmt::format("  compute queue {} (pipe {}): ring {:#x}, {} dwords, read pointer "
                               "{}{}, {} submissions queued\n",
                               q, ring.pipe, ring.ring_base, ring.ring_dwords,
                               readable ? fmt::format("{}", read) : std::string("?"),
                               ring.split_dwords ? fmt::format(" ({} dwords of a split packet)",
                                                             ring.split_dwords)
                                               : std::string{},
                               queue.works.size());
        } else if (!queue.works.empty()) {
            out += fmt::format("  queue {}: {} submissions queued\n", q, queue.works.size());
        }
        if (queue.works.empty()) {
            continue;
        }
        const Work& work = *queue.works.front();
        if (!work.started || work.walk.top < 0) {
            out += "    first one not started\n";
            continue;
        }
        const Level& level = work.walk.levels[work.walk.top];
        u32 header = 0;
        const bool readable =
            level.at < level.end && Diagnostics::ReadGuest(level.at, &header, sizeof(header));
        out += fmt::format("    first one at depth {}: {:#x}, dword {} of {}, packet {}{}\n",
                           work.walk.top, reinterpret_cast<uintptr_t>(level.at),
                           level.at - level.begin, level.end - level.begin,
                           readable && (header >> 30) == 3
                               ? Diagnostics::OpName(u32(Header{header}.Opcode()))
                               : fmt::format("{:#x}", header),
                           work.waiting_at ? " (waiting)" : "");
    }
    if (rasterizer) {
        out += rasterizer->DescribeSignals();
    }
    out += "  last labels written for the guest (oldest first):\n";
    out += Diagnostics::RecentLabels(40);
    // The command thread's frames (the runtime's SIGUSR2 handler prints its frame-pointer chain
    // to stderr; addresses minus this library's base give the source lines).
    Dl_info self{};
    if (dladdr(reinterpret_cast<void*>(&BodyWords), &self)) {
        out += fmt::format("  command thread {} stack follows ({} at {:#x}):\n", thread_tid,
                           self.dli_fname ? self.dli_fname : "?",
                           reinterpret_cast<uintptr_t>(self.dli_fbase));
    }
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
    // BB_SUBMIT_SYNC_LOG: the queue's waits and the signals submitted for them.
    Vulkan::SubmitSync::Report(why);
    if (bb_env_on("BB_BREADCRUMBS_STALL")) {
        // The stall may be the guest's own (loading, a lock); this shows the last recorded command
        // the GPU marker has not finished (which may not be submitted yet).
        Vulkan::Breadcrumbs::ReportUnfinished(why);
    }
    Diagnostics::DumpRolledBackLabels(40);
    std::fflush(stderr);
#ifndef _WIN32
    if (thread_tid != 0) {
        syscall(SYS_tgkill, getpid(), thread_tid, SIGUSR2);
    }
#endif
#ifndef _WIN32
    // Every thread of the process prints its frames and registers (the runtime's SIGUSR2 handler):
    // when the guest itself stops (its job system, a lock), they say what each one waits for.
    // BB_STALL_THREADS=0: the command thread only.
    static const bool all_threads = !bb_env_off("BB_STALL_THREADS");
    if (all_threads && !bb_env("BB_STALL_THREADS_DONE")) {
        setenv("BB_STALL_THREADS_DONE", "1", 1); // once per run
        std::fputs("  all threads follow (frames: image-relative, then registers and stack):\n", stdout);
        std::fflush(stdout);
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task", ec)) {
            const long tid = std::strtol(entry.path().filename().c_str(), nullptr, 10);
            if (tid > 0 && tid != long(thread_tid)) {
                syscall(SYS_tgkill, getpid(), tid, SIGUSR2);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        }
    }
#endif
}

void CommandProcessor::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:GpuComm");
    BbThreads::MakeCritical();
    BbSections::command_thread = true;
    if (clockid_t clock; pthread_getcpuclockid(pthread_self(), &clock) == 0) {
        BbStats::gpu_thread_clock.store(int(clock));
    }
    thread_id = std::this_thread::get_id();
    thread_tid = u32(gettid());

    // BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1: the fold publishes the
    // admission and the wait must come before the Ready publication. Pure env (no capture state):
    // with the capture off the wait is a no-op, so the order is unchanged for every other run.
    const bool record_admission =
        BbGnmReady::RecordAdmissionWanted() && !Vulkan::GameVkDirect::OnDemandAdmitEnabled();

    while (!stop.stop_requested()) {
        WaitForWork(stop);
        if (stop.stop_requested()) {
            break;
        }
        // The queues in turn: each one's front submission runs until it is done or waits.
        static const bool smart_wait = bb_env_on("BB_GPU_WAIT_SMART_SPIN") != 0;
        constexpr auto SmartSpinWindow = std::chrono::microseconds(40);
        constexpr auto SmartSleepStep = std::chrono::microseconds(75);
        const auto smart_sleep = [&](u32 expected_submits) {
            std::unique_lock lock{submit_mutex};
            submit_cv.wait_for(lock, stop, SmartSleepStep, [&] {
                return stop.stop_requested() ||
                       num_commands.load(std::memory_order_relaxed) != 0 ||
                       num_submits.load(std::memory_order_relaxed) != expected_submits;
            });
        };
        current_queue = -1;
        u32 waits_in_round = 0;
        u32 round_spin = 0;
        bool round_slept = false;
        std::chrono::steady_clock::time_point round_wait_since{};
        while ((num_submits || num_commands) && !stop.stop_requested()) {
            RunCommands();
            current_queue = int((current_queue + 1) % num_mapped_queues);
            Queue& queue = queues[current_queue];
            Work* work;
            {
                std::scoped_lock lock{queue.mutex};
                if (queue.works.empty()) {
                    continue;
                }
                work = queue.works.front().get();
            }
            if (current_queue == GfxQueueId && record_admission) {
                // BB_V2_READY_SCAN_OFF_CAPTURED: the fold publishes this submission's admission
                // verdicts and PreRegisters the values they name, so the wait comes before the
                // Ready publication (which drains them) and before the submission's first packet.
                // The scanned path does its PreRegister on the submitter, i.e. before this block.
                //
                // BB_V2_READY_STITCH_OVERLAP: the decode does not wait for the whole fold. The
                // submission is retired as before, and stage A's BeginDraw waits for each draw's
                // own decision (bounded) instead; the Ready publication below therefore drains
                // only the fold's work of earlier submissions, and this submission's remaining
                // pre-registrations are published by the next pass or submission boundary.
                // BB_V2_READY_ADMIT_WORKERS: the fold's jobs can outlive the fold itself, so
                // the submission is pending while either the fold or the pool still owes it a
                // verdict.
                if (BbGnmReady::StitchOverlapWanted()) {
                    BbGnmReady::BeginOverlapSubmission(
                        work->stamp, (!work->shadow_skipped &&
                                      BbGnmShadow::BeginSubmissionOverlap(work->stamp)) ||
                                         BbGnmReady::AdmitPending(work->stamp));
                } else if (!work->shadow_skipped) {
                    BbGnmShadow::WaitSubmission(work->stamp);
                }
            }
            if (!work->started) {
                // Tasks the port queues before this submission (dead images, new guest work,
                // Ready publication) come before its first packet in the recorded stream.
                BbGnmShadow::SetPortTaskContext(work->stamp, 0);
                if (rasterizer) {
                    rasterizer->ProcessDeadImagesInOrder(); // freed before this was submitted
                    rasterizer->NewGuestWorkInOrder();
                    rasterizer->PublishReadySubmissionInOrder();
                }
                if (work->stamp > BbStats::started_submit_stamp.load(std::memory_order_relaxed)) {
                    BbStats::started_submit_stamp.store(work->stamp, std::memory_order_release);
                }
            }
            if (work != last_decoded) {
                last_decoded = work;
                BbTimeline::Note(BbTimeline::DecodeBegin, u64(current_queue), decoded_total);
            }
            if (current_queue == GfxQueueId && !record_admission && !work->shadow_skipped) {
                // The capture's records are published by the fold; the decode reads them at the
                // draws. Waiting here keeps the queue worker off the game thread.
                BbGnmShadow::WaitSubmission(work->stamp);
            }
            Status status;
            std::chrono::steady_clock::time_point wait_since{};
            u32 spin_iters = 0;
            bool slept = false;
            do {
                {
                    BB_SECTION(ADecode);
                    status = current_queue == GfxQueueId ? RunGraphics(*work) : RunCompute(*work);
                }
                if (status != Status::Wait) {
                    break;
                }
                if (smart_wait) {
                    if (!slept) {
                        if (spin_iters == 0) {
                            wait_since = std::chrono::steady_clock::now();
                        }
                        ++spin_iters;
                        if ((spin_iters & 31u) != 0 ||
                            std::chrono::steady_clock::now() - wait_since < SmartSpinWindow) {
                            _mm_pause();
                            continue;
                        }
                        slept = true;
                    }
                    smart_sleep(1);
                } else {
                    _mm_pause(); // the other queues' turn
                }
            } while ((smart_wait || bb_cpu_deck_opt()) &&
                     num_submits.load(std::memory_order_acquire) == 1 &&
                     num_commands.load(std::memory_order_acquire) == 0 && !stop.stop_requested());
            if (status == Status::Wait) {
                if (smart_wait) {
                    const u32 cur_submits = num_submits.load(std::memory_order_acquire);
                    if (++waits_in_round >= cur_submits) {
                        if (!round_slept) {
                            if (round_spin == 0) {
                                round_wait_since = std::chrono::steady_clock::now();
                            }
                            ++round_spin;
                            if ((round_spin & 31u) != 0 ||
                                std::chrono::steady_clock::now() - round_wait_since <
                                    SmartSpinWindow) {
                                _mm_pause();
                                continue;
                            }
                            round_slept = true;
                        }
                        smart_sleep(cur_submits);
                        waits_in_round = 0;
                        if (num_submits.load(std::memory_order_acquire) != cur_submits) {
                            round_spin = 0;
                            round_slept = false;
                        }
                    }
                }
                continue;
            }
            waits_in_round = 0;
            round_spin = 0;
            round_slept = false;
            BbTimeline::Note(BbTimeline::DecodeEnd, u64(current_queue), decoded_total + 1);
            // pop_front frees the Work below: read the stamp for the context that follows this
            // submission before that (reading it after was a use-after-free host fault).
            const u64 after_stamp = work->stamp + 1;
            bool frame_end;
            {
                std::scoped_lock lock{queue.mutex};
                queue.works.pop_front();
                last_decoded = nullptr;
                --num_submits;
                std::scoped_lock submit_lock{submit_mutex};
                ++decoded_total;
                frame_end = !frame_ends.empty() && frame_ends.front().first <= decoded_total;
                submit_cv.notify_all();
            }
            // Tasks queued between submissions (the batch's cache work, frame-end signals) come
            // after this work's draws and before the next submission's.
            BbGnmShadow::SetPortTaskContext(after_stamp, 0);
            if (frame_end) {
                SignalDecodedFrames(); // BB_SUBMIT_LOCK=frame: a frame's last submission decoded
            }
        }
        AfterBatch();
    }
}

void CommandProcessor::AfterBatch() {
    if (submit_done) {
        if (rasterizer && rasterizer->PipeSignals()) {
            // BB_PIPE_SIGNALS: the frame's cache work runs on the recording thread after the
            // frame (this thread decodes the next one meanwhile).
            const u64 started = BbStats::started_submit_stamp.load(std::memory_order_acquire);
            rasterizer->RunInOrder(
                [](Vulkan::Rasterizer& r, const u8* data) {
                    u64 started_stamp;
                    std::memcpy(&started_stamp, data, sizeof(started_stamp));
                    r.OnSubmit(started_stamp);
                    r.Flush();
                    // BB_EXP_FINISH_FRAMES=1 (experiment): the GPU finishes each frame before the next.
                    static const bool finish = bb_env("BB_EXP_FINISH_FRAMES") != nullptr;
                    if (finish) {
                        r.Finish();
                    }
                },
                &started, sizeof(started));
        } else if (rasterizer) {
            rasterizer->OnSubmit(BbStats::started_submit_stamp.load(std::memory_order_acquire));
            rasterizer->Flush();
        }
        submit_done = false;
    }
    SignalDecodedFrames();

    // The guest takes GPU idle (sceGnmSubmitDone) as its work being done and frees the objects
    // that hold its fence labels: they must be written before, by the draw recording thread and
    // the fences it deferred. (BB_PIPE_SIGNALS: that thread does both in order, below.)
    const bool pipe_signals = rasterizer && rasterizer->PipeSignals();
    if (rasterizer && !pipe_signals) {
        rasterizer->DrainDrawPipe(DrawPipe::ReasonSubmissionEnd);
    }
    // GPU idle only if nothing was submitted meanwhile: the drain and the deferred fences take
    // milliseconds, and a submission plus sceGnmSubmitDone in that time would release the lock for
    // work not even decoded (late fences in the guest's heap, command buffers reused as garbage).
    if (rasterizer) {
        u64 generation;
        bool decoded;
        {
            std::scoped_lock lock{submit_mutex};
            generation = submissions_total;
            decoded = num_submits == 0;
        }
        // BB_SUBMIT_LOCK=decode: everything is decoded; the next submission need not wait for
        // the GPU (the idle interrupt still does).
        if (BbGnm::SubmitLockOnDecode() && decoded) {
            BbGnm::ReleaseSubmissionLock();
        }
        if (pipe_signals) {
            struct IdleSignal {
                CommandProcessor* self;
                u64 generation;
            } const signal{this, generation};
            rasterizer->RunInOrder(
                [](Vulkan::Rasterizer& r, const u8* data) {
                    IdleSignal idle;
                    std::memcpy(&idle, data, sizeof(idle));
                    r.SignalAfterGpu([idle] { idle.self->SignalGpuIdle(idle.generation); });
                    r.SubmitForSignals(); // at once if the GPU has run dry
                },
                &signal, sizeof(signal), BbToggle::PipelinedTasks, false);
            return;
        }
        rasterizer->SignalAfterGpu([this, generation] { SignalGpuIdle(generation); });
        if (Vulkan::GameVkIdleFlushEnabled() && Vulkan::GameVkDirect::Enabled()) {
            // BB_GAME_VK_IDLE_FLUSH: the D1 counterpart of the pipe-signals branch above. Without
            // it the signals wait for BB_HONEST_IDLE_US (200 us) of an idle command thread while
            // the GPU already has nothing to run. D1 only: a direct run off keeps the old path.
            rasterizer->SubmitForSignals(); // at once if the GPU has run dry
        }
        return;
    }
    bool idle;
    {
        std::scoped_lock lock{submit_mutex};
        idle = num_submits == 0;
        if (idle) {
            work_retired = true;
        }
    }
    if (idle) {
        BbIrq::Raise(BbIrq::Line::GpuIdle);
    }
}

void CommandProcessor::SignalDecodedFrames() {
    u64 frame = 0;
    {
        std::scoped_lock lock{submit_mutex};
        while (!frame_ends.empty() && frame_ends.front().first <= decoded_total) {
            frame = frame_ends.front().second;
            frame_ends.pop_front();
        }
    }
    if (frame == 0) {
        return;
    }
    if (!rasterizer) {
        BbGnm::NoteFramesRetired(frame);
        return;
    }
    // Everything of the frame recorded, then submitted: finished once the GPU has executed it.
    if (rasterizer->PipeSignals()) {
        rasterizer->RunInOrder(
            [](Vulkan::Rasterizer& r, const u8* data) {
                u64 retired;
                std::memcpy(&retired, data, sizeof(retired));
                BbTimeline::Note(BbTimeline::PipeTask, 7, r.CurrentTick());
                r.NoteFrameEndTask(retired);
                r.SignalAfterGpu([retired] { BbGnm::NoteFramesRetired(retired); });
                r.Flush();
            },
            &frame, sizeof(frame), BbToggle::PipelinedTasks, false);
        return;
    }
    rasterizer->DrainDrawPipe(DrawPipe::ReasonSubmissionEnd);
    rasterizer->NoteFrameEndTask(frame);
    rasterizer->SignalAfterGpu([frame] { BbGnm::NoteFramesRetired(frame); });
    rasterizer->Flush();
}

void CommandProcessor::SignalGpuIdle(u64 generation) {
    bool idle;
    {
        std::scoped_lock lock{submit_mutex};
        idle = num_submits == 0 && submissions_total == generation;
        if (idle) {
            work_retired = true;
        }
    }
    if (idle) {
        BbIrq::Raise(BbIrq::Line::GpuIdle);
    }
}

// ---- Submissions -----------------------------------------------------------------------------

void CommandProcessor::SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb, bool force_copy) {
    BbCpSubmitProfile::Scope prof_total{BbCpSubmitProfile::Total};
    Queue& queue = queues[GfxQueueId];
    auto work = std::make_unique<Work>();
    work->queue = GfxQueueId;
    // BB_GNM_LIB_ADMIT_CONTRACTS: the CCB walk keeps state in submission order, so a submission
    // that has a CCB takes the submission order before anything reads or repairs its words, and
    // holds it to the end. Nothing but the walk's own taint is written here: the constant engine
    // keeps writing guest memory on the GPU thread (waits and epoch bumps included), and the
    // submission's copy keeps the words the guest submitted.
    std::unique_lock<std::mutex> order_lock{submission_order, std::defer_lock};
    const bool contracts = BbGnmAdmitContracts::Enabled();
    // BB_COPY_GPU_BUFFERS: one copy per submission, alive until it is decoded (the guest reused
    // the memory before this thread got to it: "PM4 type 0" while an area loads).
    std::shared_ptr<SubmittedCopy> copy;
    {
        const BbCpSubmitProfile::Scope prof_copy{BbCpSubmitProfile::Copy};
        if (force_copy || EmulatorSettings.IsCopyGpuBuffers()) {
            copy = std::make_shared<SubmittedCopy>();
            copy->data.resize(dcb.size() + ccb.size());
            std::memcpy(copy->data.data(), dcb.data(), dcb.size_bytes());
            std::memcpy(copy->data.data() + dcb.size(), ccb.data(), ccb.size_bytes());
            copy->guest_dcb = force_copy ? copy->data.data() : dcb.data();
            copy->dcb_dwords = dcb.size();
            copy->guest_ccb = force_copy ? copy->data.data() + dcb.size() : ccb.data();
            copy->ccb_dwords = ccb.size();
            copy->submitted = std::chrono::steady_clock::now();
            dcb = {copy->data.data(), copy->dcb_dwords};
            ccb = {copy->data.data() + copy->dcb_dwords, copy->ccb_dwords};
        }
        if (contracts && !ccb.empty()) {
            order_lock.lock();
            // A CCB the walk could not follow leaves the constant engine's own accounting to run.
            work->ccb_prescanned = BbGnmAdmitContracts::ObservePairedCcb(ccb);
        }
        if (copy) {
            Diagnostics::InspectSubmittedCopy(*copy);
            Diagnostics::RepairSubmittedCopy(
                *copy, BbStats::guest_submit_stamp.load(std::memory_order_relaxed) + 1);
            Diagnostics::RememberSubmittedCopy(copy);
            work->copy = std::move(copy);
        }
    }
    work->dcb = dcb;
    work->ccb = ccb;
    // The draw preparation workers' copy is made before the queue lock, which this thread needs.
    auto* draw_prep = rasterizer ? &rasterizer->GetDrawPreparation() : nullptr;
    BbCpSubmitProfile::Scope prof_prep{BbCpSubmitProfile::DrawPrep};
    auto prepared = draw_prep ? draw_prep->Build(dcb) : nullptr;
    prof_prep.End();
    {
        // Numbering, the BB_GAME_ASYNC scan and enqueueing keep the three orders the same.
        // The scan walks the whole buffer to mirror the GPU's register file across submissions
        // (gnm_lib/bbport_game_async.cpp): it runs under submission_order but OUTSIDE
        // queue.mutex, so it never stalls the GPU thread decoding the queue (or another
        // submitter) for as long as a whole command buffer takes to walk.
        if (!order_lock.owns_lock()) {
            order_lock.lock();
        }
        work->stamp = BbStats::guest_submit_stamp.fetch_add(1, std::memory_order_acq_rel) + 1;
        const bool on_demand_admit = Vulkan::GameVkDirect::OnDemandAdmitEnabled();
        // Once: BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1 hand the fold the
        // record admission's callbacks. Installed before the submission that first uses them.
        static const bool fold_installed = [on_demand_admit] {
            if (!on_demand_admit) {
                BbGnmShadow::InstallFoldRecordHooks();
            }
            return true;
        }();
        (void)fold_installed;
        const u64 guest_dcb_addr =
            reinterpret_cast<u64>(work->copy ? work->copy->guest_dcb : dcb.data());
        {
            const BbCpSubmitProfile::Scope prof_async{BbCpSubmitProfile::Async};
            BbGameAsync::ObserveSubmission(
                dcb.data(), dcb.size(), guest_dcb_addr, work->stamp);
        }
        Vulkan::GameVkDirect::SubmitCoverage direct_cov{};
        if (Vulkan::GameVkDirect::Enabled()) {
            // BB_GAME_VK_DIRECT: the game's DCB writers may have stopped before the buffer's end;
            // walk and publish the tail of what it submitted.
            const BbCpSubmitProfile::Scope prof_direct{BbCpSubmitProfile::Direct};
            direct_cov = Vulkan::GameVkDirect::OnSubmitGfx(
                guest_dcb_addr, static_cast<u32>(dcb.size()), dcb.data(), work->stamp);
        }
        if (!on_demand_admit) {
            const BbCpSubmitProfile::Scope prof_ready{BbCpSubmitProfile::Ready};
            BbGnmReady::ObserveSubmission(
                dcb.data(), dcb.size(), guest_dcb_addr, work->stamp, work->copy);
        }
        // BB_GNM_READY_CAPTURE: stitch this buffer's API-time deltas onto the context the
        // previous submission left, in this same submission order. With the async flag only the
        // job is queued here; the command processor's copy keeps the words alive for the worker.
        const bool skip_shadow = on_demand_admit ||
                                 (Vulkan::GameVkDirect::Enabled() &&
                                  Vulkan::GameVkDirect::ShadowSkipEnabled() &&
                                  !Vulkan::GameVkDirect::VerifyMode() &&
                                  direct_cov.all_covered);
        work->shadow_skipped = skip_shadow;
        if (Vulkan::GameVkDirect::ReportEnabled()) {
            Vulkan::GameVkDirect::NoteShadowSubmit(skip_shadow);
        }
        if (!skip_shadow) {
            const BbCpSubmitProfile::Scope prof_shadow{BbCpSubmitProfile::Shadow};
            const BbGnmShadow::SkipDrawFn skip_fn =
                (Vulkan::GameVkDirect::Enabled() && Vulkan::GameVkDirect::ShadowSkipEnabled() &&
                 !Vulkan::GameVkDirect::VerifyMode())
                    ? &Vulkan::GameVkDirect::ConsumeRecordedDrawForShadow
                    : nullptr;
            BbGnmShadow::ObserveSubmission(
                dcb.data(), static_cast<std::uint32_t>(dcb.size()),
                guest_dcb_addr, work->stamp, &BbGnmReady::HasPublishedDraw, work->copy, skip_fn);
        }
        std::scoped_lock lock{queue.mutex};
        {
            const BbCpSubmitProfile::Scope prof_queue{BbCpSubmitProfile::Queue};
            if (draw_prep) {
                work->seq = gfx_submit_seq++;
                draw_prep->Enqueue(work->seq, std::move(prepared));
            }
            BbFreeCheck::NoteSubmit(work->seq, work->copy ? work->copy->guest_dcb : dcb.data(),
                                    dcb.size_bytes());
            queue.works.push_back(std::move(work));
        }
    }
    order_lock.unlock();
    {
        std::scoped_lock lock{submit_mutex};
        ++num_submits;
        ++submissions_total;
        BbTimeline::Note(BbTimeline::GuestSubmit, 0, submissions_total);
        work_retired = false;
        submit_cv.notify_one();
        prof_total.End(); // the window's Total includes the queue push and the notify above
    }
    // Outside submit_mutex: the diagnostic's stdout write must not hold the submitters' lock.
    BbCpSubmitProfile::MaybeReport();
}

void CommandProcessor::SubmitAsc(u32 gnm_vqid, std::span<const u32> acb) {
    static_assert(NumTotalQueues <= BbStats::AscCensusQueues);
    ASSERT_MSG(gnm_vqid > 0 && gnm_vqid < NumTotalQueues, "bad compute queue {}", gnm_vqid);
    BbStats::asc_submits.fetch_add(1, std::memory_order_relaxed);
    static const bool census = bb_env_on("BB_CP_CENSUS");
    if (census && gnm_vqid < BbStats::AscCensusQueues) {
        BbStats::asc_queue_submits[gnm_vqid].fetch_add(1, std::memory_order_relaxed);
    }
    Queue& queue = queues[gnm_vqid];
    auto work = std::make_unique<Work>();
    work->queue = gnm_vqid;
    work->dcb = acb;
    {
        std::scoped_lock lock{queue.mutex};
        work->stamp = BbStats::guest_submit_stamp.fetch_add(1, std::memory_order_acq_rel) + 1;
        queue.works.push_back(std::move(work));
    }
    std::scoped_lock lock{submit_mutex};
    num_mapped_queues = std::max(num_mapped_queues, gnm_vqid + 1);
    ++num_submits;
    ++submissions_total;
    work_retired = false;
    submit_cv.notify_one();
}

} // namespace BbCp
